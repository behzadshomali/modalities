"""
Offline downstream evaluation for the standalone (nanoGPT-style) LoopFormer
checkpoints trained with `loopformer/train_{3,5,7,9,11}.py`.

These checkpoints are NOT HuggingFace- or modalities-format models, so the
`evaluate_hf_checkpoint` / `evaluate_modalities_checkpoint` paths in
`eval_latest_full_math_offline.py` cannot load them. Instead we load the
LoopFormer `GPT` directly (same logic as `loopformer/sample.py`), wrap it in an
OLMES-compatible adapter, and reuse the shared `_run_olmes_eval` loop so the
benchmark/metrics/W&B-offline flow is identical to the other eval scripts.

Each checkpoint corresponds to a fixed number of recurrent loops L (out3 -> 3,
out5 -> 5, ...). At eval time we run uniform steps `[1/L] * L`, matching the
"long trajectory" used during training.

After regaining internet access, sync with:

    wandb sync /leonardo_work/AIFAC_S07_154/bshomali/wandb_storage/offline_downstream_evaluations_final/wandb/
"""

import argparse
import os
import re
import sys
import json
import traceback
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch
import wandb

# --- Offline HF / datasets cache (must be set before transformers import) ---
HF_CACHE = "/leonardo_work/AIFAC_S07_154/bshomali/HF_cache"
os.environ["HF_HOME"] = HF_CACHE
os.environ["HF_DATASETS_CACHE"] = HF_CACHE
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

sys.path.insert(0, "/leonardo_work/AIFAC_S07_154/bshomali/modalities/olmes")

# olmes (oe_eval) and the modalities OLMES helpers
sys.path.insert(0, "/leonardo_work/AIFAC_S07_154/bshomali/modalities/olmes")
from olmes_evaluator import ModalitiesOLMESWrapper, _run_olmes_eval

# Registers the pass@k task variants (e.g. gsm8k::modalities:passk) into OLMES as
# an import side effect; same tasks as the LoopMTP pass@k runs.
from modalities.evaluation import passk_tasks  # noqa: F401

# LoopFormer repo (provides `models.loopformer`)
LOOPFORMER_REPO = "/leonardo_work/AIFAC_S07_154/bshomali/loopformer"
sys.path.insert(0, LOOPFORMER_REPO)

# ----------------------------------------------------------------------------
# CONFIGURATION (mirrors eval_latest_full_math_offline.py)
# ----------------------------------------------------------------------------
ENTITY = "behzadshomali"
TRAINING_PROJECT = "loop_MTP_paper"
EVAL_PROJECT = "loop_MTP_paper_evals"
BENCHMARK_ROOT = "/leonardo_work/AIFAC_S07_154/bshomali/benchmarks_v4"
WANDB_OFFLINE_DIR = "/leonardo_work/AIFAC_S07_154/bshomali/wandb_storage/offline_downstream_evaluations_final/"

MAX_LENGTH = 2048
TASKS_TO_RUN = [
    "modalities:base_easy:math_bpb",
    "modalities:base_easy:code_bpb",
    "modalities:base_easy:qa_bpb",
    "modalities::math_ac", 
    "modalities:base_easy:qa_rc",
]
EVAL_LIMIT = None  # None -> evaluate on full dataset
BATCH_SIZE = 6

# Default checkpoint roots: out{L}/ckpt.pt under this directory.
CKPT_ROOT = "/leonardo_scratch/large/userexternal/bshomali/loopformer_checkpoints"

DTYPE = "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float16"


# ----------------------------------------------------------------------------
# Tokenizer adapter: LoopFormer was trained on GPT-2 BPE (tiktoken).
# Exposes the small interface ModalitiesOLMESWrapper expects: tokenize/decode.
# ----------------------------------------------------------------------------
class TiktokenGPT2Tokenizer:
    def __init__(self):
        import tiktoken
        self.enc = tiktoken.get_encoding("gpt2")

    def tokenize(self, text: str):
        return self.enc.encode(text, allowed_special={"<|endoftext|>"})

    def decode(self, tokens):
        return self.enc.decode(list(tokens))


# ----------------------------------------------------------------------------
# OLMES wrapper for the recurrent LoopFormer GPT.
# Reuses ModalitiesOLMESWrapper's loglikelihood / generate logic and only
# overrides how logits are produced (run L recurrent loops, full-sequence
# logits) and how the model is moved to device.
# ----------------------------------------------------------------------------
class LoopFormerOLMESWrapper(ModalitiesOLMESWrapper):
    def __init__(self, model, tokenizer, n_loops, max_length=2048, batch_size=1,
                 device=None, dtype=torch.bfloat16):
        # uniform steps, matching the training "long trajectory" [1/L]*L
        self.eval_steps = [1.0 / n_loops] * n_loops
        self.n_loops = n_loops
        self._ptdtype = dtype
        super().__init__(
            model=model,
            tokenizer=tokenizer,
            max_length=max_length,
            batch_size=batch_size,
            device=device,
            eod_token="<|endoftext|>",
        )
        device_type = "cuda" if "cuda" in str(self.device) else "cpu"
        self._ctx = (
            nullcontext() if device_type == "cpu"
            else torch.amp.autocast(device_type=device_type, dtype=self._ptdtype)
        )

    def _get_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        # LoopFormer.forward returns last-position logits when targets is None.
        # OLMES loglikelihood/rolling paths need full-sequence logits, so we pass
        # targets to trigger the full-sequence branch and discard the loss.
        with torch.no_grad(), self._ctx:
            logits, _, _ = self.model(input_ids, targets=input_ids, steps=self.eval_steps)
        return logits


# ----------------------------------------------------------------------------
# Checkpoint loading (same logic as loopformer/sample.py, init_from='resume').
# ----------------------------------------------------------------------------
def load_loopformer_model(ckpt_path: str):
    from models.loopformer import GPTConfig, GPT

    checkpoint = torch.load(ckpt_path, weights_only=False, map_location="cpu")

    if "config" in checkpoint and checkpoint["config"] is not None:
        model_cfg = asdict(checkpoint["config"])
    else:
        # Fallback for older checkpoints that only stored model_args.
        model_cfg = dict(checkpoint["model_args"])
    gptconf = GPTConfig(**model_cfg)
    model = GPT(gptconf)

    state_dict = checkpoint["model"]
    unwanted_prefix = "_orig_mod."
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    model.eval()

    iter_num = checkpoint.get("iter_num", 0)
    return model, gptconf, iter_num


# ----------------------------------------------------------------------------
# CLI parsing.  Each --ckpt is `PATH[:LOOPS[:RUN_NAME]]`:
#   PATH      -> a ckpt.pt file, or a directory containing ckpt.pt
#   LOOPS     -> recurrent loops at eval time; if omitted, derived from a
#                trailing number in the directory name (out3 -> 3)
#   RUN_NAME  -> W&B run name; if omitted, derived from the directory name
# ----------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Offline OLMES math eval for standalone LoopFormer checkpoints.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single checkpoint, loops inferred from the directory name (out3 -> 3):
  python eval_loopformer_math_offline.py \\
      --ckpt /leonardo_scratch/large/userexternal/bshomali/loopformer_checkpoints/out3

  # Explicit loops and run name:
  python eval_loopformer_math_offline.py \\
      --ckpt /path/out5/ckpt.pt:5:loopformer_L5_math

  # Multiple checkpoints in one call:
  python eval_loopformer_math_offline.py \\
      --ckpt /path/out3 --ckpt /path/out5 --ckpt /path/out7
""",
    )
    parser.add_argument(
        "--ckpt",
        action="append",
        metavar="PATH[:LOOPS[:RUN_NAME]]",
        default=None,
        help="A LoopFormer checkpoint to evaluate. Repeatable.",
    )
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--limit", type=int, default=None,
                        help="Per-task instance cap (default: full dataset).")
    parser.add_argument("--tasks", type=str, nargs="+", default=TASKS_TO_RUN)
    # Options mirroring eval_latest_full_math_offline.py, for the pass@k runs.
    parser.add_argument("--eval-tag", default=None,
                        help="Results go to BENCHMARK_ROOT/<tag>/loopformer/<run> instead of the "
                             "historical BENCHMARK_ROOT/loopformer/<run>. Use one tag per benchmark.")
    parser.add_argument("--benchmark-root", default=BENCHMARK_ROOT)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=0,
                        help="Write results every N documents (0: only at the end).")
    parser.add_argument("--seed", type=int, default=None,
                        help="Base sampling seed (see _chunk_seed in olmes_evaluator).")
    return parser.parse_args()


def _result_dir(args, run_name: str) -> Path:
    root = Path(args.benchmark_root)
    if args.eval_tag:
        root = root / args.eval_tag
    path = root / "loopformer" / run_name
    if args.num_shards > 1:
        # Disjoint document subsets need separate directories; merge_shards.py
        # recombines them.
        path = path / f"shard_{args.shard_index:03d}_of_{args.num_shards:03d}"
    return path


def _derive_loops_from_path(path: Path):
    """Extract loop count from checkpoint dir name (e.g. out_L3_LR0.00195_... -> 3)."""
    name = path.parent.name if path.name.endswith((".pt", ".pth")) else path.name
    m = re.search(r"_L(\d+)_", name)
    return int(m.group(1)) if m else None


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text)


def parse_ckpt_targets(args):
    """Return list of (ckpt_file_path, n_loops, run_name)."""
    targets = []
    for item in args.ckpt or []:
        parts = item.split(":")
        path_str = parts[0]
        loops = int(parts[1]) if len(parts) > 1 and parts[1] else None
        run_name = parts[2] if len(parts) > 2 and parts[2] else None

        path = Path(path_str)
        if path.is_dir():
            ckpt_file = path / "ckpt.pt"
            dir_for_name = path
        else:
            ckpt_file = path
            dir_for_name = path.parent

        if loops is None:
            loops = _derive_loops_from_path(path)
            if loops is None:
                raise ValueError(
                    f"Could not infer LOOPS for {item!r}. Pass it explicitly as "
                    f"PATH:LOOPS (e.g. {path_str}:3)."
                )
        if run_name is None:
            run_name = f"loopformer_L{loops}_{dir_for_name.name}"

        targets.append((str(ckpt_file), loops, _safe_name(run_name)))
    return targets


# ----------------------------------------------------------------------------
# Evaluate a single LoopFormer checkpoint and log to an offline W&B run.
# ----------------------------------------------------------------------------
def evaluate_loopformer_target(ckpt_path, n_loops, run_name, args):
    os.environ["WANDB_DIR"] = WANDB_OFFLINE_DIR
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16,
               "float16": torch.float16}[DTYPE]

    try:
        run = wandb.init(
            project=EVAL_PROJECT,
            entity=ENTITY,
            mode="offline",
            reinit=True,
            name=run_name,
            config={
                "ckpt_path": ckpt_path,
                "training_project": TRAINING_PROJECT,
                "model_source": "loopformer",
                "n_loops": n_loops,
                "eval_type": args.eval_tag or "acc_full",
                "shard": f"{args.shard_index}/{args.num_shards}",
            },
            tags=["downstream_eval", "offline_sync", args.eval_tag or "acc_full", "loopformer"],
        )
        print(f"\n=== Processing LoopFormer ckpt {ckpt_path} (L={n_loops}, run={run_name}) ===")
        print(f"    -> OFFLINE run data stored in: {WANDB_OFFLINE_DIR}/wandb/")
        print(f"    -> Eval run id: {run.id} (project={EVAL_PROJECT})")

        if not os.path.isfile(ckpt_path):
            print(f"    !!! Checkpoint file not found: {ckpt_path}. Skipping.")
            wandb.finish()
            return

        wandb.define_metric("seen_steps_full")
        wandb.define_metric("eval_full/*", step_metric="seen_steps_full")
    except Exception as e:
        print(f"    !!! CRITICAL ERROR during init: {e}")
        traceback.print_exc()
        return

    # --- CACHE CHECK ---
    expected_json = _result_dir(args, run_name) / "all_results.json"
    eval_output = None
    if expected_json.exists():
        print(f"    >> [CACHE HIT] Found results at {expected_json}")
        try:
            with open(expected_json, "r") as f:
                eval_output = {"metrics": json.load(f)}
        except Exception as e:
            print(f"       Error reading JSON: {e}. Will re-run eval.")

    if eval_output is None:
        print(f"    >> [COMPUTING] Loading model and running eval (L={n_loops})...")
        try:
            model, gptconf, iter_num = load_loopformer_model(ckpt_path)
            print(f"    -> Loaded LoopFormer: n_layer={gptconf.n_layer}, "
                  f"n_embd={gptconf.n_embd}, block_size={gptconf.block_size}, "
                  f"iter_num={iter_num}")
            wandb.run.summary["train_iter_num"] = iter_num

            olmes_model = LoopFormerOLMESWrapper(
                model=model,
                tokenizer=TiktokenGPT2Tokenizer(),
                n_loops=n_loops,
                max_length=args.max_length,
                batch_size=args.batch_size,
                device=torch.device(device),
                dtype=ptdtype,
            )

            model_config = {
                "model": ckpt_path,
                "model_type": "loopformer",
                "n_loops": n_loops,
                "max_length": args.max_length,
            }

            eval_output = _run_olmes_eval(
                olmes_model=olmes_model,
                model_config=model_config,
                tasks=args.tasks,
                output_dir=str(_result_dir(args, run_name)),
                batch_size=args.batch_size,
                limit=args.limit,
                num_shards=args.num_shards,
                shard_index=args.shard_index,
                chunk_size=args.chunk_size,
                sampling_seed=args.seed,
            )
        except Exception as e:
            print(f"       ERROR during eval: {e}")
            traceback.print_exc()
            wandb.finish()
            return

    # --- LOGGING (offline) ---
    metrics_to_log = parse_olmes_results(eval_output)
    if metrics_to_log:
        # Standalone LoopFormer checkpoints are a single final checkpoint; log at
        # step 0 so eval_full/* charts still render against seen_steps_full.
        metrics_to_log["seen_steps_full"] = 0
        wandb.log(metrics_to_log)
        print(f"       Logged {len(metrics_to_log)} metrics [offline].")
    else:
        print("       Warning: No valid metrics found to log.")

    eval_run_id = run.id
    wandb.finish()
    print(f"    -> Offline eval run finished (eval_run_id={eval_run_id}).")
    print(f"       To upload: wandb sync {WANDB_OFFLINE_DIR}/wandb/")


# parse_olmes_results lives in the sibling script; import lazily to avoid its
# argparse-on-import (it only parses under __main__).
def parse_olmes_results(eval_output):
    wandb_metrics = {}
    results_dict = eval_output
    all_metrics = results_dict.get("metrics", []) if isinstance(results_dict, dict) else results_dict
    for item in all_metrics:
        task_name = item.get("task_config", {}).get("metadata", {}).get("alias")
        if not task_name:
            task_name = item.get("task_name", "unknown")
        score = item.get("metrics", {}).get("primary_score")
        if score is not None:
            wandb_metrics[f"eval_full/{task_name}"] = score
    return wandb_metrics


if __name__ == "__main__":
    args = parse_args()

    targets = parse_ckpt_targets(args)
    if not targets:
        print("No checkpoints to evaluate. Pass one or more --ckpt PATH[:LOOPS[:RUN_NAME]].")
        sys.exit(0)

    if not (0 <= args.shard_index < args.num_shards):
        sys.exit(f"--shard-index {args.shard_index} outside [0, {args.num_shards})")
    os.makedirs(args.benchmark_root, exist_ok=True)
    os.makedirs(WANDB_OFFLINE_DIR, exist_ok=True)

    print(f"Offline W&B data will be stored in: {WANDB_OFFLINE_DIR}/wandb/")
    print(f"After regaining internet access, sync with:")
    print(f"    wandb sync {WANDB_OFFLINE_DIR}/wandb/\n")

    for ckpt_path, n_loops, run_name in targets:
        evaluate_loopformer_target(ckpt_path, n_loops, run_name, args)
