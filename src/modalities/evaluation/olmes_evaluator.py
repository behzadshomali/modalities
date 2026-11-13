import os
import torch
import torch.nn.functional as F
from typing import List, Optional, Dict, Any
from pathlib import Path
from tqdm import tqdm
import re
import json
import tempfile
import shutil
import copy
import hashlib
import sys

from modalities.tokenization.tokenizer_wrapper import TokenizerWrapper
from modalities.models.utils import get_model_from_config, ModelTypeEnum
from modalities.checkpointing.convert_dcp_to_torch import convert_dcp_to_torch, load_dcp_config
from modalities.config.config import load_app_config_dict
from modalities.config.component_factory import ComponentFactory
from modalities.registry.components import COMPONENTS
from modalities.registry.registry import Registry

from oe_eval.run_eval import load_task, compute_save_metrics, evaluate
from oe_eval.utilities.model_utils import load_model
from oe_eval.default_configs import MODEL_DEFAULTS
from oe_eval.utils import hash_dict
from oe_eval.configs.tasks import TASK_CONFIGS  
from oe_eval.configs.task_suites import TASK_SUITE_CONFIGS
from oe_eval.launch import resolve_task_suite
from oe_eval.tasks.aggregate_tasks import add_aggregate_tasks


class ModalitiesOLMESWrapper:
    """OLMES-compatible wrapper for Modalities models."""
    
    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: TokenizerWrapper,
        max_length: int = 2048,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        eod_token: str = "<eod>",
        dtype: Optional[torch.dtype] = None,
    ):
        self.model = model
        self._tokenizer = tokenizer
        self._max_length = max_length
        self.batch_size = batch_size
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.eod_token = eod_token
        self.rank = 0

        self.model.to(self.device)
        # These models are trained under `mixed_precision_settings: param_dtype: BF_16`,
        # so bf16 inference matches training rather than departing from it, and runs
        # 2-3x faster than the fp32 default the checkpoint converter produces. Every
        # consumer of the logits below upcasts with .float() before any softmax, so
        # the reduced parameter precision does not propagate into the scores.
        if dtype is not None:
            self.model.to(dtype)
        self.model.eval()
        self._disable_training_only_bookkeeping()
        
        # Determine EOT token ID
        eod_tokens = self._tokenizer.tokenize(eod_token)
        self.eot_token_id = eod_tokens[0] if eod_tokens else 0
    
    # Flags the recurrent checkpoints ship enabled for training-time analysis, all
    # of which are dead weight during generation.
    _EVAL_DISABLED_FLAGS = {
        "return_each_recurrence_output": False,
        "return_each_recurrence_logits_entropy": False,
        "track_recurrence_embd_similarity": False,
        # Selects final_output["logits"] = h directly instead of routing through
        # each_recurrence_logits[0], which is the same tensor (appended as
        # "combined output first") but only exists when the bookkeeping above is on.
        "use_last_iteration_output_as_final": True,
    }

    def _disable_training_only_bookkeeping(self) -> None:
        """Turn off per-recurrence bookkeeping that generation never reads.

        The recurrent configs set ``return_each_recurrence_output: true``. With
        ``need_mtp_logits: false`` that path appends K placeholder tensors --
        ``torch.ones_like(h) * -1000``, each [batch, seq, vocab] -- purely to pad a
        list, then stacks them. At batch 32 / seq 1400 / vocab 50304 in fp32 that
        is roughly 90GB of constants, and it OOMs an A100 on the first forward.
        It also retains every recurrence's hidden states.

        Generation reads only ``final_output["logits"]``, which is ``h`` in both
        branches of the selector, and ``h`` is not reassigned in between -- so
        disabling this is bit-identical for the logits we consume. The MTP heads
        r1..rK are deliberately unused: decoding follows the combined output's
        t+1 prediction.
        """
        applied = []
        for attr, value in self._EVAL_DISABLED_FLAGS.items():
            if hasattr(self.model, attr) and getattr(self.model, attr) != value:
                setattr(self.model, attr, value)
                applied.append(attr)
        if applied:
            print(f"    -> Disabled training-only bookkeeping for eval: {', '.join(applied)}")

    @property
    def max_length(self) -> int:
        return self._max_length
    
    @property
    def tokenizer(self):
        return self._tokenizer
    
    def tok_encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return self._tokenizer.tokenize(text)
    
    def tok_decode(self, tokens: List[int], skip_special_tokens: bool = True) -> str:
        return self._tokenizer.decode(tokens)
    
    def _get_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            input_dict = {"input_ids": input_ids}
            output = self.model(input_dict)
            if isinstance(output, dict):
                logits_output = output.get("logits", output)
                if isinstance(logits_output, dict):
                    return logits_output.get("logits", logits_output)
                return logits_output
            return output
    
    def unload_model(self):
        import gc
        if self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        torch.cuda.empty_cache()

    def loglikelihood_verbose(
        self,
        requests: List,
        override_bs: Optional[int] = None,
        disable_tqdm: bool = False,
    ) -> List[dict]:
        results = []
        
        for req in tqdm(requests, disable=disable_tqdm, desc="Running loglikelihood"):
            context = req.context
            continuation = req.continuation
            
            if context == "":
                context_enc = [self.eot_token_id]
            else:
                context_enc = self.tok_encode(context)
            continuation_enc = self.tok_encode(continuation)
            
            # Truncate context if needed, preserving continuation
            full_enc = (context_enc + continuation_enc)[-(self._max_length + 1):-1]
            ctx_len = len(context_enc)
            if len(context_enc) + len(continuation_enc) > self._max_length + 1:
                ctx_len = len(context_enc) - (len(context_enc) + len(continuation_enc) - self._max_length - 1)
            ctx_len = max(1, ctx_len)
            
            input_ids = torch.tensor([full_enc], dtype=torch.long, device=self.device)
            logits = self._get_logits(input_ids)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            
            cont_len = len(continuation_enc)
            start_idx = max(0, ctx_len - 1)
            end_idx = start_idx + cont_len
            
            # Handle boundary conditions
            if end_idx > log_probs.shape[1]:
                end_idx = log_probs.shape[1]
                cont_len = end_idx - start_idx
            
            cont_log_probs = log_probs[0, start_idx:end_idx, :]
            cont_tokens = torch.tensor(continuation_enc[:cont_len], dtype=torch.long, device=self.device)
            
            if cont_log_probs.shape[0] > 0 and cont_tokens.shape[0] > 0:
                token_log_probs = cont_log_probs.gather(1, cont_tokens.unsqueeze(1)).squeeze(1)
                sum_logits = token_log_probs.sum().item()
                greedy_tokens = cont_log_probs.argmax(dim=-1)
                is_greedy = (greedy_tokens == cont_tokens).all().item()
            else:
                sum_logits = 0.0
                is_greedy = False
            
            results.append({
                "continuation": continuation,  
                "sum_logits": sum_logits,
                "num_tokens": cont_len,
                "num_tokens_all": len(full_enc),
                "is_greedy": bool(is_greedy),
            })
        
        return results
    
    # Stop sequences are checked against a trailing window of the generated text
    # rather than the whole string, which keeps the per-step cost constant instead
    # of quadratic. 32 tokens comfortably spans every stop sequence used by the
    # pass@k task configs (longest is "\n```\n\n"). Detection firing a step late
    # costs one wasted token; it cannot change the reported continuation, which is
    # always truncated from a full decode at the end.
    _STOP_WINDOW_TOKENS = 32

    @staticmethod
    def _filter_top_k_top_p(
        logits: torch.Tensor, top_k: Optional[int], top_p: Optional[float]
    ) -> torch.Tensor:
        """Mask a [B, V] logits tensor down to its top-k / nucleus support."""
        if top_k is not None and 0 < top_k < logits.size(-1):
            kth = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            probs = F.softmax(sorted_logits, dim=-1)
            # Keep every token up to and including the one that crosses top_p.
            remove = (probs.cumsum(dim=-1) - probs) > top_p
            remove[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            logits = torch.empty_like(logits).scatter_(-1, sorted_idx, sorted_logits)
        return logits

    def generate_until_verbose(
        self,
        requests: List,
        disable_tqdm: bool = False,
    ) -> List[dict]:
        """Batched sampling for GENERATE_UNTIL requests.

        The model exposes no attention mask (attention is hard-wired to
        ``is_causal=True``), so sequences cannot be left-padded. Instead rows are
        right-packed: every row's content starts at position 0 and stays
        contiguous, and each row writes its next token at its own length. Under
        causal attention a position only attends to positions <= itself, so the
        filler beyond a shorter row's end is never visible to that row's real
        tokens, and per-row RoPE positions are identical to what the row would
        get on its own. Batching is therefore exact, not an approximation.
        """
        results: List[Optional[dict]] = [None] * len(requests)

        # Requests only share a decode loop if they share generation settings.
        # `repeats` in the pass@k configs expands one prompt into k identical
        # requests, so these groups are large by construction.
        groups: Dict[tuple, List[int]] = {}
        for i, req in enumerate(requests):
            gen_kwargs = req.generation_kwargs or {}
            key = (
                gen_kwargs.get("max_gen_toks", 256),
                float(gen_kwargs.get("temperature") or 0.0),
                gen_kwargs.get("top_p"),
                gen_kwargs.get("top_k"),
                gen_kwargs.get("do_sample"),
                tuple(req.stop_sequences or []),
            )
            groups.setdefault(key, []).append(i)

        pbar = tqdm(total=len(requests), disable=disable_tqdm, desc="Running generation")
        for key, idxs in groups.items():
            max_gen_toks = key[0]
            encoded = {}
            max_ctx_len = max(1, self._max_length - max_gen_toks)
            for i in idxs:
                toks = self.tok_encode(requests[i].context)
                encoded[i] = toks[-max_ctx_len:] if len(toks) > max_ctx_len else toks

            # Right-packing wastes compute proportional to the length spread
            # within a batch, so pack similar-length prompts together.
            order = sorted(idxs, key=lambda i: len(encoded[i]))
            batch_size = max(1, self.batch_size)
            for start in range(0, len(order), batch_size):
                batch = order[start : start + batch_size]
                self._generate_batch(requests, results, batch, encoded, key)
                pbar.update(len(batch))
        pbar.close()

        assert all(r is not None for r in results), "generation left a request unfilled"
        return results

    def _generate_batch(
        self,
        requests: List,
        results: List[Optional[dict]],
        batch: List[int],
        encoded: Dict[int, List[int]],
        key: tuple,
    ) -> None:
        max_gen_toks, temperature, top_p, top_k, do_sample, stop_sequences = key
        n_rows = len(batch)

        lengths = [len(encoded[i]) for i in batch]
        width = max(lengths) + max_gen_toks
        tokens = torch.full(
            (n_rows, width), self.eot_token_id, dtype=torch.long, device=self.device
        )
        for row, i in enumerate(batch):
            tokens[row, : lengths[row]] = torch.tensor(
                encoded[i], dtype=torch.long, device=self.device
            )

        cur_len = list(lengths)
        generated: List[List[int]] = [[] for _ in range(n_rows)]
        sum_logits = [0.0] * n_rows
        alive = list(range(n_rows))

        with torch.no_grad():
            for _ in range(max_gen_toks):
                if not alive:
                    break

                rows = torch.tensor(alive, dtype=torch.long, device=self.device)
                seq_len = max(cur_len[r] for r in alive)
                logits = self._get_logits(tokens[rows, :seq_len])

                last_idx = torch.tensor(
                    [cur_len[r] - 1 for r in alive], dtype=torch.long, device=self.device
                )
                next_logits = logits[
                    torch.arange(len(alive), device=self.device), last_idx, :
                ].float()

                # OLMES rejects do_sample=False with a non-zero temperature, so the
                # only ambiguous case is do_sample being absent. Treat that as
                # "sample if the temperature says so", matching both HF semantics
                # and the single-request implementation this replaced.
                if temperature > 0 and do_sample is not False:
                    filtered = self._filter_top_k_top_p(next_logits / temperature, top_k, top_p)
                    next_tokens = torch.multinomial(F.softmax(filtered, dim=-1), 1).squeeze(1)
                else:
                    next_tokens = next_logits.argmax(dim=-1)

                # Reported logprobs come from the unmodified distribution, matching
                # the semantics of the previous single-request implementation.
                chosen_logprobs = (
                    F.log_softmax(next_logits, dim=-1)
                    .gather(1, next_tokens.unsqueeze(1))
                    .squeeze(1)
                )

                next_tokens_l = next_tokens.tolist()
                chosen_logprobs_l = chosen_logprobs.tolist()

                still_alive = []
                for j, row in enumerate(alive):
                    token = next_tokens_l[j]
                    tokens[row, cur_len[row]] = token
                    cur_len[row] += 1
                    generated[row].append(token)
                    sum_logits[row] += chosen_logprobs_l[j]

                    if token == self.eot_token_id:
                        continue
                    window = self.tok_decode(generated[row][-self._STOP_WINDOW_TOKENS :])
                    if any(stop and stop in window for stop in stop_sequences):
                        continue
                    still_alive.append(row)
                alive = still_alive

        for row, i in enumerate(batch):
            raw = self.tok_decode(generated[row])
            text = raw
            for stop in stop_sequences:
                if stop and stop in text:
                    text = text[: text.find(stop)]
            result = {
                "continuation": text,
                "sum_logits": sum_logits[row],
                "num_tokens": len(generated[row]),
            }
            if text != raw:
                result["continuation_raw"] = raw
            results[i] = result
    
    def loglikelihood_rolling_verbose(
        self,
        requests: List,
        disable_tqdm: bool = False,
        verbose_token_logits: bool = False,
    ) -> List[dict]:
        results = []
        
        for req in tqdm(requests, disable=disable_tqdm, desc="Running rolling loglikelihood"):
            context = req.context
            token_ids = self.tok_encode(context)
            
            total_logits = 0.0
            total_tokens = 0
            all_tokens = []
            all_logits = []
            
            chunk_size = self._max_length
            for start in range(0, len(token_ids), chunk_size - 1):
                end = min(start + chunk_size, len(token_ids))
                chunk = token_ids[start:end]
                
                if len(chunk) < 2:
                    continue
                
                input_ids = torch.tensor([chunk], dtype=torch.long, device=self.device)
                logits = self._get_logits(input_ids)
                log_probs = F.log_softmax(logits.float(), dim=-1)
                
                score_start = 1 if start == 0 else 0
                for i in range(score_start, len(chunk)):
                    token_id = chunk[i]
                    token_log_prob = log_probs[0, i-1, token_id].item()
                    total_logits += token_log_prob
                    total_tokens += 1
                    
                    if verbose_token_logits:
                        all_tokens.append(self.tok_decode([token_id]))
                        all_logits.append(token_log_prob)
            
            result = {
                "sum_logits": total_logits,
                "num_tokens": total_tokens,
                "num_tokens_all": len(token_ids),
                "num_chars": len(context),
                "num_words": len(re.split(r"\s+", context)),
                "num_bytes": len(context.encode("utf-8")),
            }
            
            if verbose_token_logits:
                result["tokens"] = all_tokens
                result["logits"] = all_logits
            
            results.append(result)
        
        return results
    
    def generate_until_and_loglikelihood_verbose(self, instances, requests) -> List[dict]:
        return self.loglikelihood_verbose(requests)


def is_dcp_checkpoint(checkpoint_path: str) -> bool:
    """Check if path is a distributed checkpoint (DCP) directory."""
    if not os.path.isdir(checkpoint_path):
        return False
    has_metadata = os.path.exists(os.path.join(checkpoint_path, ".metadata"))
    has_distcp = any(f.endswith(".distcp") for f in os.listdir(checkpoint_path))
    return has_metadata or has_distcp


def find_checkpoint_dir(base_path: str) -> str:
    """Find the actual checkpoint directory within a base path."""
    if not os.path.isdir(base_path):
        raise FileNotFoundError(f"Checkpoint path does not exist: {base_path}")
    
    if is_dcp_checkpoint(base_path):
        return base_path
    
    for item in os.listdir(base_path):
        item_path = os.path.join(base_path, item)
        if os.path.isdir(item_path) and is_dcp_checkpoint(item_path):
            return item_path
    
    return base_path


def load_tokenizer_from_config(config: dict) -> TokenizerWrapper:
    """Load tokenizer from a config dict with a fallback to GPT-2."""
    from pydantic import BaseModel
    from modalities.config.pydantic_if_types import PydanticTokenizerIFType
    
    registry = Registry(COMPONENTS)
    component_factory = ComponentFactory(registry=registry)
    
    # 1. Try to find existing tokenizer keys in the config
    tokenizer_config_raw = None
    for key in ["tokenizer", "tokenizer_raw", "wrapped_tokenizer"]:
        if key in config:
            tokenizer_config_raw = config[key]
            break
            
    # 2. If no tokenizer key is found, use the GPT-2 fallback
    if tokenizer_config_raw is None:
        print("No tokenizer found in config. Falling back to default GPT-2 config.")
        tokenizer_config_raw = {
            "component_key": "tokenizer",
            "variant_key": "pretrained_hf_tokenizer",
            "config": {
                "pretrained_model_name_or_path": "openai-community/gpt2",
                "padding": False,
                "truncation": False
            }
        }

    # 3. Build the component using the factory
    class TokenizerConfig(BaseModel):
        tokenizer: PydanticTokenizerIFType
    
    tokenizer_build_dict = {"tokenizer": tokenizer_config_raw}
    components = component_factory.build_components(
        config_dict=tokenizer_build_dict,
        components_model_type=TokenizerConfig,
    )
    return components.tokenizer


def load_modalities_model(
    checkpoint_path: str,
    config_path: Optional[str] = None,
    model_key: str = "model_raw",
    converted_output_dir: Optional[str] = None,
) -> tuple:
    """
    Load a modalities model from either a DCP or standard checkpoint.
    
    Note: If converted_output_dir is provided, the caller is responsible for
    cleaning it up. If not provided, this function requires that
    converted_output_dir is set by the caller (e.g., evaluate_modalities_checkpoint).
    """
    # Check if this is a DCP checkpoint
    if os.path.isdir(checkpoint_path):
        actual_ckpt_dir = find_checkpoint_dir(checkpoint_path)
        if is_dcp_checkpoint(actual_ckpt_dir):
            print(f"Detected distributed checkpoint (DCP) at: {actual_ckpt_dir}")
            
            if converted_output_dir is None:
                raise ValueError(
                    "converted_output_dir must be provided for DCP checkpoints. "
                    "The caller is responsible for cleanup."
                )
            
            os.makedirs(converted_output_dir, exist_ok=True)
            
            # Convert DCP to PyTorch format
            print(f"Converting DCP to PyTorch format...")
            converted_config_path = convert_dcp_to_torch(
                dcp_checkpoint_dir=actual_ckpt_dir,
                output_dir=converted_output_dir,
                model_key=model_key,
            )
            print(f"Converted config: {converted_config_path}")
            
            # Load model using existing utility
            converted_config = load_app_config_dict(Path(converted_config_path))
            model = get_model_from_config(converted_config, ModelTypeEnum.CHECKPOINTED_MODEL)
            
            # Load tokenizer from original config
            print("Loading tokenizer from original DCP config...")
            _, original_config = load_dcp_config(actual_ckpt_dir)
            print('Loading tokenizer...')
            tokenizer = load_tokenizer_from_config(original_config)
            
            return model, tokenizer, converted_config
    
    # Standard checkpoint loading
    if config_path is None:
        raise ValueError("config_path is required for standard (non-DCP) checkpoints")
    
    config_dict = load_app_config_dict(Path(config_path))
    model = get_model_from_config(config_dict, ModelTypeEnum.MODEL)
    tokenizer = load_tokenizer_from_config(config_dict)
    
    # Load weights
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    elif "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint)
    
    return model, tokenizer, config_dict


def resolve_tasks_and_configs(tasks: List[str]) -> List[dict]:
    """
    Resolve task names (which may include task suites) into full task configs.
    """
    # Step 1: Expand task suites into individual tasks
    all_tasks = []
    task_suite_parent: dict = {}
    for task in tasks:
        all_tasks += resolve_task_suite(task, task_suite_parent)
    
    # Step 2: Look up each task in TASK_CONFIGS
    task_configs = []
    for task in all_tasks:
        if task in TASK_CONFIGS:
            task_config = copy.deepcopy(TASK_CONFIGS[task])
            if "metadata" not in task_config:
                task_config["metadata"] = {}
            task_config["metadata"]["alias"] = task
            task_configs.append(task_config)
        elif task in task_suite_parent:
            print(f"Warning: No config found for task: {task} (from task suite {task_suite_parent[task]})")
            task_configs.append({"task_name": task})
        else:
            print(f"Warning: No config found for task: {task}, using raw task name")
            task_configs.append({"task_name": task})
    
    return task_configs


def _chunk_documents(
    instances: List, chunk_size: int, uncond_docid_offset: Optional[int] = None
) -> List[List]:
    """Split a task's documents into consecutive groups of at most `chunk_size`.

    Grouping is over document ids, not requests: `repeats` turns one document into
    n requests sharing a doc_id, and pass@k is estimated per document over exactly
    those n samples, so a document must never straddle a chunk boundary.

    A document must also never be separated from its unconditioned twin. Tasks that
    compute acc_uncond append a second request set whose doc_ids are the real ones
    shifted by `uncond_docid_offset` (base_task.py:704). MCAccuracy then pairs the
    two halves of a chunk's results positionally and asserts
    `uncond_doc_id == doc_id + offset` (metric.py:221). Chunking the raw sorted id
    list puts every contexted doc before every uncond doc, so chunk 1 would hold
    only contexted documents and that assert fires on the first chunk -- which is
    exactly how all 22 acc runs in job 58137496 died.

    chunk_size <= 0 means one chunk holding everything, i.e. the original
    behaviour of computing metrics once at the end.
    """
    doc_ids = sorted({ins.doc_id for ins in instances})
    if chunk_size is None or chunk_size <= 0 or chunk_size >= len(doc_ids):
        return [doc_ids]

    if uncond_docid_offset:
        base = [d for d in doc_ids if d < uncond_docid_offset]
        uncond = {d - uncond_docid_offset for d in doc_ids if d >= uncond_docid_offset}
        if uncond:
            if uncond != set(base):
                # Not the layout the pairing assumes; one chunk is always correct.
                return [doc_ids]
            return [
                base[i : i + chunk_size]
                + [d + uncond_docid_offset for d in base[i : i + chunk_size]]
                for i in range(0, len(base), chunk_size)
            ]

    return [doc_ids[i : i + chunk_size] for i in range(0, len(doc_ids), chunk_size)]


def _chunk_seed(sampling_seed: int, task_name: str, chunk_docs: List[int]) -> int:
    """Derive the RNG seed for one chunk from the run seed and the chunk's documents.

    Nothing else in the eval path seeds torch, so an unseeded run samples from
    PyTorch's fixed default CUDA seed: re-running the same chunk layout can
    reproduce the very same samples. That is harmless for a single run but fatal
    when a second run tops up an earlier one's samples (n=16 + 112 -> 128), since
    duplicated samples would inflate pass@k. Keying the seed on the chunk's
    documents rather than its index makes it independent of the shard layout and
    makes a resubmitted chunk regenerate exactly what it would have the first time.
    """
    key = f"{sampling_seed}|{task_name}|{','.join(map(str, sorted(chunk_docs)))}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") & ((1 << 63) - 1)


def _run_olmes_eval(
    olmes_model,
    model_config: Dict[str, Any],
    tasks: List[str],
    output_dir: str,
    batch_size: int = 1,
    limit: Optional[int] = None,
    num_shards: int = 1,
    shard_index: int = 0,
    chunk_size: int = 0,
    sampling_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run the OLMES evaluation loop for an already-loaded model wrapper.

    Shared by `evaluate_modalities_checkpoint` (custom Modalities wrapper) and
    `evaluate_hf_checkpoint` (oe_eval's native HFLM_Verbose). `olmes_model` must
    expose the OLMES model interface; `model_config` is used for hashing and is
    passed to the tasks/evaluate calls.
    """
    import datetime

    os.makedirs(output_dir, exist_ok=True)

    model_hash = hash_dict(model_config, MODEL_DEFAULTS)

    compute_config = {
        "batch_size": batch_size,
        "output_dir": output_dir,
        "num_recorded_inputs": 3,
        "gsheet": None,
        "hf_save_dir": None,
        "save_raw_requests": True,
        "recompute_metrics": False,
        "wandb_run_path": None,
        "wandb_run_step": None,
    }

    # Resolve task suites and get full task configs
    print(f"Resolving {len(tasks)} task(s)/suite(s)...")
    task_configs = resolve_tasks_and_configs(tasks)
    print(f"Expanded to {len(task_configs)} individual task(s)")

    # Apply limit override if specified
    if limit is not None:
        for tc in task_configs:
            tc["limit"] = limit

    all_metrics = []

    for task_idx, task_config in enumerate(task_configs):
        task_name = task_config.get("metadata", {}).get("alias") or task_config.get("task_name")
        print(f"\n{'='*60}")
        print(f"Task {task_idx + 1}/{len(task_configs)}: {task_name}")
        print(f"{'='*60}")

        task = load_task(task_config, output_dir)
        task_hash = task._task_hash

        print(f"  Downloading...")
        task.download()
        task.set_model(olmes_model, model_config)

        print(f"  Building requests...")
        task.build_all_requests()

        instances = task._instances or []

        if num_shards > 1:
            # Shard by doc_id, never by request index: `repeats` expands one
            # document into n requests that share a doc_id, and pass@k is computed
            # per document over exactly those n samples. Splitting a document's
            # samples across shards would silently corrupt every pass@k value.
            all_doc_ids = {ins.doc_id for ins in instances}
            instances = [ins for ins in instances if ins.doc_id % num_shards == shard_index]
            shard_doc_ids = {ins.doc_id for ins in instances}
            print(
                f"  Shard {shard_index}/{num_shards}: {len(shard_doc_ids)} of "
                f"{len(all_doc_ids)} documents ({len(instances)} requests)"
            )

        print(f"  Instances: {len(instances)}")

        if not instances:
            print(f"  Skipping (no instances)")
            continue

        # Split into chunks of whole documents. Each chunk's metrics are written as
        # soon as it finishes, so a job killed by the walltime leaves usable results
        # for everything completed so far, and a resubmission skips that work rather
        # than redoing it. Chunks hold whole documents for the same reason shards do:
        # pass@k is estimated per document over exactly its n samples.
        # build_all_requests() has run by now, so metric_kwargs carries the offset
        # for any task that emits unconditioned requests.
        _metric_kwargs = task.task_config.get("metric_kwargs") or {}
        chunk_doc_groups = _chunk_documents(
            instances, chunk_size, _metric_kwargs.get("uncond_docid_offset")
        )
        multi_chunk = len(chunk_doc_groups) > 1
        if multi_chunk:
            print(f"  Processing in {len(chunk_doc_groups)} chunks of <= {chunk_size} documents")

        for chunk_idx, chunk_docs in enumerate(chunk_doc_groups):
            if multi_chunk:
                chunk_dir = os.path.join(
                    output_dir, f"chunk_{chunk_idx:04d}_of_{len(chunk_doc_groups):04d}"
                )
            else:
                chunk_dir = output_dir
            os.makedirs(chunk_dir, exist_ok=True)

            done_marker = os.path.join(chunk_dir, f"_complete_task{task_idx:03d}.json")
            if os.path.exists(done_marker):
                print(f"  Chunk {chunk_idx + 1}/{len(chunk_doc_groups)}: already complete, skipping")
                try:
                    with open(done_marker) as fh:
                        all_metrics.append(json.load(fh)["metrics_payload"])
                except (OSError, ValueError, KeyError):
                    # A marker we cannot read is not worth failing the run over;
                    # the chunk's metrics file is still on disk for the merge.
                    pass
                continue

            chunk_doc_set = set(chunk_docs)
            chunk_instances = [ins for ins in instances if ins.doc_id in chunk_doc_set]

            if multi_chunk:
                print(
                    f"  Chunk {chunk_idx + 1}/{len(chunk_doc_groups)}: "
                    f"{len(chunk_docs)} documents, {len(chunk_instances)} requests"
                )
            if sampling_seed is not None:
                seed = _chunk_seed(sampling_seed, task_name, chunk_docs)
                torch.manual_seed(seed)
                print(f"  Sampling seed (chunk): {seed}")
            print(f"  Running inference...")
            start_time = datetime.datetime.now()

            results_for_requests = evaluate(
                model=olmes_model,
                instances=chunk_instances,
                task_config=task.task_config,
                model_config=model_config,
            )
            processing_time = (datetime.datetime.now() - start_time).total_seconds()
            task.make_metrics()

            full_config = {
                "task_name": task_name,
                "task_hash": task_hash["hash"],
                "model_hash": model_hash["hash"],
                "model_config": model_config,
                # Deep copy, NOT the live object. compute_save_metrics -> run_eval.py:508-511
                # normalises empty kwargs dicts back to None for the output record:
                #     for key in ["context_kwargs", "generation_kwargs", "metric_kwargs"]:
                #         if task_config[key] == {}: task_config[key] = None
                # Passing task.task_config by reference let that write through to the live
                # task. Harmless when make_metrics() runs once, but this chunk loop calls it
                # per chunk, so chunk 2 hit `GenericMetric(**None)` and every chunked
                # evaluation of a minerva_math task died after its first chunk.
                "task_config": copy.deepcopy(task.task_config),
                "compute_config": compute_config,
                "processing_time": processing_time,
                "current_date": datetime.datetime.now(tz=datetime.timezone.utc).strftime(
                    "%Y-%m-%d %H:%M:%S UTC"
                ),
                "num_instances": 0,
                "beaker_info": {},
            }

            chunk_compute_config = dict(compute_config, output_dir=chunk_dir)
            eval_requests_raw = [ins.to_dict() for ins in chunk_instances]
            metrics = compute_save_metrics(
                task_idx=task_idx,
                task=task,
                full_config=full_config,
                compute_config=chunk_compute_config,
                eval_requests_raw=eval_requests_raw,
                results_for_requests=results_for_requests,
            )
            all_metrics.append(metrics)

            # Written only after compute_save_metrics has flushed this chunk's files,
            # so the marker can never claim work whose results are missing.
            with open(done_marker, "w") as fh:
                json.dump(
                    {"chunk_index": chunk_idx, "num_documents": len(chunk_docs),
                     "metrics_payload": metrics},
                    fh, default=str,
                )

            print(f"  Primary score (chunk): {metrics['metrics'].get('primary_score', 'N/A')}")

    # Compute aggregate metrics for task suites
    print(f"\n{'='*60}")
    print("Computing aggregate metrics...")
    print(f"{'='*60}")
    aggregate_metrics = add_aggregate_tasks(all_metrics)

    # Combine aggregate metrics with individual metrics
    all_metrics_with_aggregates = aggregate_metrics + all_metrics

    # Save results
    with open(os.path.join(output_dir, "all_results.json"), "w") as f:
        json.dump(all_metrics_with_aggregates, f, indent=2, default=str)

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")

    # Print aggregate scores first
    if aggregate_metrics:
        print("\n  Aggregate scores:")
        for m in aggregate_metrics:
            score = m["metrics"].get("primary_score", "N/A")
            score_str = f"{score:.4f}" if isinstance(score, float) else str(score)
            print(f"    {m['task_name']}: {score_str}")

    # Print individual scores
    print("\n  Individual task scores:")
    for m in all_metrics:
        task_name = m["task_config"].get("metadata", {}).get("alias", m["task_name"])
        score = m["metrics"].get("primary_score", "N/A")
        score_str = f"{score:.4f}" if isinstance(score, float) else str(score)
        print(f"    {task_name}: {score_str}")

    print(f"\nResults saved to: {output_dir}")

    return {"metrics": all_metrics_with_aggregates, "output_dir": output_dir}


def evaluate_hf_checkpoint(
    model_path: str,
    tasks: List[str],
    output_dir: str = "./eval_results",
    max_length: int = 2048,
    batch_size: int = 1,
    limit: Optional[int] = None,
    device: Optional[str] = None,
    trust_remote_code: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate a local HuggingFace-format checkpoint directory using OLMES.

    Loads the model through oe_eval's native ``HFLM_Verbose`` (via ``load_model``)
    rather than the custom Modalities wrapper, then runs the shared eval loop.

    ``trust_remote_code`` defaults to True so checkpoints that ship custom
    modeling code (e.g. the LoopFormer models) load without manual intervention.
    """
    if not os.path.isdir(model_path):
        raise FileNotFoundError(f"HF checkpoint directory does not exist: {model_path}")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading HF model from {model_path} via oe_eval HFLM_Verbose...")
    model_load_config = {
        "model": None,
        "model_path": model_path,
        "model_type": "hf",
        "max_length": max_length,
        "batch_size": batch_size,
        "device": device,
        "trust_remote_code": trust_remote_code,
    }
    olmes_model = load_model(model_load_config)

    # Some custom architectures (e.g. the LoopFormer GPTConfig) don't define the
    # standard ``num_hidden_layers`` field. transformers' generate() unconditionally
    # builds a DynamicCache (lm_eval passes use_cache=True), and DynamicCache reads
    # config.num_hidden_layers to size itself -> AttributeError. These models don't
    # actually use a KV cache (they recompute the full sequence each step), so the
    # cache stays empty; we just need the attribute to exist. Derive it from a
    # layer-count alias when missing so the cache can be allocated harmlessly.
    hf_model = olmes_model.model
    cfg = hf_model.config
    if getattr(cfg, "num_hidden_layers", None) is None:
        # n_layers = next(
        #     (getattr(cfg, alias) for alias in ("n_layer", "num_layers", "n_layers")
        #      if getattr(cfg, alias, None) is not None),
        #     1,
        # )
        n_layers = 8
        cfg.num_hidden_layers = n_layers
        print(f"    -> Patched config.num_hidden_layers={n_layers} (was missing) for cache allocation.")

    model_config = {
        "model": model_path,
        "model_type": "hf",
        "max_length": max_length,
    }

    try:
        return _run_olmes_eval(
            olmes_model=olmes_model,
            model_config=model_config,
            tasks=tasks,
            output_dir=output_dir,
            batch_size=batch_size,
            limit=limit,
        )
    finally:
        if hasattr(olmes_model, "unload_model"):
            olmes_model.unload_model()


def evaluate_modalities_checkpoint(
    checkpoint_path: str,
    tasks: List[str],
    config_path: Optional[str] = None,
    output_dir: str = "./eval_results",
    max_length: int = 2048,
    batch_size: int = 1,
    limit: Optional[int] = None,
    device: Optional[str] = None,
    model_key: str = "model_raw",
    converted_checkpoint_dir: Optional[str] = None,
    dtype: Optional[torch.dtype] = None,
    num_shards: int = 1,
    shard_index: int = 0,
    chunk_size: int = 0,
    sampling_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Evaluate a modalities checkpoint using OLMES.
    """
    import datetime
    
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Handle temporary directory for DCP conversion
    temp_dir_to_cleanup = None
    if converted_checkpoint_dir is None:
        temp_dir_to_cleanup = tempfile.mkdtemp(prefix="modalities_converted_")
        converted_checkpoint_dir = temp_dir_to_cleanup
        print(f"Using temporary directory: {converted_checkpoint_dir}")
    
    try:
        print(f"Loading model from {checkpoint_path}...")
        model, tokenizer, _ = load_modalities_model(
            checkpoint_path=checkpoint_path,
            config_path=config_path,
            model_key=model_key,
            converted_output_dir=converted_checkpoint_dir,
        )
        
        print("Wrapping model for OLMES...")
        olmes_model = ModalitiesOLMESWrapper(
            model=model,
            tokenizer=tokenizer,
            max_length=max_length,
            batch_size=batch_size,
            device=torch.device(device),
            dtype=dtype,
        )
        
        model_config = {
            "model": checkpoint_path,
            "model_type": "modalities",
            "max_length": max_length,
        }

        return _run_olmes_eval(
            olmes_model=olmes_model,
            model_config=model_config,
            tasks=tasks,
            output_dir=output_dir,
            batch_size=batch_size,
            limit=limit,
            num_shards=num_shards,
            shard_index=shard_index,
            chunk_size=chunk_size,
            sampling_seed=sampling_seed,
        )

    finally:
        # Clean up temporary directory if we created one
        if temp_dir_to_cleanup and os.path.exists(temp_dir_to_cleanup):
            print(f"Cleaning up temporary directory: {temp_dir_to_cleanup}")
            shutil.rmtree(temp_dir_to_cleanup)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate modalities checkpoint with OLMES")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--tasks", type=str, nargs="+", default=["arc_challenge::olmes"])
    parser.add_argument("--output-dir", type=str, default="./eval_results")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--model-key", type=str, default="model_raw")
    parser.add_argument("--converted-dir", type=str, default=None)
    
    args = parser.parse_args()
    
    evaluate_modalities_checkpoint(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        tasks=args.tasks,
        output_dir=args.output_dir,
        max_length=args.max_length,
        batch_size=args.batch_size,
        limit=args.limit,
        device=args.device,
        model_key=args.model_key,
        converted_checkpoint_dir=args.converted_dir,
    )