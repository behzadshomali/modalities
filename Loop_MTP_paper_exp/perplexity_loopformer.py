"""
Perplexity evaluation for the nanoGPT-style loopformer checkpoints
trained with /leonardo_work/AIFAC_S07_154/bshomali/loopformer/train_basebaseline.py
  -> models.loopformer, looped (model_type='loopformer', trajectory eval = [1/N]*N)

These models are GPT-2-BPE (vocab 50304), so we reuse the SAME cached token
buffers built by the modalities perplexity.py, which are GPT-2 token ids:
  .ppl_cache/fwedu_sample-10BT_n5000000_seed42.npy
  .ppl_cache/openwebtext_n5000000_seed42.npy

This keeps the eval comparable (identical token streams) across the two
codebases. Windowing matches the old script (non-overlapping MAX_CONTEXT_TOKENS
windows, predict token t+1 from logits at t).
"""

import os
import sys
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

# ----- Make the loopformer repo importable (models.*, utils.*) -----
LOOPFORMER_ROOT = Path('/leonardo_work/AIFAC_S07_154/bshomali/loopformer')
if str(LOOPFORMER_ROOT) not in sys.path:
    sys.path.insert(0, str(LOOPFORMER_ROOT))

from models.loopformer import GPT as LoopformerGPT

# ----- Checkpoints to evaluate -----
# Looped loopformer runs (models.loopformer, model_type='loopformer',
# eval trajectory = [1/L]*L). L = max_model_loops; each PATHS entry is
# relative to CKPT_ROOT.
CKPT_ROOT = Path('/leonardo_scratch/large/userexternal/bshomali/basebaseline_checkpoints')
LOOP_COUNTS = [7, 3, 3, 5, 5, 7, 9, 9]   # max_model_loops for each checkpoint
PATHS = [
    # "out_L3_LR0.0038_WD0.1_LRPCTSTART0.001/ckpt.pt",
    # "out_L5_LR0.0019_WD0.2_LRPCTSTART0.001/ckpt.pt",
    # "out_L7_LR0.0038_WD0.1_LRPCTSTART0.001/ckpt.pt",
    # "out_L9_LR0.0019_WD0.1_LRPCTSTART0.08/ckpt.pt",

    "out_L7_LR0.0038_WD0.1_LRPCTSTART0.001_seed540/ckpt.pt",
    "out_L3_LR0.0038_WD0.1_LRPCTSTART0.001_seed3812/ckpt.pt",
    "out_L3_LR0.0038_WD0.1_LRPCTSTART0.001_seed540/ckpt.pt",
    "out_L5_LR0.0019_WD0.2_LRPCTSTART0.001_seed3812/ckpt.pt",
    "out_L5_LR0.0019_WD0.2_LRPCTSTART0.001_seed540/ckpt.pt",
    "out_L7_LR0.0038_WD0.1_LRPCTSTART0.001_seed3812/ckpt.pt",
    "out_L9_LR0.0019_WD0.1_LRPCTSTART0.08_seed3812/ckpt.pt",
    "out_L9_LR0.0019_WD0.1_LRPCTSTART0.08_seed540/ckpt.pt"
]

CHECKPOINTS = []
for _L, path in zip(LOOP_COUNTS, PATHS):
    CHECKPOINTS.append({
        'name': Path(path).parent.name,   # e.g. out_L3_LR0.0038_WD0.1_LRPCTSTART0.001
        'L': _L,
        'path': CKPT_ROOT / path,
    })

# ----- Device / windowing -----
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MAX_CONTEXT_TOKENS = 1024   # eval window; note training block_size is 2048
BATCH_SIZE = 8
# bf16 autocast for the forward pass (matches training); CE accumulated in fp32.
AUTOCAST_DTYPE = torch.bfloat16 if (DEVICE == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float32

# ----- Cached GPT-2 token buffers (shared with modalities perplexity.py) -----
PPL_CACHE_DIR = Path('/leonardo_work/AIFAC_S07_154/bshomali/modalities/Loop_MTP_paper_exp/.ppl_cache')
DATASETS = [
    ('fineweb-edu', PPL_CACHE_DIR / 'fwedu_sample-10BT_n5000000_seed42.npy'),
    ('openwebtext', PPL_CACHE_DIR / 'openwebtext_n5000000_seed42.npy'),
]

# ----- Logging -----
LOG_DIR = Path('/leonardo_work/AIFAC_S07_154/bshomali/modalities/Loop_MTP_paper_exp/ppl_logs_loopformer')
LOG_DIR.mkdir(parents=True, exist_ok=True)


def _setup_log(log_file: Path):
    fh = open(log_file, 'a')
    def log(*args, **kwargs):
        print(*args, **kwargs)              # stdout
        print(*args, **kwargs, file=fh, flush=True)
    return log, fh


def _ce_sum(logits: torch.Tensor, window: torch.Tensor) -> float:
    """Sum of token-level CE over a window. logits[t] predicts window[t+1]."""
    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_targets = window[:, 1:].contiguous()
    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_targets.view(-1),
        reduction='sum',
    )
    return loss.item()


def _make_windows(buf: np.ndarray):
    n_windows = len(buf) // MAX_CONTEXT_TOKENS
    w = buf[: n_windows * MAX_CONTEXT_TOKENS].reshape(n_windows, MAX_CONTEXT_TOKENS)
    return torch.from_numpy(w.astype(np.int64)), n_windows


def _load_model(spec: dict):
    """Build the loopformer GPT from the saved GPTConfig and load weights."""
    ckpt = torch.load(spec['path'], weights_only=False, map_location='cpu')
    gptconf = ckpt['config']                      # the GPTConfig pickled at save time
    model = LoopformerGPT(gptconf)

    state_dict = ckpt['model']
    unwanted_prefix = '_orig_mod.'                # from torch.compile, if present
    for k in list(state_dict.keys()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    return model, ckpt.get('iter_num')


def _eval_steps(spec: dict):
    """The eval-time recurrence argument, matching estimate_loss() in training."""
    return [1.0 / spec['L']] * spec['L']          # uniform trajectory summing to 1


# ----- Load datasets once (shared across all checkpoints) -----
print(f'python executable: {sys.executable}')
print(f'DEVICE = {DEVICE}   autocast = {AUTOCAST_DTYPE}')

prepared = []
for ds_name, ds_path in DATASETS:
    assert ds_path.exists(), f'cached buffer not found: {ds_path}'
    buf = np.load(ds_path)
    windows_t, n_windows = _make_windows(buf)
    scored = n_windows * (MAX_CONTEXT_TOKENS - 1)
    print(f'{ds_name}: {len(buf):,} tokens -> n_windows={n_windows}, scored_tokens={scored:,}')
    prepared.append((ds_name, windows_t, n_windows, scored))


# ----- Evaluate each checkpoint -----
for spec in CHECKPOINTS:
    if not spec['path'].exists():
        print(f"SKIP {spec['name']}: checkpoint not found ({spec['path']})")
        continue

    log, log_fh = _setup_log(LOG_DIR / f"{spec['name']}_ppl.log")
    log(f"\n=== {spec['name']} (loopformer, L={spec['L']}) ===")
    log(f"checkpoint: {spec['path']}")

    model, iter_num = _load_model(spec)
    model = model.to(DEVICE).eval()
    steps = _eval_steps(spec)
    log(f"loaded (iter_num={iter_num}); eval steps = {steps}")

    for ds_name, windows_t, n_windows, scored in prepared:
        nll_sum = 0.0
        for start in tqdm(range(0, n_windows, BATCH_SIZE),
                          desc=f"ppl[{ds_name}] {spec['name']}"):
            batch = windows_t[start:start + BATCH_SIZE].to(DEVICE, non_blocking=True)
            with torch.no_grad(), torch.autocast(device_type='cuda' if DEVICE == 'cuda' else 'cpu',
                                                 dtype=AUTOCAST_DTYPE, enabled=(DEVICE == 'cuda')):
                # pass targets to force full-sequence logits (the inference branch
                # only returns the last position). We discard the model's own loss.
                logits, _, _ = model(batch, batch, steps)
            nll_sum += _ce_sum(logits, batch)
            del logits

        nll_tok = nll_sum / scored
        log(f"{ds_name:>12s}: NLL/tok = {nll_tok:.4f}   PPL = {math.exp(nll_tok):.3f}   ({scored:,} tokens)")

    del model
    if DEVICE == 'cuda':
        torch.cuda.empty_cache()
    log_fh.close()

print('\nAll checkpoints evaluated.')
