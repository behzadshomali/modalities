import os
import sys
import math
import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

WORKSPACE_ROOT = Path('/raid/s3/opengptx/behzad_shomali')
MODALITIES_SRC = WORKSPACE_ROOT / 'modalities' / 'src'
if str(MODALITIES_SRC) not in sys.path:
    sys.path.insert(0, str(MODALITIES_SRC))

from modalities.evaluation.olmes_evaluator import load_modalities_model

def _checkpoint_subpath(chechkpoint_name: str) -> str:
    return os.path.join(chechkpoint_name, f"eid_{chechkpoint_name}-seen_steps_27960-seen_tokens_6871449600-target_steps_27964-target_tokens_6872432640")

def build_checkpoint_path(chechkpoint_name: str) -> str:
    subpath = _checkpoint_subpath(chechkpoint_name)
    primary = os.path.join(CHECKPOINT_PREFIX, subpath)
    if os.path.exists(primary):
        return primary
    fallback = os.path.join(CHECKPOINT_PREFIX_FALLBACK, subpath)
    if os.path.exists(fallback):
        return fallback
    return primary

# ----- Checkpoints -----
CHECKPOINT_PREFIX = "/leonardo_work/EUHPC_D21_101/bshomali/checkpoints/"
CHECKPOINT_PREFIX_FALLBACK = "/leonardo_scratch/large/userexternal/bshomali/checkpoints/"
CHECKPOINT_PATHS = [
    # "2026-05-07__07-37-14_abb524b3fc3370e2", #L=3
    # "2026-05-07__07-37-14_c2f3a32d5e38fbb9", # L=5,
    # "2026-05-08__07-26-00_139abaca038317c5", # baseline
    # "2026-05-08__02-12-28_139abaca038317c5", # baseline
    # "2026-05-08__07-24-48_04fffd25d37adc24", # baseline
    # "2026-05-08__02-07-35_661065fc2f4f796f", # L=11
    # "2026-05-17__00-57-54_5e9dbc75f3518e2e", # L=9
    # "2026-05-18__19-30-56_169892cda08b4809", # L=7

    # "2026-05-27__21-41-35_edc0621911083e45", # L=3 aligned
    # "2026-05-28__01-27-04_7dac93dbde1d0c9e", # L=5 aligned
    # "2026-05-28__05-38-40_2d5a0496afcf700f", # L=7 aligned
    # "2026-05-30__12-15-57_129317f30a91da23", # L=9 aligned
    # "2026-06-01__10-45-07_d85441c844f8f306", # L=11 aligned

    # "2026-06-06__13-48-25_e353353651ec18da", # L=3
    # "2026-06-06__14-00-43_b9a1710184be7088", # L=7
    # "2026-06-06__14-43-38_db13715cd29b81fc", # L=9
    # "2026-06-06__14-43-41_67c83576d264bbe0", # L=11
    

    # "2026-05-28__05-49-33_67c83576d264bbe0", # L=11 non-tuned
    # "2026-05-30__16-59-02_8313665c2a63f9be", # L=13 non-tuned
    # "2026-05-29__00-46-22_fc14f589951152bd",  # L=15 non-tuned

    # "2026-06-06__14-46-06_8313665c2a63f9be", # L=13
    # "2026-06-06__15-12-28_fc14f589951152bd", # L=15
    "2026-04-30__19-55-28_822e53e158fe8987" # non-looped
]
CONFIG_PATH = None    # non-DCP: path to config yaml. DCP: None.
MODEL_KEY = 'model_raw'

# ----- Device / context -----
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MAX_CONTEXT_TOKENS = 2048
BATCH_SIZE = 2  # forward pass micro-batch (windows per fwd)

# ----- Evaluation budget (kept fixed across runs for comparability) -----
N_TOKENS_BUDGET = 5_000_000
STREAM_SEED = 42
DATASET_NAME = 'HuggingFaceFW/fineweb-edu'
DATASET_CONFIG = 'sample-10BT'
DATASET_SPLIT = 'train'
TEXT_KEY = 'text'

# ----- Token-buffer cache (so every run uses the same tokens) -----
TOKEN_CACHE_DIR = Path('/leonardo_work/EUHPC_D21_101/bshomali/modalities/Loop_MTP_paper_exp/.ppl_cache')
TOKEN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
# The cache key encodes everything that affects the token sequence.
# It does NOT include the checkpoint — the same buffer is reused across checkpoints.
TOKEN_CACHE_FILE = TOKEN_CACHE_DIR / (
    f'fwedu_{DATASET_CONFIG}_n{N_TOKENS_BUDGET}_seed{STREAM_SEED}.npy'
)

# ----- OWT dataset -----
OWT_DATASET_NAME = 'Skylion007/openwebtext'
OWT_DATASET_CONFIG = None
OWT_TOKEN_CACHE_FILE = TOKEN_CACHE_DIR / (
    f'openwebtext_n{N_TOKENS_BUDGET}_seed{STREAM_SEED}.npy'
)

# ----- Math dataset (Nemotron-CC-Math, pre-tokenized *.pbin) -----
# Tokens are read directly from the packed binary (no streaming/tokenization).
MATH_PBIN_PATH = (
    '/leonardo/pub/userexternal/bshomali/data/data/'
    'nvidia___nemotron-cc-math-v1_JSONL/mem_map_gpt2/'
    'nemtron_24_effective_layers_proj/Nemotron-CC-Math-v1_train_4plus_part1.pbin'
)
MATH_TOKEN_CACHE_FILE = TOKEN_CACHE_DIR / (
    f'nemotron_math_part1_n{N_TOKENS_BUDGET}_seed{STREAM_SEED}.npy'
)

# ----- Logging -----
LOG_DIR = Path('/leonardo_work/EUHPC_D21_101/bshomali/modalities/Loop_MTP_paper_exp/ppl_logs')
LOG_DIR.mkdir(parents=True, exist_ok=True)

def _setup_log(log_file: Path):
    fh = open(log_file, 'a')
    def log(*args, **kwargs):
        print(*args, **kwargs, file=fh, flush=True)
    return log, fh

# ----- MTP / per-recurrence -----
# Skip per-recurrence (intermediate iteration) perplexities; report `main` only.
REPORT_PER_RECURRENCE = False


# ----- Helper functions -----

def _get_eos_id(tok):
    hf = tok.tokenizer if hasattr(tok, 'tokenizer') else tok
    for attr in ('eos_token_id', 'eot_token_id'):
        v = getattr(hf, attr, None)
        if v is not None:
            return int(v)
    return None

def build_token_buffer(tokenizer, n_tokens: int, seed: int) -> np.ndarray:
    from datasets import load_dataset

    ds = load_dataset(
        DATASET_NAME, name=DATASET_CONFIG, split=DATASET_SPLIT, streaming=True
    )
    # Deterministic order: shuffle the stream with a fixed seed and small buffer.
    ds = ds.shuffle(seed=seed, buffer_size=10_000)

    eos_id = _get_eos_id(tokenizer)
    buf = np.empty(n_tokens, dtype=np.uint32)
    filled = 0
    pbar = tqdm(total=n_tokens, desc='tokenizing', unit='tok')
    for row in ds:
        text = row.get(TEXT_KEY, '')
        if not text:
            continue
        ids = tokenizer.tokenize(text)
        if eos_id is not None:
            ids = list(ids) + [eos_id]
        remaining = n_tokens - filled
        take = min(len(ids), remaining)
        buf[filled:filled + take] = ids[:take]
        filled += take
        pbar.update(take)
        if filled >= n_tokens:
            break
    pbar.close()
    assert filled == n_tokens, f'only collected {filled}/{n_tokens} tokens'
    return buf

def build_token_buffer_from(
    tokenizer,
    n_tokens: int,
    seed: int,
    dataset_name: str,
    dataset_config=None,
    dataset_split: str = "train",
    text_key: str = "text",
) -> np.ndarray:
    from datasets import load_dataset

    ds = load_dataset(
        dataset_name, name=dataset_config, split=dataset_split, streaming=True
    )
    ds = ds.shuffle(seed=seed, buffer_size=10_000)

    eos_id = _get_eos_id(tokenizer)
    buf = np.empty(n_tokens, dtype=np.uint32)
    filled = 0
    pbar = tqdm(total=n_tokens, desc=f'tokenizing[{dataset_name}]', unit='tok')
    for row in ds:
        text = row.get(text_key, '')
        if not text:
            continue
        ids = tokenizer.tokenize(text)
        if eos_id is not None:
            ids = list(ids) + [eos_id]
        remaining = n_tokens - filled
        take = min(len(ids), remaining)
        buf[filled:filled + take] = ids[:take]
        filled += take
        pbar.update(take)
        if filled >= n_tokens:
            break
    pbar.close()
    assert filled == n_tokens, f'only collected {filled}/{n_tokens} tokens'
    return buf

# ----- Packed-binary (*.pbin) reader -----
# modalities EmbeddedStreamData header layout:
#   bytes [0:8)   -> data section length (uint64, little-endian)
#   bytes [8:12)  -> token size in bytes (uint32, little-endian)
#   bytes [12:12+data_len) -> tokens (uint{8,16,32}, little-endian), continuously packed
_PBIN_HEADER_BYTES = 12  # 8 (data len) + 4 (token-size descriptor)
_PBIN_DTYPE_BY_TOKEN_SIZE = {1: np.uint8, 2: np.uint16, 4: np.uint32}


def build_pbin_windows(
    pbin_path: str, n_tokens: int, seed: int, context_len: int
) -> np.ndarray:
    """Sample ~`n_tokens` tokens from a packed *.pbin as random fixed-length windows.

    Windows of `context_len` tokens are drawn from uniformly-random start positions
    scattered across the whole file (deterministic given `seed`), so the sample is
    representative of the full token distribution rather than one contiguous region.
    Returns an int64 array of shape (n_windows, context_len).
    """
    with open(pbin_path, 'rb') as fh:
        data_len = int.from_bytes(fh.read(8), 'little')
        token_size = int.from_bytes(fh.read(4), 'little')
    dtype = _PBIN_DTYPE_BY_TOKEN_SIZE[token_size]
    total_tokens = data_len // token_size
    data = np.memmap(
        pbin_path, mode='r', dtype=dtype, offset=_PBIN_HEADER_BYTES, shape=(total_tokens,)
    )

    n_windows = n_tokens // context_len
    max_start = total_tokens - context_len
    assert n_windows > 0 and max_start > 0, (
        f'pbin too small: total_tokens={total_tokens}, context_len={context_len}'
    )
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max_start + 1, size=n_windows, dtype=np.int64)

    windows = np.empty((n_windows, context_len), dtype=np.int64)
    for i, s in enumerate(tqdm(starts, desc=f'sampling[{Path(pbin_path).name}]', unit='win')):
        windows[i] = data[s:s + context_len].astype(np.int64)
    return windows


def _ce_sum(logits: torch.Tensor, targets: torch.Tensor) -> float:
    # logits: (B, T, V). Predict targets[:, 1:] from logits[:, :-1].
    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_targets = targets[:, 1:].contiguous()
    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_targets.view(-1),
        reduction='sum',
    )
    return loss.item()


# ----- CLI: which datasets to evaluate on -----
_DATASET_ALIASES = {
    'fwedu': 'fineweb-edu',
    'fineweb-edu': 'fineweb-edu',
    'owt': 'owt',
    'openwebtext': 'owt',
    'math': 'math',
    'nemotron-math': 'math',
}
_parser = argparse.ArgumentParser(description='Perplexity evaluation over checkpoints.')
_parser.add_argument(
    '--datasets',
    nargs='+',
    choices=sorted(_DATASET_ALIASES.keys()),
    default=None,
    help='Which datasets to evaluate on (fineweb-edu/fwedu, owt/openwebtext, '
         'math/nemotron-math). If omitted, evaluate on the Nemotron math pbin only.',
)
_args, _ = _parser.parse_known_args()
if _args.datasets is None:
    SELECTED_DATASETS = {'math'}
else:
    SELECTED_DATASETS = {_DATASET_ALIASES[d] for d in _args.datasets}
EVAL_FWEDU = 'fineweb-edu' in SELECTED_DATASETS
EVAL_OWT = 'owt' in SELECTED_DATASETS
EVAL_MATH = 'math' in SELECTED_DATASETS
print(f'Datasets to evaluate: {sorted(SELECTED_DATASETS)}')


# ----- Validate checkpoints -----
assert CHECKPOINT_PATHS, 'CHECKPOINT_PATHS must not be empty'
for _cp in CHECKPOINT_PATHS:
    _cp = build_checkpoint_path(_cp)
    assert os.path.exists(_cp), f'Checkpoint not found: {_cp!r}'

print(f'python executable: {sys.executable}')
print(f'DEVICE = {DEVICE}')
print(f'Checkpoints to evaluate: {len(CHECKPOINT_PATHS)}')


# ----- Step 1: load tokenizer from first checkpoint (CPU) -----
print('Loading tokenizer from first checkpoint...')
_tmp_tok = tempfile.mkdtemp(prefix='modalities_converted_')
_init_model, tokenizer, _ = load_modalities_model(
    checkpoint_path=build_checkpoint_path(CHECKPOINT_PATHS[0]),
    config_path=CONFIG_PATH,
    model_key=MODEL_KEY,
    converted_output_dir=_tmp_tok,
)
print('Tokenizer ready. Building/checking dataset caches...')


# ----- Step 2: build all dataset caches -----
if EVAL_FWEDU:
    if TOKEN_CACHE_FILE.exists():
        token_buffer = np.load(TOKEN_CACHE_FILE)
        print(f'Loaded cached token buffer: {TOKEN_CACHE_FILE} ({len(token_buffer):,} tokens)')
    else:
        token_buffer = build_token_buffer(tokenizer, N_TOKENS_BUDGET, STREAM_SEED)
        np.save(TOKEN_CACHE_FILE, token_buffer)
        print(f'Built and cached token buffer at {TOKEN_CACHE_FILE} ({len(token_buffer):,} tokens)')

    assert len(token_buffer) == N_TOKENS_BUDGET

    n_windows = len(token_buffer) // MAX_CONTEXT_TOKENS
    windows = token_buffer[: n_windows * MAX_CONTEXT_TOKENS].reshape(n_windows, MAX_CONTEXT_TOKENS)
    windows_t = torch.from_numpy(windows.astype(np.int64))
    total_scored_tokens = n_windows * (MAX_CONTEXT_TOKENS - 1)
    print(f'FineWeb-Edu: n_windows={n_windows}, scored_tokens={total_scored_tokens:,}')

if EVAL_OWT:
    if OWT_TOKEN_CACHE_FILE.exists():
        owt_token_buffer = np.load(OWT_TOKEN_CACHE_FILE)
        print(f'Loaded cached token buffer: {OWT_TOKEN_CACHE_FILE} ({len(owt_token_buffer):,} tokens)')
    else:
        owt_token_buffer = build_token_buffer_from(
            tokenizer,
            n_tokens=N_TOKENS_BUDGET,
            seed=STREAM_SEED,
            dataset_name=OWT_DATASET_NAME,
            dataset_config=OWT_DATASET_CONFIG,
        )
        np.save(OWT_TOKEN_CACHE_FILE, owt_token_buffer)
        print(f'Built and cached token buffer at {OWT_TOKEN_CACHE_FILE} ({len(owt_token_buffer):,} tokens)')

    assert len(owt_token_buffer) == N_TOKENS_BUDGET

    owt_n_windows = len(owt_token_buffer) // MAX_CONTEXT_TOKENS
    owt_windows = owt_token_buffer[: owt_n_windows * MAX_CONTEXT_TOKENS].reshape(owt_n_windows, MAX_CONTEXT_TOKENS)
    owt_windows_t = torch.from_numpy(owt_windows.astype(np.int64))
    owt_total_scored_tokens = owt_n_windows * (MAX_CONTEXT_TOKENS - 1)
    print(f'OWT: n_windows={owt_n_windows}, scored_tokens={owt_total_scored_tokens:,}')

if EVAL_MATH:
    if MATH_TOKEN_CACHE_FILE.exists():
        math_windows = np.load(MATH_TOKEN_CACHE_FILE)
        print(f'Loaded cached math windows: {MATH_TOKEN_CACHE_FILE} '
              f'({math_windows.shape[0]:,} windows)')
    else:
        math_windows = build_pbin_windows(
            MATH_PBIN_PATH, N_TOKENS_BUDGET, STREAM_SEED, MAX_CONTEXT_TOKENS
        )
        np.save(MATH_TOKEN_CACHE_FILE, math_windows)
        print(f'Built and cached math windows at {MATH_TOKEN_CACHE_FILE} '
              f'({math_windows.shape[0]:,} windows)')

    math_n_windows = math_windows.shape[0]
    math_windows_t = torch.from_numpy(math_windows.astype(np.int64))
    math_total_scored_tokens = math_n_windows * (MAX_CONTEXT_TOKENS - 1)
    print(f'Math: n_windows={math_n_windows}, scored_tokens={math_total_scored_tokens:,}')

print('All dataset caches ready.')


# ----- Step 3: evaluate each checkpoint -----
for i, checkpoint_path in enumerate(CHECKPOINT_PATHS):
    checkpoint_path = build_checkpoint_path(checkpoint_path)
    run_id = Path(checkpoint_path).parent.name
    log, _log_fh = _setup_log(LOG_DIR / f'{run_id}_ppl.log')

    log(f'=== Run: {run_id} ===')
    log(f'checkpoint: {checkpoint_path}')
    log(f'python executable: {sys.executable}')
    log(f'DEVICE = {DEVICE}')

    if i == 0:
        model = _init_model
        del _init_model
    else:
        _tmp = tempfile.mkdtemp(prefix='modalities_converted_')
        model, _, _ = load_modalities_model(
            checkpoint_path=checkpoint_path,
            config_path=CONFIG_PATH,
            model_key=MODEL_KEY,
            converted_output_dir=_tmp,
        )

    model = model.to(DEVICE)
    model.eval()
    model.need_mtp_logits = True
    log('Model loaded on GPU.')

    def forward_outputs(input_ids: torch.Tensor) -> dict:
        with torch.no_grad():
            out = model({'input_ids': input_ids})
        return out["logits"]

    # Detect whether per-recurrence logits are available & meaningful for this checkpoint.
    if EVAL_FWEDU:
        _probe_windows = windows_t
    elif EVAL_OWT:
        _probe_windows = owt_windows_t
    else:
        _probe_windows = math_windows_t
    with torch.no_grad():
        probe = forward_outputs(_probe_windows[:1].to(DEVICE))
    has_per_recurrence = (
        REPORT_PER_RECURRENCE
        and 'each_recurrence_logits' in probe
        and probe['each_recurrence_logits'] is not None
        and probe['each_recurrence_logits'].shape[0] > 1
        # Filler values are exactly -1000 (see gpt2_model.py); detect by checking max.
        and probe['each_recurrence_logits'][-1].max().item() > -999.0
    )
    n_recurrences = int(probe['each_recurrence_logits'].shape[0]) if has_per_recurrence else 0
    log(f'per-recurrence reporting: {has_per_recurrence}  (n={n_recurrences})')
    del probe
    torch.cuda.empty_cache()

    # --- FineWeb-Edu ---
    if EVAL_FWEDU:
        nll_main_sum = 0.0
        nll_rec_sum = [0.0] * n_recurrences if has_per_recurrence else []

        for start in tqdm(range(0, n_windows, BATCH_SIZE), desc=f'ppl[fwedu] {run_id}'):
            batch = windows_t[start:start + BATCH_SIZE].to(DEVICE, non_blocking=True)
            out = forward_outputs(batch)
            nll_main_sum += _ce_sum(out['logits'], batch)
            if has_per_recurrence:
                rec_logits = out['each_recurrence_logits']  # (K, B, T, V)
                for r in range(n_recurrences):
                    nll_rec_sum[r] += _ce_sum(rec_logits[r], batch)
            del out

        ppl_main = math.exp(nll_main_sum / total_scored_tokens)
        log(f'\n=== Perplexity on {DATASET_NAME}/{DATASET_CONFIG}, {total_scored_tokens:,} tokens ===')
        log(f'main:        NLL/tok = {nll_main_sum / total_scored_tokens:.4f}   PPL = {ppl_main:.3f}')
        if has_per_recurrence:
            for r in range(n_recurrences):
                nll_tok = nll_rec_sum[r] / total_scored_tokens
                label = 'combined[0]' if r == 0 else f'recurrence[{r}]'
                log(f'{label:>14s}: NLL/tok = {nll_tok:.4f}   PPL = {math.exp(nll_tok):.3f}')

    # --- OpenWebText ---
    if EVAL_OWT:
        owt_nll_main_sum = 0.0
        owt_nll_rec_sum = [0.0] * n_recurrences if has_per_recurrence else []

        for start in tqdm(range(0, owt_n_windows, BATCH_SIZE), desc=f'ppl[owt] {run_id}'):
            batch = owt_windows_t[start:start + BATCH_SIZE].to(DEVICE, non_blocking=True)
            out = forward_outputs(batch)
            main_logits = out['logits'] if isinstance(out, dict) else out
            owt_nll_main_sum += _ce_sum(main_logits, batch)
            if has_per_recurrence and isinstance(out, dict):
                rec_logits = out['each_recurrence_logits']
                for r in range(n_recurrences):
                    owt_nll_rec_sum[r] += _ce_sum(rec_logits[r], batch)
            del out

        owt_ppl_main = math.exp(owt_nll_main_sum / owt_total_scored_tokens)
        log(f'\n=== Perplexity on {OWT_DATASET_NAME}, {owt_total_scored_tokens:,} tokens ===')
        log(f'main:        NLL/tok = {owt_nll_main_sum / owt_total_scored_tokens:.4f}   PPL = {owt_ppl_main:.3f}')
        if has_per_recurrence:
            for r in range(n_recurrences):
                nll_tok = owt_nll_rec_sum[r] / owt_total_scored_tokens
                label = 'combined[0]' if r == 0 else f'recurrence[{r}]'
                log(f'{label:>14s}: NLL/tok = {nll_tok:.4f}   PPL = {math.exp(nll_tok):.3f}')

    # --- Nemotron-CC-Math (pbin) ---
    if EVAL_MATH:
        math_nll_main_sum = 0.0
        math_nll_rec_sum = [0.0] * n_recurrences if has_per_recurrence else []

        for start in tqdm(range(0, math_n_windows, BATCH_SIZE), desc=f'ppl[math] {run_id}'):
            batch = math_windows_t[start:start + BATCH_SIZE].to(DEVICE, non_blocking=True)
            out = forward_outputs(batch)
            main_logits = out['logits'] if isinstance(out, dict) else out
            math_nll_main_sum += _ce_sum(main_logits, batch)
            if has_per_recurrence and isinstance(out, dict):
                rec_logits = out['each_recurrence_logits']
                for r in range(n_recurrences):
                    math_nll_rec_sum[r] += _ce_sum(rec_logits[r], batch)
            del out

        math_ppl_main = math.exp(math_nll_main_sum / math_total_scored_tokens)
        log(f'\n=== Perplexity on Nemotron-CC-Math (part1.pbin), '
            f'{math_total_scored_tokens:,} tokens ===')
        log(f'main:        NLL/tok = {math_nll_main_sum / math_total_scored_tokens:.4f}   '
            f'PPL = {math_ppl_main:.3f}')
        if has_per_recurrence:
            for r in range(n_recurrences):
                nll_tok = math_nll_rec_sum[r] / math_total_scored_tokens
                label = 'combined[0]' if r == 0 else f'recurrence[{r}]'
                log(f'{label:>14s}: NLL/tok = {nll_tok:.4f}   PPL = {math.exp(nll_tok):.3f}')

    del model
    torch.cuda.empty_cache()
    _log_fh.close()
    print(f'Done: {run_id}  (log: {LOG_DIR / (run_id + "_ppl.log")})')

print('All checkpoints evaluated.')