"""Perplexity evaluation for the LoopMTP rebuttal tasks.

Same protocol as `perplexity.py` / `perplexity_expert.py` (same cached 5M-token
FineWeb-Edu, OpenWebText and Nemotron-CC-Math buffers, same seed, same 2048-token
windows), so the numbers are directly comparable with `ppl_logs/`. What this adds
is bookkeeping: checkpoints are discovered per rebuttal task and each task's
results land in its own folder under `rebuttal_results/`.

Checkpoints are discovered by content-hashing every yaml under
`config_files/training/loop_MTP_paper/rebuttal/` and matching it against the
config each run copied into its checkpoint directory. That means no hardcoded
experiment ids, and re-running picks up whatever has finished since. Only runs
that reached their target step are eligible; the two step schedules in play
(27,868 for the cc+math mix, 27,964 for the math-only "expert" mix) are both
handled because the final step is read off the checkpoint directory name.

Usage:
    python perplexity_rebuttal.py --list                 # inventory, no GPU needed
    python perplexity_rebuttal.py --task task5
    python perplexity_rebuttal.py --task all --shard 0 --num-shards 4
"""

import os
import re
import sys
import math
import json
import glob
import subprocess
import hashlib
import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
MODALITIES_SRC = REPO_ROOT / 'src'
if MODALITIES_SRC.is_dir() and str(MODALITIES_SRC) not in sys.path:
    sys.path.insert(0, str(MODALITIES_SRC))

REBUTTAL_CONFIG_DIR = REPO_ROOT / 'config_files/training/loop_MTP_paper/rebuttal'
CHECKPOINT_ROOTS = [
    Path('/leonardo_scratch/large/userexternal/bshomali/checkpoints'),
    Path('/leonardo_work/AIFAC_S07_154/bshomali/checkpoints'),
]

CONFIG_PATH = None    # non-DCP: path to config yaml. DCP: None.
MODEL_KEY = 'model_raw'

# ----- Device / context -----
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MAX_CONTEXT_TOKENS = 2048
BATCH_SIZE = 3  # forward pass micro-batch (windows per fwd)

# ----- Evaluation budget (kept fixed across runs for comparability) -----
N_TOKENS_BUDGET = 5_000_000
STREAM_SEED = 42

DATASET_NAME = 'HuggingFaceFW/fineweb-edu'
DATASET_CONFIG = 'sample-10BT'
DATASET_SPLIT = 'train'
TEXT_KEY = 'text'

OWT_DATASET_NAME = 'Skylion007/openwebtext'
OWT_DATASET_CONFIG = None

# Nemotron-CC-Math held-out shard (pre-tokenized), the in-domain set for the
# math-only "expert" runs. Part 1 is not in any run's training mix.
MATH_PBIN_PATH = (
    '/leonardo/pub/userexternal/bshomali/data/data/'
    'nvidia___nemotron-cc-math-v1_JSONL/mem_map_gpt2/'
    'nemtron_24_effective_layers_proj/Nemotron-CC-Math-v1_train_4plus_part1.pbin'
)

# ----- Token-buffer cache (shared with perplexity.py: same tokens for every run) -----
TOKEN_CACHE_DIR = HERE / '.ppl_cache'
TOKEN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
TOKEN_CACHE_FILE = TOKEN_CACHE_DIR / f'fwedu_{DATASET_CONFIG}_n{N_TOKENS_BUDGET}_seed{STREAM_SEED}.npy'
OWT_TOKEN_CACHE_FILE = TOKEN_CACHE_DIR / f'openwebtext_n{N_TOKENS_BUDGET}_seed{STREAM_SEED}.npy'
MATH_TOKEN_CACHE_FILE = TOKEN_CACHE_DIR / f'nemotron_math_part1_n{N_TOKENS_BUDGET}_seed{STREAM_SEED}.npy'

RESULTS_ROOT = HERE / 'rebuttal_results'

REPORT_PER_RECURRENCE = True

_PBIN_HEADER_BYTES = 12
_PBIN_DTYPE_BY_TOKEN_SIZE = {1: np.uint8, 2: np.uint16, 4: np.uint32}

# The math-only ("expert") runs train on Nemotron-CC-Math alone, so the held-out
# math shard is their in-domain set and gets evaluated in addition to the two web
# corpora. Everything else follows perplexity.py and reports fwedu + owt only.
MATH_ONLY_TASKS = {'task6', 'task12'}
MATH_ONLY_PATH_MARKER = 'mathonly'


# ----- Checkpoint discovery -----

_EID_RE = re.compile(
    r"seen_steps_(\d+)-seen_tokens_(\d+)-target_steps_(\d+)-target_tokens_(\d+)$"
)


def _slug(rel_config_path: str) -> str:
    """task11/mathonly/7MTP_noAlign_lastOnly.yaml -> mathonly__7MTP_noAlign_lastOnly"""
    parts = Path(rel_config_path).with_suffix('').parts
    return '__'.join(parts[1:]) if len(parts) > 1 else parts[0]


def discover_checkpoints() -> dict:
    """Map rebuttal task -> list of completed runs, by config content hash.

    Returns {task: [ {config, slug, experiment_id, checkpoint, seen_steps,
                      target_steps, math_only}, ... ]}
    """
    by_hash = {}
    for p in sorted(REBUTTAL_CONFIG_DIR.glob('**/*.yaml')):
        rel = str(p.relative_to(REBUTTAL_CONFIG_DIR))
        by_hash.setdefault(hashlib.md5(p.read_bytes()).hexdigest(), []).append(rel)

    found = {}
    for root in CHECKPOINT_ROOTS:
        if not root.is_dir():
            continue
        for d in sorted(root.glob('*/')):
            yamls = [y for y in d.glob('*.yaml') if not y.name.endswith('.resolved')]
            if not yamls:
                continue
            h = hashlib.md5(yamls[0].read_bytes()).hexdigest()
            if h not in by_hash:
                continue
            rel = by_hash[h][0]
            if '/' not in rel:
                continue  # a top-level reference config, not a task
            task = Path(rel).parts[0]

            best = None
            for e in d.glob('eid_*'):
                m = _EID_RE.search(e.name)
                if not m:
                    continue
                seen, _, target, _ = map(int, m.groups())
                if best is None or seen > best[0]:
                    best = (seen, target, e)
            if best is None:
                continue
            seen, target, ckpt = best
            if seen < target - 10:
                continue  # still training / died early

            entry = {
                'config': rel,
                'slug': _slug(rel),
                'experiment_id': d.name,
                'checkpoint': str(ckpt),
                'seen_steps': seen,
                'target_steps': target,
                'math_only': (task in MATH_ONLY_TASKS) or (MATH_ONLY_PATH_MARKER in rel),
            }
            entries = found.setdefault(task, [])
            dup = next((x for x in entries if x['config'] == rel), None)
            if dup is None:
                entries.append(entry)
            elif entry['experiment_id'] > dup['experiment_id']:
                # Same config finished twice (e.g. a warmstarted rerun): keep the newest.
                entries[entries.index(dup)] = entry

    for task in found:
        found[task].sort(key=lambda x: x['config'])
    return found


# ----- Dataset helpers -----

def _get_eos_id(tok):
    hf = tok.tokenizer if hasattr(tok, 'tokenizer') else tok
    for attr in ('eos_token_id', 'eot_token_id'):
        v = getattr(hf, attr, None)
        if v is not None:
            return int(v)
    return None


def build_token_buffer_from(tokenizer, n_tokens, seed, dataset_name,
                            dataset_config=None, dataset_split="train", text_key="text"):
    from datasets import load_dataset

    ds = load_dataset(dataset_name, name=dataset_config, split=dataset_split, streaming=True)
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
        take = min(len(ids), n_tokens - filled)
        buf[filled:filled + take] = ids[:take]
        filled += take
        pbar.update(take)
        if filled >= n_tokens:
            break
    pbar.close()
    assert filled == n_tokens, f'only collected {filled}/{n_tokens} tokens'
    return buf


def build_pbin_windows(pbin_path, n_tokens, seed, context_len):
    """Sample ~`n_tokens` tokens from a packed *.pbin as random fixed-length windows."""
    with open(pbin_path, 'rb') as fh:
        data_len = int.from_bytes(fh.read(8), 'little')
        token_size = int.from_bytes(fh.read(4), 'little')
    dtype = _PBIN_DTYPE_BY_TOKEN_SIZE[token_size]
    total_tokens = data_len // token_size
    data = np.memmap(pbin_path, mode='r', dtype=dtype,
                     offset=_PBIN_HEADER_BYTES, shape=(total_tokens,))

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


# ----- CLI -----
_DATASET_ALIASES = {
    'fwedu': 'fineweb-edu', 'fineweb-edu': 'fineweb-edu',
    'owt': 'owt', 'openwebtext': 'owt',
    'math': 'math', 'nemotron-math': 'math',
}

_parser = argparse.ArgumentParser(description='Perplexity evaluation for the rebuttal tasks.')
_parser.add_argument('--task', default=None,
                     help="Rebuttal task (e.g. task5), or 'all'. Results go to rebuttal_results/<task>/.")
_parser.add_argument('--list', action='store_true',
                     help='Print the discovered inventory and exit (no GPU needed).')
_parser.add_argument('--datasets', nargs='+', choices=sorted(_DATASET_ALIASES.keys()), default=None,
                     help='Override which datasets to evaluate. Default: fwedu+owt, '
                          'plus math for the math-only expert runs.')
_parser.add_argument('--shard', type=int, default=0, help='This process\'s shard index.')
_parser.add_argument('--num-shards', type=int, default=1,
                     help='Split the checkpoint list across N processes (one per GPU).')
_parser.add_argument('--only', nargs='+', default=None,
                     help='Restrict to these run slugs (as printed by --list).')
_parser.add_argument('--clear-claims', action='store_true',
                     help='Delete stale .claim files left by killed jobs, then exit.')
_parser.add_argument('--force', action='store_true',
                     help='Re-evaluate checkpoints that already have a result file.')
_args = _parser.parse_args()

if _args.clear_claims:
    stale = sorted(RESULTS_ROOT.glob('*/*.claim'))
    for c in stale:
        print(f'removing {c}')
        c.unlink()
    print(f'{len(stale)} claim file(s) removed.')
    sys.exit(0)

INVENTORY = discover_checkpoints()

if _args.list or _args.task is None:
    total = 0
    for task in sorted(INVENTORY):
        print(f'\n{task}:')
        for e in INVENTORY[task]:
            flag = ' [math-only]' if e['math_only'] else ''
            print(f"  {e['slug']:38s} {e['experiment_id']:40s} "
                  f"{e['seen_steps']}/{e['target_steps']}{flag}")
            total += 1
    print(f'\n{total} completed rebuttal checkpoints across {len(INVENTORY)} tasks.')
    if _args.task is None and not _args.list:
        print('\nPass --task <name> or --task all to evaluate.')
    sys.exit(0)

if _args.task == 'all':
    WORK = [(t, e) for t in sorted(INVENTORY) for e in INVENTORY[t]]
else:
    if _args.task not in INVENTORY:
        sys.exit(f'No completed checkpoints discovered for {_args.task!r}. '
                 f'Known: {sorted(INVENTORY)}')
    WORK = [(_args.task, e) for e in INVENTORY[_args.task]]

if _args.only:
    want_slugs = set(_args.only)
    WORK = [(t, e) for t, e in WORK if e['slug'] in want_slugs]
    missing = want_slugs - {e['slug'] for _, e in WORK}
    if missing:
        sys.exit(f'--only slugs not found among completed checkpoints: {sorted(missing)}')

WORK = WORK[_args.shard::_args.num_shards]


def _claim_is_stale(path) -> bool:
    """A claim is stale if the SLURM job that wrote it is no longer in the queue.

    Without this, a worker killed at its walltime would leave a claim behind and
    every later job would silently skip that checkpoint.
    """
    try:
        first = path.read_text().split()[0]
    except (OSError, IndexError):
        return True
    if first == 'local':
        return True
    try:
        out = subprocess.run(['squeue', '-h', '-j', first, '-o', '%i'],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False  # cannot tell -> assume the owner is alive
    return out.returncode != 0 or not out.stdout.strip()


def _claim(task: str, slug: str) -> bool:
    """Atomically claim a checkpoint so two workers never evaluate the same one.

    Shards of one job partition the list and so never collide, but a resubmitted
    sbatch (the documented way to pick up newly-finished runs) can overlap with a
    job that is still going. O_EXCL makes the claim the single source of truth,
    and a claim whose owning job has left the queue is taken over automatically.
    """
    d = RESULTS_ROOT / task
    d.mkdir(parents=True, exist_ok=True)
    path = d / f'{slug}.claim'
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if not _claim_is_stale(path):
                return False
            print(f'taking over stale claim: {task}/{slug}')
            try:
                path.unlink()
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(fd, 'w') as fh:
            fh.write(f"{os.environ.get('SLURM_JOB_ID', 'local')} pid={os.getpid()}\n")
        return True
    return False


kept = []
for task, e in WORK:
    if not _args.force and (RESULTS_ROOT / task / f"{e['slug']}.json").exists():
        print(f"skip (already evaluated): {task}/{e['slug']}")
        continue
    if not _claim(task, e['slug']):
        print(f"skip (claimed by another worker): {task}/{e['slug']}")
        continue
    kept.append((task, e))
WORK = kept

if not WORK:
    print('Nothing to do.')
    sys.exit(0)

# Union of datasets needed across this shard, so each buffer is built once.
def datasets_for(entry) -> set:
    if _args.datasets is not None:
        return {_DATASET_ALIASES[d] for d in _args.datasets}
    return {'fineweb-edu', 'owt', 'math'} if entry['math_only'] else {'fineweb-edu', 'owt'}

NEEDED = set().union(*(datasets_for(e) for _, e in WORK))
EVAL_FWEDU = 'fineweb-edu' in NEEDED
EVAL_OWT = 'owt' in NEEDED
EVAL_MATH = 'math' in NEEDED

print(f'shard {_args.shard}/{_args.num_shards}: {len(WORK)} checkpoint(s)')
for task, e in WORK:
    print(f"  {task}/{e['slug']}")
print(f'Datasets needed: {sorted(NEEDED)}')
print(f'python executable: {sys.executable}')
print(f'DEVICE = {DEVICE}')

from modalities.evaluation.olmes_evaluator import load_modalities_model


def _setup_log(log_file: Path):
    fh = open(log_file, 'a')

    def log(*a, **kw):
        print(*a, **kw, file=fh, flush=True)
        print(*a, **kw, flush=True)
    return log, fh


# ----- Load tokenizer from the first checkpoint -----
print('Loading tokenizer from first checkpoint...')
_tmp_tok = tempfile.mkdtemp(prefix='modalities_converted_')
_init_model, tokenizer, _ = load_modalities_model(
    checkpoint_path=WORK[0][1]['checkpoint'],
    config_path=CONFIG_PATH,
    model_key=MODEL_KEY,
    converted_output_dir=_tmp_tok,
)

# ----- Build dataset caches -----
if EVAL_FWEDU:
    if TOKEN_CACHE_FILE.exists():
        token_buffer = np.load(TOKEN_CACHE_FILE)
    else:
        token_buffer = build_token_buffer_from(
            tokenizer, N_TOKENS_BUDGET, STREAM_SEED, DATASET_NAME,
            DATASET_CONFIG, DATASET_SPLIT, TEXT_KEY)
        np.save(TOKEN_CACHE_FILE, token_buffer)
    assert len(token_buffer) == N_TOKENS_BUDGET
    n_windows = len(token_buffer) // MAX_CONTEXT_TOKENS
    windows_t = torch.from_numpy(
        token_buffer[: n_windows * MAX_CONTEXT_TOKENS]
        .reshape(n_windows, MAX_CONTEXT_TOKENS).astype(np.int64))
    total_scored_tokens = n_windows * (MAX_CONTEXT_TOKENS - 1)
    print(f'FineWeb-Edu: n_windows={n_windows}, scored_tokens={total_scored_tokens:,}')

if EVAL_OWT:
    if OWT_TOKEN_CACHE_FILE.exists():
        owt_token_buffer = np.load(OWT_TOKEN_CACHE_FILE)
    else:
        owt_token_buffer = build_token_buffer_from(
            tokenizer, N_TOKENS_BUDGET, STREAM_SEED,
            OWT_DATASET_NAME, OWT_DATASET_CONFIG)
        np.save(OWT_TOKEN_CACHE_FILE, owt_token_buffer)
    assert len(owt_token_buffer) == N_TOKENS_BUDGET
    owt_n_windows = len(owt_token_buffer) // MAX_CONTEXT_TOKENS
    owt_windows_t = torch.from_numpy(
        owt_token_buffer[: owt_n_windows * MAX_CONTEXT_TOKENS]
        .reshape(owt_n_windows, MAX_CONTEXT_TOKENS).astype(np.int64))
    owt_total_scored_tokens = owt_n_windows * (MAX_CONTEXT_TOKENS - 1)
    print(f'OWT: n_windows={owt_n_windows}, scored_tokens={owt_total_scored_tokens:,}')

if EVAL_MATH:
    if MATH_TOKEN_CACHE_FILE.exists():
        math_windows = np.load(MATH_TOKEN_CACHE_FILE)
    else:
        math_windows = build_pbin_windows(
            MATH_PBIN_PATH, N_TOKENS_BUDGET, STREAM_SEED, MAX_CONTEXT_TOKENS)
        np.save(MATH_TOKEN_CACHE_FILE, math_windows)
    math_n_windows = math_windows.shape[0]
    math_windows_t = torch.from_numpy(math_windows.astype(np.int64))
    math_total_scored_tokens = math_n_windows * (MAX_CONTEXT_TOKENS - 1)
    print(f'Math: n_windows={math_n_windows}, scored_tokens={math_total_scored_tokens:,}')

print('All dataset caches ready.')


# ----- Evaluate -----
DATASET_SPECS = [
    ('fineweb-edu', 'fineweb_edu', f'{DATASET_NAME}/{DATASET_CONFIG}'),
    ('owt', 'openwebtext', OWT_DATASET_NAME),
    ('math', 'nemotron_math', 'Nemotron-CC-Math (part1.pbin)'),
]

for i, (task, entry) in enumerate(WORK):
    results_dir = RESULTS_ROOT / task
    results_dir.mkdir(parents=True, exist_ok=True)
    slug = entry['slug']
    log, _log_fh = _setup_log(results_dir / f'{slug}.log')

    log(f"=== Task: {task} | Run: {slug} ===")
    log(f"config:     {entry['config']}")
    log(f"experiment: {entry['experiment_id']}")
    log(f"checkpoint: {entry['checkpoint']}")
    log(f"steps:      {entry['seen_steps']}/{entry['target_steps']}")
    log(f'python executable: {sys.executable}')
    log(f'DEVICE = {DEVICE}')

    if i == 0:
        model = _init_model
        del _init_model
    else:
        _tmp = tempfile.mkdtemp(prefix='modalities_converted_')
        model, _, _ = load_modalities_model(
            checkpoint_path=entry['checkpoint'], config_path=CONFIG_PATH,
            model_key=MODEL_KEY, converted_output_dir=_tmp)

    model = model.to(DEVICE)
    model.eval()
    model.need_mtp_logits = True
    log('Model loaded on GPU.')

    def forward_outputs(input_ids: torch.Tensor):
        with torch.no_grad():
            out = model({'input_ids': input_ids})
        return out["logits"]

    want = datasets_for(entry)

    # Detect whether per-recurrence logits are available & meaningful for this checkpoint.
    if 'fineweb-edu' in want:
        _probe = windows_t
    elif 'owt' in want:
        _probe = owt_windows_t
    else:
        _probe = math_windows_t
    with torch.no_grad():
        probe = forward_outputs(_probe[:1].to(DEVICE))
    has_per_recurrence = (
        REPORT_PER_RECURRENCE
        and isinstance(probe, dict)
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

    record = {
        'task': task, 'slug': slug, 'config': entry['config'],
        'experiment_id': entry['experiment_id'], 'checkpoint': entry['checkpoint'],
        'seen_steps': entry['seen_steps'], 'target_steps': entry['target_steps'],
        'math_only_training_mix': entry['math_only'],
        'n_recurrences': n_recurrences,
    }

    for key, record_key, pretty in DATASET_SPECS:
        if key not in want:
            continue
        if key == 'fineweb-edu':
            wt, nw, scored = windows_t, n_windows, total_scored_tokens
        elif key == 'owt':
            wt, nw, scored = owt_windows_t, owt_n_windows, owt_total_scored_tokens
        else:
            wt, nw, scored = math_windows_t, math_n_windows, math_total_scored_tokens

        nll_main_sum = 0.0
        nll_rec_sum = [0.0] * n_recurrences if has_per_recurrence else []

        for start in tqdm(range(0, nw, BATCH_SIZE), desc=f'ppl[{key}] {slug}'):
            batch = wt[start:start + BATCH_SIZE].to(DEVICE, non_blocking=True)
            out = forward_outputs(batch)
            main_logits = out['logits'] if isinstance(out, dict) else out
            nll_main_sum += _ce_sum(main_logits, batch)
            if has_per_recurrence:
                rec_logits = out['each_recurrence_logits']  # (K, B, T, V)
                for r in range(n_recurrences):
                    nll_rec_sum[r] += _ce_sum(rec_logits[r], batch)
            del out

        nll_main = nll_main_sum / scored
        log(f'\n=== Perplexity on {pretty}, {scored:,} tokens ===')
        log(f'main:        NLL/tok = {nll_main:.4f}   PPL = {math.exp(nll_main):.3f}')
        block = {'nll_per_token': nll_main, 'ppl': math.exp(nll_main),
                 'scored_tokens': int(scored)}
        if has_per_recurrence:
            per_rec = []
            for r in range(n_recurrences):
                nll_tok = nll_rec_sum[r] / scored
                name = 'combined[0]' if r == 0 else f'recurrence[{r}]'
                log(f'{name:>14s}: NLL/tok = {nll_tok:.4f}   PPL = {math.exp(nll_tok):.3f}')
                per_rec.append({'name': name, 'nll_per_token': nll_tok,
                                'ppl': math.exp(nll_tok)})
            block['per_recurrence'] = per_rec
        record[record_key] = block

    # One file per checkpoint: no cross-process races when sharded over GPUs.
    (results_dir / f'{slug}.json').write_text(json.dumps(record, indent=2) + '\n')
    # Release the claim now that the result is on disk, so only in-flight work
    # (or a hard-killed job) ever leaves a .claim behind.
    (results_dir / f'{slug}.claim').unlink(missing_ok=True)
    log(f"wrote {results_dir / (slug + '.json')}")

    del model
    torch.cuda.empty_cache()
    _log_fh.close()

print('All checkpoints evaluated.')
