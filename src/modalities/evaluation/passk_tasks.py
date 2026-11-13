"""pass@k / exact-match task registrations for the LoopMTP rebuttal.

Question being answered: BPB is an indirect proxy for reasoning, so report
direct task metrics too (exact-match accuracy for math, pass@1 for code).

The paper reports BPB-only for two of its suites -- `modalities:base_easy:code_bpb`
(humaneval, mbpp) and `modalities:base_easy:math_bpb` (the seven minerva_math
subjects). `modalities::math_ac` (gsm8k) and `modalities:base_easy:qa_rc` already
carry direct accuracy, so only code and minerva_math need new runs.

Two variants are registered per task:

* `::modalities:greedy` -- temperature 0, one sample. This is the pass@1 /
  exact-match number the reviewer literally asked for, at 1/PASSK_REPEATS of the
  cost of the sampled run.
* `::modalities:passk` -- PASSK_REPEATS samples, pass@k over PASS_AT_KS. The name
  deliberately does not encode the sample count: n is a tunable, and a task
  labelled with a stale n is worse than one carrying no number at all. Sampling at
  a fixed temperature makes pass@1 pessimistic relative to greedy, which is why
  the greedy variant is reported alongside rather than derived from these samples.

The in-tree `olmes/` clone is gitignored, so these registrations deliberately live
in the modalities repo and mutate OLMES's config dicts at import time. Importing
this module is what makes the task names resolvable.
"""

import copy
from typing import Optional

from oe_eval.configs.task_suites import TASK_SUITE_CONFIGS
from oe_eval.configs.tasks import TASK_CONFIGS

# Sampling temperature for the pass@k runs. Chen et al. 2021 (the Codex paper
# that introduced pass@k) pair top_p=0.95 with a temperature that rises with k:
# ~0.2 is optimal for pass@1, ~0.8 for pass@100. The widely copied 0.8 -- used by
# OLMES's own `::starcoder_pass@10` and `::tulu` configs -- is therefore
# calibrated for a much larger k than ours. At our k the optimum sits nearer
# 0.6-0.7, and pass@1 is reported from the separate greedy run rather than from
# these samples, so the sampled run only has to serve k >= 2.
PASSK_TEMPERATURE = 0.7
PASSK_TOP_P = 0.95
# n, not k, is what costs: the bill is docs * PASSK_REPEATS generations, and k
# only selects which aggregations are read off samples that already exist.
#
# 16 samples. The binding constraint was never n -- GSM8K measures 1.58
# s/generation, so n=16 is ~9h on the baseline -- but the recurrence depth
# multiplier (all 12 layers repeat T times; measured 8.7x on T=9). That is
# handled by sharding documents across jobs, which leaves n free to be chosen on
# statistical grounds. At n=16 the largest k reported (8) sits at n/2, where the
# unbiased estimator averages over many subsets; at n=8 it would sit at k=n and
# collapse to "did any sample pass", a single Bernoulli draw per document.
PASSK_REPEATS = 16

# k stops at 8 = n/2, which is where the unbiased estimator still has real
# variance reduction. Reporting k = n would be the degenerate case: it reduces to
# "did any sample pass", one Bernoulli draw per document.
PASS_AT_KS = [1, 2, 4, 8]
MAJ_AT_KS = [1, 2, 4, 8]

# Top-up to n=128 for pass@16/32/64 (k <= n/2 again). The `::modalities:passk_ext112`
# tasks draw 112 more samples per document with otherwise identical generation
# settings; merge_passk_samples.py pools them with the 16 above. These runs MUST
# be launched with --seed (see _chunk_seed in olmes_evaluator.py): unseeded, they
# could regenerate the original 16 samples instead of new ones.
PASSK_EXT_REPEATS = 112
PASS_AT_KS_EXT = [1, 2, 4, 8, 16, 32, 64]

# Generation length cap for the math tasks. Upstream uses 1024, but with no KV
# cache the cost of a generation is G*P + G^2/2 token-forwards, so halving G cuts
# the quadratic term fourfold -- 7x less compute across the minerva suite. These
# models do not emit 1024-token solutions, so the cap is not binding on quality,
# and at max_length=2048 a 1024-token cap would truncate the 4-shot prompt.
MATH_MAX_GEN_TOKS = 512

# The seven subjects making up `modalities:base_easy:math_bpb`.
MINERVA_SUBJECTS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]


def _drop_gold_bpb(cfg: dict) -> None:
    """Remove `compute_gold_bpb` so derived tasks emit plain generate_until requests.

    mbpp:3shot::olmo3:n32 sets "compute_gold_bpb": true (codex_humaneval does
    not), which routes every request to `generate_until_and_loglikelihood`.
    olmes_evaluator.py implements that request type as a stub that scores gold
    continuations and never generates, so the result rows carry no
    "model_resps" and the code metric raises KeyError: 'model_resps' -- all 10
    mbpp array tasks of job 57979066 died this way, 4.5 minutes in, having run
    only a loglikelihood pass. The pass@k run has no use for gold BPB anyway
    (code BPB is already reported from modalities:base_easy:code_bpb), so the
    flag is dropped rather than the stub implemented. No other base task sets
    the flag, so popping it is a no-op for gsm8k, minerva_math and humaneval.
    """
    cfg.pop("compute_gold_bpb", None)


def _register_sampled(
    new_name: str,
    base_name: str,
    use_maj: bool,
    repeats: int = PASSK_REPEATS,
    pass_at_ks: list = PASS_AT_KS,
) -> None:
    """Register `new_name` as a `repeats`-sample pass@k variant of `base_name`."""
    if base_name not in TASK_CONFIGS:
        raise KeyError(f"cannot derive {new_name!r}: base task {base_name!r} not in TASK_CONFIGS")
    cfg = copy.deepcopy(TASK_CONFIGS[base_name])
    _drop_gold_bpb(cfg)

    gen = cfg.setdefault("generation_kwargs", {})
    if base_name.startswith("minerva_math") and gen.get("max_gen_toks", 0) > MATH_MAX_GEN_TOKS:
        gen["max_gen_toks"] = MATH_MAX_GEN_TOKS
    gen["do_sample"] = True
    gen["temperature"] = PASSK_TEMPERATURE
    gen["top_p"] = PASSK_TOP_P
    gen["repeats"] = repeats

    metric = cfg.setdefault("metric_kwargs", {})
    metric["pass_at_ks"] = list(pass_at_ks)
    if repeats > 100:
        # oe_eval's Metric writes at most 100 samples per document to
        # predictions.jsonl (metric.py, max_num_model_output) although every
        # metric is computed over all of them. Store them all: pooling with
        # another run and any later re-analysis need the full sample set.
        metric["max_num_model_output"] = repeats
    if use_maj:
        metric["maj_at_ks"] = list(MAJ_AT_KS)
    else:
        # maj@k is only defined where answers are comparable strings; for code
        # the upstream configs do not set it and neither do we.
        metric.pop("maj_at_ks", None)

    cfg["primary_metric"] = "pass_at_1"
    TASK_CONFIGS[new_name] = cfg


def _register_greedy(new_name: str, base_name: str) -> None:
    """Register `new_name` as a single-sample, temperature-0 variant of `base_name`."""
    if base_name not in TASK_CONFIGS:
        raise KeyError(f"cannot derive {new_name!r}: base task {base_name!r} not in TASK_CONFIGS")
    cfg = copy.deepcopy(TASK_CONFIGS[base_name])
    _drop_gold_bpb(cfg)

    gen = cfg.setdefault("generation_kwargs", {})
    if base_name.startswith("minerva_math") and gen.get("max_gen_toks", 0) > MATH_MAX_GEN_TOKS:
        gen["max_gen_toks"] = MATH_MAX_GEN_TOKS
    # base_task.py raises if do_sample is False while temperature is truthy, so
    # both have to be cleared together.
    gen["do_sample"] = False
    gen["temperature"] = 0.0
    gen.pop("top_p", None)
    gen.pop("top_k", None)
    gen.pop("repeats", None)
    gen.pop("generation_seeds", None)

    metric = cfg.setdefault("metric_kwargs", {})
    if "pass_at_ks" in metric:
        metric["pass_at_ks"] = [1]
    metric.pop("maj_at_ks", None)

    if cfg.get("primary_metric", "").startswith("pass_at"):
        cfg["primary_metric"] = "pass_at_1"
    TASK_CONFIGS[new_name] = cfg


def register() -> None:
    """Register every rebuttal task and suite. Idempotent."""
    # --- code: the `code_bpb` suite's direct-metric counterpart ---
    code_bases = {
        "codex_humaneval": "codex_humaneval:3shot::olmo3:n32",
        "mbpp": "mbpp:3shot::olmo3:n32",
    }
    for short, base in code_bases.items():
        _register_sampled(f"{short}:3shot::modalities:passk", base, use_maj=False)
        _register_greedy(f"{short}:3shot::modalities:greedy", base)

    # --- math: gsm8k (already in the paper as math_ac) plus the minerva subjects
    #     that the paper reports only as BPB ---
    _register_sampled("gsm8k::modalities:passk", "gsm8k::olmo3:n32", use_maj=True)
    _register_greedy("gsm8k::modalities:greedy", "gsm8k::olmo3:n32")

    for subject in MINERVA_SUBJECTS:
        base = f"minerva_math_{subject}::olmes:n32"
        _register_sampled(f"minerva_math_{subject}::modalities:passk", base, use_maj=True)
        _register_greedy(f"minerva_math_{subject}::modalities:greedy", base)

    # MATH-500 is the standard 500-problem subset. The full seven-subject suite is
    # 5000 problems, i.e. 10x the generations for the same claim -- affordable only
    # on MATH-500 once the recurrence multiplier is taken into account.
    _register_sampled("minerva_math_500::modalities:passk", "minerva_math_500::olmo3:n32", use_maj=True)
    _register_greedy("minerva_math_500::modalities:greedy", "minerva_math_500::olmo3:n32")

    # --- n=128 top-up for the four benchmarks above (see PASSK_EXT_REPEATS) ---
    for name, base, use_maj in [
        ("codex_humaneval:3shot", "codex_humaneval:3shot::olmo3:n32", False),
        ("mbpp:3shot", "mbpp:3shot::olmo3:n32", False),
        ("gsm8k", "gsm8k::olmo3:n32", True),
        ("minerva_math_500", "minerva_math_500::olmo3:n32", True),
    ]:
        _register_sampled(
            f"{name}::modalities:passk_ext112", base, use_maj=use_maj,
            repeats=PASSK_EXT_REPEATS, pass_at_ks=PASS_AT_KS_EXT,
        )

    # --- suites ---
    TASK_SUITE_CONFIGS["modalities::passk_code"] = {
        "tasks": [
            "codex_humaneval:3shot::modalities:passk",
            "mbpp:3shot::modalities:passk",
        ],
        "primary_metric": "macro",
    }
    TASK_SUITE_CONFIGS["modalities::passk_math"] = {
        "tasks": ["gsm8k::modalities:passk"]
        + [f"minerva_math_{s}::modalities:passk" for s in MINERVA_SUBJECTS],
        "primary_metric": "macro",
    }
    # Affordable default: GSM8K plus MATH-500 rather than all seven subjects.
    TASK_SUITE_CONFIGS["modalities::passk_math500"] = {
        "tasks": ["gsm8k::modalities:passk", "minerva_math_500::modalities:passk"],
        "primary_metric": "macro",
    }
    TASK_SUITE_CONFIGS["modalities::greedy_math500"] = {
        "tasks": ["gsm8k::modalities:greedy", "minerva_math_500::modalities:greedy"],
        "primary_metric": "macro",
    }

    TASK_SUITE_CONFIGS["modalities::greedy_code"] = {
        "tasks": [
            "codex_humaneval:3shot::modalities:greedy",
            "mbpp:3shot::modalities:greedy",
        ],
        "primary_metric": "macro",
    }
    TASK_SUITE_CONFIGS["modalities::greedy_math"] = {
        "tasks": ["gsm8k::modalities:greedy"]
        + [f"minerva_math_{s}::modalities:greedy" for s in MINERVA_SUBJECTS],
        "primary_metric": "macro",
    }


register()
