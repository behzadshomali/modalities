"""Regression tests for the batched sampler in the OLMES evaluation wrapper.

The pass@k runs expand each prompt into 16 sampled generations, which is only
tractable if `generate_until_verbose` decodes a batch at a time. The model
exposes no attention mask -- attention is hard-wired to `is_causal=True` -- so
sequences cannot be left-padded. Rows are instead right-packed: each row's
content starts at position 0 and stays contiguous, and each row writes its next
token at its own length. Under causal attention a position only attends to
positions <= itself, so filler beyond a shorter row's end is invisible to that
row's real tokens and per-row RoPE positions match the unbatched case.

These tests pin that batching is exact rather than approximate, because a
position-indexing bug there would not crash -- it would quietly degrade every
reported pass@k number.
"""

import sys
import types

import pytest
import torch

VOCAB = 128


def _import_wrapper():
    """Import the evaluator with oe_eval stubbed out.

    olmes_evaluator imports OLMES at module scope, but none of it is reachable
    from the generation code under test, and OLMES lives in a separate in-tree
    clone that is not on the default path.
    """
    stubs = {
        "oe_eval": [],
        "oe_eval.run_eval": ["load_task", "compute_save_metrics", "evaluate"],
        "oe_eval.utilities": [],
        "oe_eval.utilities.model_utils": ["load_model"],
        "oe_eval.default_configs": ["MODEL_DEFAULTS"],
        "oe_eval.utils": ["hash_dict"],
        "oe_eval.configs": [],
        "oe_eval.configs.tasks": ["TASK_CONFIGS"],
        "oe_eval.configs.task_suites": ["TASK_SUITE_CONFIGS"],
        "oe_eval.launch": ["resolve_task_suite"],
        "oe_eval.tasks": [],
        "oe_eval.tasks.aggregate_tasks": ["add_aggregate_tasks"],
    }
    for name, attrs in stubs.items():
        if name in sys.modules:
            continue
        mod = types.ModuleType(name)
        for attr in attrs:
            setattr(mod, attr, {} if attr.isupper() else (lambda *a, **k: None))
        sys.modules[name] = mod

    from modalities.evaluation.olmes_evaluator import ModalitiesOLMESWrapper

    return ModalitiesOLMESWrapper


class _TinyCausalLM(torch.nn.Module):
    """Minimal causal LM with the modalities dict-in / dict-out interface."""

    def __init__(self, d=32, n_layer=2, n_head=4):
        super().__init__()
        self.wte = torch.nn.Embedding(VOCAB, d)
        self.wpe = torch.nn.Embedding(512, d)
        layer = torch.nn.TransformerEncoderLayer(
            d_model=d, nhead=n_head, dim_feedforward=64, batch_first=True, dropout=0.0
        )
        self.enc = torch.nn.TransformerEncoder(layer, num_layers=n_layer)
        self.head = torch.nn.Linear(d, VOCAB)

    def forward(self, inputs):
        ids = inputs["input_ids"]
        seq_len = ids.size(1)
        h = self.wte(ids) + self.wpe(torch.arange(seq_len, device=ids.device))
        mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=ids.device), diagonal=1
        )
        return {"logits": self.head(self.enc(h, mask=mask, is_causal=True))}


class _TinyTokenizer:
    """Token ids map to fixed strings; decode is concatenation, as for byte-level BPE."""

    def __init__(self):
        self.vocab = ["<eod>", "\n", "\n\n", "Question:", " "] + [
            chr(ord("a") + i) for i in range(26)
        ]
        while len(self.vocab) < VOCAB:
            self.vocab.append(f"t{len(self.vocab)}")

    def tokenize(self, text):
        import random

        random.seed(hash(text) % (2**31))
        return [random.randrange(5, VOCAB) for _ in range(len(text) % 17 + 3)]

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)


class _Req:
    def __init__(self, context, stop_sequences, generation_kwargs):
        self.context = context
        self.stop_sequences = stop_sequences
        self.generation_kwargs = generation_kwargs


def _build(batch_size):
    wrapper_cls = _import_wrapper()
    torch.manual_seed(0)
    model = _TinyCausalLM()
    torch.manual_seed(0)
    for param in model.parameters():
        torch.nn.init.normal_(param, std=0.05)
    model.eval()
    return wrapper_cls(
        model=model,
        tokenizer=_TinyTokenizer(),
        max_length=256,
        batch_size=batch_size,
        device=torch.device("cpu"),
    )


GREEDY = {"max_gen_toks": 20, "do_sample": False, "temperature": 0.0}
STOPS = ["\n\n"]


def _varied_length_requests(n=11, gen_kwargs=None):
    # Varied context lengths are the point: with equal lengths, right-packing
    # would never be exercised.
    return [
        _Req(f"context number {i} " + "x" * (i * 3), STOPS, gen_kwargs or GREEDY)
        for i in range(n)
    ]


@pytest.mark.parametrize("batch_size", [2, 4, 8, 16])
def test_batched_generation_matches_unbatched(batch_size):
    reqs = _varied_length_requests()
    reference = _build(1).generate_until_verbose(reqs, disable_tqdm=True)
    batched = _build(batch_size).generate_until_verbose(reqs, disable_tqdm=True)

    for i, (want, got) in enumerate(zip(reference, batched)):
        assert want["continuation"] == got["continuation"], f"request {i}"
        assert want["num_tokens"] == got["num_tokens"], f"request {i}"
        assert want["sum_logits"] == pytest.approx(got["sum_logits"], abs=2e-3), f"request {i}"


def test_top_k_restricts_support():
    wrapper_cls = _import_wrapper()
    logits = torch.tensor([[5.0, 4.0, 1.0, 0.0, -3.0]])
    filtered = wrapper_cls._filter_top_k_top_p(logits, top_k=2, top_p=None)
    assert torch.isinf(filtered[0, 2:]).all()
    assert not torch.isinf(filtered[0, :2]).any()


def test_top_p_restricts_support():
    wrapper_cls = _import_wrapper()
    logits = torch.tensor([[5.0, 4.0, 1.0, 0.0, -3.0]])
    filtered = wrapper_cls._filter_top_k_top_p(logits, top_k=None, top_p=0.5)
    # The highest-probability token always survives, and the tail is cut.
    assert not torch.isinf(filtered[0, 0])
    assert torch.isinf(filtered[0, 3:]).all()


def test_sampling_collapses_to_greedy_at_near_zero_temperature():
    """The temperature must be small relative to the model's top-2 logit gap.

    This randomly initialised model has gaps of ~1.2e-3, so at T=1e-3 the
    runner-up legitimately carries up to 23% of the probability mass and flips
    are expected arithmetic, not a defect. T=1e-5 puts it at exp(-120).
    """
    reqs = _varied_length_requests(6)
    greedy = _build(4).generate_until_verbose(reqs, disable_tqdm=True)

    torch.manual_seed(1234)
    sampled = _build(4).generate_until_verbose(
        _varied_length_requests(
            6, {"max_gen_toks": 20, "do_sample": True, "temperature": 1e-5, "top_p": 1.0}
        ),
        disable_tqdm=True,
    )
    for i, (want, got) in enumerate(zip(greedy, sampled)):
        assert want["continuation"] == got["continuation"], f"request {i}"


def test_top_k_one_is_greedy_regardless_of_temperature():
    """top_k=1 collapses the support to the argmax, so temperature cannot matter.

    This is the check that would catch a per-row position-indexing bug: it holds
    only if the sampler reads logits at each row's own last token.
    """
    reqs = _varied_length_requests(6)
    greedy = _build(4).generate_until_verbose(reqs, disable_tqdm=True)

    torch.manual_seed(7)
    top_k_one = _build(4).generate_until_verbose(
        _varied_length_requests(
            6, {"max_gen_toks": 20, "do_sample": True, "temperature": 5.0, "top_k": 1}
        ),
        disable_tqdm=True,
    )
    for i, (want, got) in enumerate(zip(greedy, top_k_one)):
        assert want["continuation"] == got["continuation"], f"request {i}"


def test_stop_sequence_is_excluded_from_continuation():
    wrapper = _build(4)
    stop_text = wrapper.tok_decode([7])
    reqs = [_Req(f"stop ctx {i}", [stop_text], {**GREEDY, "max_gen_toks": 30}) for i in range(4)]

    for i, result in enumerate(wrapper.generate_until_verbose(reqs, disable_tqdm=True)):
        assert stop_text not in result["continuation"], f"request {i}"
        assert result["num_tokens"] <= 30, f"request {i}"
        if "continuation_raw" in result:
            assert result["continuation_raw"].startswith(result["continuation"]), f"request {i}"
