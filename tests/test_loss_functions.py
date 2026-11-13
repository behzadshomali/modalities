import pytest
import torch

import torch.nn.functional as F

from modalities.batch import InferenceResultBatch
from modalities.loss_functions import MTPCrossEntropyLossIterHiddenStateAligned, NCELoss, nce_loss


@pytest.fixture
def dummy_result_batch() -> InferenceResultBatch:
    predictions = {"embedding": torch.rand(1024, 512)}
    targets = {"target": torch.zeros(1024, 512)}
    batch_dim = 1024
    result_batch = InferenceResultBatch(targets, predictions, batch_dim)
    return result_batch


# calculating asymmetric NCELoss between a batch of embeddings and itself --> zero
@pytest.mark.parametrize("key", ["embedding"])
def test_asymm_NCELoss_is_zero(dummy_result_batch, key):
    loss_func = NCELoss(prediction_key1=key, prediction_key2=key)
    assert loss_func(dummy_result_batch) <= 10e-6


# calculating nce_loss for two randomly generated batch of embeddings (manually calculated)
@pytest.mark.parametrize(
    "embedding1,embedding2",
    [
        (
            torch.Tensor([[0.38, 0.18], [0.36, 0.66], [0.72, 0.09]]),
            torch.Tensor([[0.48, 0.01], [0.54, 0.28], [0.08, 0.34]]),
        )
    ],
)
def test_nce_loss_correctness(embedding1, embedding2):
    unidirectional_loss = nce_loss(embedding1, embedding2, device="cpu", is_asymmetric=True, temperature=1.0)
    bidirectional_loss = nce_loss(embedding1, embedding2, device="cpu", is_asymmetric=False, temperature=1.0)
    assert unidirectional_loss == pytest.approx(1.1300, 0.0001)
    assert bidirectional_loss == pytest.approx(2.2577, 0.0001)


# --- alignment_schedule on MTPCrossEntropyLossIterHiddenStateAligned ---------------
#
# The LoopMTP rebuttal controls hinge on which future token each recurrence iteration is
# pulled towards. "shifted" must stay bit-identical to the pre-existing behaviour, since
# every published run uses it.

K = 9  # recurrence iterations r1..r9
BEGIN_IDX = 1  # align_first_head=False -> r1 is the attention query and stays unsupervised


def _make_loss(schedule: str, seed: int = 42) -> MTPCrossEntropyLossIterHiddenStateAligned:
    return MTPCrossEntropyLossIterHiddenStateAligned(
        target_key="target",
        prediction_key="logits",
        mtp_prediction_key="each_recurrence_logits",
        mtp_lambda=0.0,
        discount_factor=1.0,
        align_first_head=False,
        alignment_type="cosine",
        hidden_state_alignment_weight=0.1,
        alignment_schedule=schedule,
        alignment_permutation_seed=seed,
    )


def _aligned_hidden_states(shifts, labels, weight, num_iterations=K, begin_idx=BEGIN_IDX):
    """Hidden states that exactly equal the embedding of the token at each given shift."""
    batch, seq = labels.shape
    dim = weight.size(1)
    states = [torch.zeros(batch, seq, dim) for _ in range(num_iterations)]
    for offset, shift in enumerate(shifts):
        targets = labels[:, shift:]
        hidden = torch.zeros(batch, seq, dim)
        hidden[:, : targets.size(1)] = torch.nn.functional.embedding(targets, weight)
        # tail positions have no target at this shift; fill so they do not dominate the mean
        hidden[:, targets.size(1) :] = torch.nn.functional.embedding(
            labels[:, : seq - targets.size(1)], weight
        )
        states[begin_idx + offset] = hidden
    return states


def test_shifted_schedule_is_the_identity_mapping():
    # regression guard: every published LoopMTP run depends on this exact mapping
    assert _make_loss("shifted")._resolve_alignment_shifts(K, BEGIN_IDX) == list(range(1, K))


def test_next_token_schedule_targets_t_plus_one_everywhere():
    assert _make_loss("next_token")._resolve_alignment_shifts(K, BEGIN_IDX) == [0] * (K - 1)


def test_permuted_schedule_preserves_the_horizon_multiset():
    loss = _make_loss("permuted")
    canonical = sorted(range(1, K))
    draws = [loss._resolve_alignment_shifts(K, BEGIN_IDX) for _ in range(200)]
    assert all(sorted(d) == canonical for d in draws)
    assert len({tuple(d) for d in draws}) > 50, "permutation must be redrawn on every call"


def test_permuted_schedule_is_identical_across_ranks():
    # each rank seeds its own generator; they must agree without a broadcast
    rank0, rank1 = _make_loss("permuted", seed=7), _make_loss("permuted", seed=7)
    for _ in range(50):
        assert rank0._resolve_alignment_shifts(K, BEGIN_IDX) == rank1._resolve_alignment_shifts(
            K, BEGIN_IDX
        )


@pytest.mark.parametrize(
    "schedule, shifts, other",
    [("shifted", list(range(1, K)), "next_token"), ("next_token", [0] * (K - 1), "shifted")],
)
def test_alignment_loss_vanishes_only_under_the_matching_schedule(schedule, shifts, other):
    torch.manual_seed(0)
    vocab, dim = 32, 8
    head = torch.nn.Linear(dim, vocab, bias=False)
    labels = torch.randint(0, vocab, (2, 16))
    states = _aligned_hidden_states(shifts, labels, head.weight.detach())

    matched = _make_loss(schedule)._compute_alignment_loss(states, labels, head)
    mismatched = _make_loss(other)._compute_alignment_loss(states, labels, head)
    assert matched.item() < 1e-5
    assert mismatched.item() > 0.1


def test_first_iteration_is_never_supervised_when_align_first_head_is_false():
    torch.manual_seed(0)
    vocab, dim = 32, 8
    head = torch.nn.Linear(dim, vocab, bias=False)
    labels = torch.randint(0, vocab, (2, 16))
    states = _aligned_hidden_states(list(range(1, K)), labels, head.weight.detach())
    states[0] = torch.randn(2, 16, dim) * 100  # r1 is the attention query, not a prediction
    assert _make_loss("shifted")._compute_alignment_loss(states, labels, head).item() < 1e-5


def test_unknown_alignment_schedule_is_rejected():
    with pytest.raises(ValueError, match="alignment_schedule"):
        _make_loss("nonsense")


# --- mtp_only_loss reporting ------------------------------------------------------
#
# mtp_only_loss is a logged diagnostic only (total_loss never uses it). Its divisor has to
# match whether the t+1 head was subtracted out, which depends on align_first_head: with
# False the t+1 head never enters the CE loop at all, so all `cnt` heads are MTP heads.

VOCAB = 16
EMBED = 8


def _mtp_batch(num_recurrences, labels, logits, hidden_dim=EMBED):
    """InferenceResultBatch shaped like GPT2LLM's output for the MTP losses."""
    batch, seq = labels.shape
    predictions = {
        "logits": {
            "each_recurrence_logits": logits,
            "each_recurrence_hidden_states": [
                torch.randn(batch, seq, hidden_dim) for _ in range(num_recurrences)
            ],
            "ponder_regularization_loss": torch.tensor(0.0),
            "gates_normalized": None,
            "lm_head_weight": torch.nn.Linear(hidden_dim, VOCAB, bias=False),
        }
    }
    return InferenceResultBatch({"target": labels}, predictions, batch)


def _expected_mtp_only_loss(num_recurrences, labels, logits, align_first_head):
    """Mean CE over the heads predicting strictly beyond t+1, computed independently."""
    begin = 1 if align_first_head else 2
    per_head = []
    for idx in range(begin, num_recurrences + 1):
        shift = idx - 1
        if shift == 0:
            continue  # the t+1 head is not a multi-token head
        per_head.append(
            F.cross_entropy(
                logits[idx][:, :-shift, :].reshape(-1, VOCAB),
                labels[:, shift:].reshape(-1),
            )
        )
    return torch.stack(per_head).mean()


@pytest.mark.parametrize("align_first_head", [False, True])
@pytest.mark.parametrize("num_recurrences", [3, 5, 7, 9])
def test_mtp_only_loss_is_the_mean_over_multi_token_heads(num_recurrences, align_first_head):
    torch.manual_seed(0)
    labels = torch.randint(0, VOCAB, (2, 24))
    # layout: [0] = combined output, [1..K] = r1..rK
    logits = [torch.randn(2, 24, VOCAB) for _ in range(num_recurrences + 1)]

    loss = MTPCrossEntropyLossIterHiddenStateAligned(
        target_key="target",
        prediction_key="logits",
        mtp_prediction_key="each_recurrence_logits",
        mtp_lambda=0.15,
        discount_factor=1.0,
        align_first_head=align_first_head,
        hidden_state_alignment_weight=0.0,
        ponder_weight=0.0,
    )
    _, _, mtp_only_loss, _, _ = loss(_mtp_batch(num_recurrences, labels, logits))
    expected = _expected_mtp_only_loss(num_recurrences, labels, logits, align_first_head)
    assert mtp_only_loss == pytest.approx(expected.item(), abs=1e-5)


def test_mtp_only_loss_is_finite_when_mtp_lambda_is_zero():
    # the old form divided by mtp_lambda, so every alignment-only run logged nan here
    torch.manual_seed(0)
    labels = torch.randint(0, VOCAB, (2, 24))
    logits = [torch.randn(2, 24, VOCAB) for _ in range(10)]
    loss = MTPCrossEntropyLossIterHiddenStateAligned(
        target_key="target",
        prediction_key="logits",
        mtp_prediction_key="each_recurrence_logits",
        mtp_lambda=0.0,
        discount_factor=1.0,
        align_first_head=False,
        hidden_state_alignment_weight=0.0,
        ponder_weight=0.0,
    )
    _, _, mtp_only_loss, _, _ = loss(_mtp_batch(9, labels, logits))
    assert torch.isfinite(torch.as_tensor(mtp_only_loss))
