"""Tests for the published-MTP baselines (DeepSeek-V3 MTP, Token Order Prediction).

See src/modalities/models/gpt2/aux_mtp.py.
"""

import pytest
import torch
import torch.nn.functional as F

from modalities.batch import InferenceResultBatch
from modalities.loss_functions import (
    CLMRecurrenceCosineSimPenaltyLoss,
    MTPCrossEntropyLossIterHiddenStateAligned,
    top_listnet_loss,
    top_listnet_per_position,
)
from modalities.models.gpt2.gpt2_model import (
    GPT2LLM,
    ActivationType,
    AttentionConfig,
    AttentionImplementation,
    LayerNorms,
    LayerNormWrapperConfig,
    PositionTypes,
    QueryKeyValueTransformType,
)

N_EMBD, N_HEAD, VOCAB, SEQ = 128, 4, 256, 32


# ---------------------------------------------------------------- reference TOP (verbatim logic)
def _reference_seq_to_top(seq, vocab_size, window_size):
    """seq_to_top_naive.py from github.com/zaydzuhri/token-order-prediction (fp32 instead of fp16)."""
    B, T_total = seq.shape
    T = T_total - window_size
    y = torch.zeros((B, T, vocab_size), dtype=torch.float32)
    next_occurrence = torch.full((B, vocab_size), T_total, dtype=torch.long)
    one_hot = F.one_hot(seq, vocab_size).bool()
    for t in reversed(range(T_total)):
        next_occurrence = torch.where(one_hot[:, t], t, next_occurrence)
        if t < T:
            distances = next_occurrence - t
            y[:, t, :] = torch.where(distances <= window_size, (window_size - distances).float(), float("-inf"))
    return y


def _reference_listnet(y_pred, y_true):
    """listnet_loss.py from the same repository, per position."""
    return -torch.sum(F.softmax(y_true, dim=-1).nan_to_num(nan=0) * F.log_softmax(y_pred, dim=-1), dim=-1)


def test_top_loss_matches_reference_implementation():
    torch.manual_seed(0)
    B, S, V, W = 2, 200, 40, 64  # small V forces many repeated tokens, which exercises first-occurrence
    labels = torch.randint(0, V, (B, S))
    logits = torch.randn(B, S, V)
    ours, has_target = top_listnet_per_position(logits, labels, window_size=W)
    assert has_target.all()
    T = S - W  # the reference only produces positions whose full window lies inside the sequence
    ref = _reference_listnet(logits[:, :T], _reference_seq_to_top(labels, V, W))
    torch.testing.assert_close(ours[:, :T], ref, rtol=1e-5, atol=1e-5)


def test_top_window_truncation_is_exact_for_large_windows():
    torch.manual_seed(1)
    labels = torch.randint(0, 30, (1, 300))
    logits = torch.randn(1, 300, 30)
    T = 300 - 200
    ref = _reference_listnet(logits[:, :T], _reference_seq_to_top(labels, 30, 200))
    ours, _ = top_listnet_per_position(logits, labels, window_size=4096)
    torch.testing.assert_close(ours[:, :T], ref, rtol=1e-5, atol=1e-5)


def test_top_loss_is_minimized_by_target_distribution():
    """ListNet is a cross-entropy against softmax(target scores), so logits equal to the scores
    (-j at the first occurrence of labels[t+j], -inf elsewhere) are optimal: loss = target entropy.
    A one-hot on the next token is *not* optimal, because the target spreads mass over later tokens."""
    labels = torch.tensor([[1, 2, 3, 1, 4, 5, 6, 7]])
    V = 10
    optimal = torch.full((1, 8, V), -1e4)
    for t in range(8):
        for j, tok in enumerate(labels[0, t:].tolist()):
            if optimal[0, t, tok] == -1e4:  # first occurrence only
                optimal[0, t, tok] = -float(j)
    loss_opt = top_listnet_loss(optimal, labels)
    p = torch.softmax(optimal, dim=-1)
    entropy = -(p * torch.log(p.clamp_min(1e-30))).sum(-1).mean()
    torch.testing.assert_close(loss_opt, entropy, rtol=1e-4, atol=1e-4)
    for other in (torch.zeros(1, 8, V), optimal + 0.5 * torch.randn(1, 8, V)):
        assert loss_opt < top_listnet_loss(other, labels)


# ---------------------------------------------------------------- tiny models
def _build_model(looped: bool, aux_mtp_type, ws_gate_ablation_mode=None, T=3) -> GPT2LLM:
    attention_config = AttentionConfig(
        qkv_transforms=[
            AttentionConfig.QueryKeyValueTransformConfig(
                type_hint=QueryKeyValueTransformType.RotaryTransform.name,
                config=AttentionConfig.QueryKeyValueTransformConfig.RotaryTransformConfig(
                    n_embd=N_EMBD, n_head=N_HEAD, seq_length_dim=-2, base_freq=10000
                ),
            )
        ]
    )
    norm = LayerNormWrapperConfig(norm_type=LayerNorms.pytorch_rms_norm, config={"normalized_shape": N_EMBD})
    common = dict(
        sample_key="input_ids",
        prediction_key="logits",
        poe_type=PositionTypes.NOPE,
        sequence_length=SEQ,
        vocab_size=VOCAB,
        n_layer=2,
        n_head_q=N_HEAD,
        n_head_kv=N_HEAD,
        n_embd=N_EMBD,
        ffn_hidden=4 * N_EMBD,
        dropout=0.0,
        bias=False,
        activation_type=ActivationType.SWIGLU,
        attention_implementation=AttentionImplementation.MANUAL,
        attention_config=attention_config,
        attention_norm_config=norm,
        ffn_norm_config=norm,
        lm_head_norm_config=norm,
        use_weight_tying=False,
        use_LNS=True,
        seed=0,
        aux_mtp_type=aux_mtp_type,
    )
    if not looped:
        return GPT2LLM(recurrent_blocks_indices=[], recurrent_blocks_max_recurrences=0, **common)
    return GPT2LLM(
        recurrent_blocks_indices=[[-0, -1]],
        recurrent_blocks_max_recurrences=T,
        use_recurrence_embedding=True,
        return_each_recurrence_output=True,
        use_last_iteration_output_as_final=False,
        use_combined_representation=True,
        halt_threshold=0.5,
        aggregation_type="WS",
        gates_bias=[0.5] + [-3.0] * (T - 1),
        do_shifted_input=False,
        use_latent_autoregressive=True,
        use_per_iter_norms=True,
        use_loop_lns=True,
        use_shared_ws_gate=True,
        use_sigmoid_for_gating=False,
        use_scalar_gate_bias=True,
        need_mtp_logits=False,
        ws_gate_ablation_mode=ws_gate_ablation_mode,
        **common,
    )


BACKBONES = [
    pytest.param(dict(looped=False), id="dense"),
    pytest.param(dict(looped=True, ws_gate_ablation_mode="last_only"), id="loop_last_only"),
    pytest.param(dict(looped=True, ws_gate_ablation_mode=None), id="loop_gate"),
]


@pytest.mark.parametrize("backbone", BACKBONES)
def test_no_aux_head_by_default(backbone):
    model = _build_model(aux_mtp_type=None, **backbone)
    out = model({"input_ids": torch.randint(0, VOCAB, (2, SEQ))})["logits"]
    assert "aux_mtp_logits" not in out and "aux_top_logits" not in out
    assert not any(n.startswith(("aux_mtp", "aux_top")) for n, _ in model.named_parameters())


@pytest.mark.parametrize("backbone", BACKBONES)
def test_aux_heads_do_not_change_main_logits(backbone):
    """Same seed: the trunk params are created first, so the main logits must be bit-identical."""
    x = torch.randint(0, VOCAB, (2, SEQ))
    base = _build_model(aux_mtp_type=None, **backbone).eval()
    for kind in ("deepseek", "top"):
        model = _build_model(aux_mtp_type=kind, **backbone).eval()
        missing = model.load_state_dict(base.state_dict(), strict=False)
        assert not missing.unexpected_keys
        assert all(k.startswith(("aux_mtp", "aux_top")) for k in missing.missing_keys)
        torch.testing.assert_close(model({"input_ids": x})["logits"]["logits"], base({"input_ids": x})["logits"]["logits"])


@pytest.mark.parametrize("backbone", BACKBONES)
def test_deepseek_shapes_and_causality(backbone):
    model = _build_model(aux_mtp_type="deepseek", **backbone).eval()
    x = torch.randint(0, VOCAB, (2, SEQ))
    aux = model({"input_ids": x})["logits"]["aux_mtp_logits"]
    assert aux.shape == (2, SEQ - 1, VOCAB)
    # aux position i sees h_final_{<=i} and Emb(x_{<=i+1}). Changing x_k must leave positions < k-1 unchanged.
    k = 20
    x2 = x.clone()
    x2[:, k] = (x2[:, k] + 1) % VOCAB
    aux2 = model({"input_ids": x2})["logits"]["aux_mtp_logits"]
    torch.testing.assert_close(aux[:, : k - 1], aux2[:, : k - 1])
    assert not torch.allclose(aux[:, k - 1], aux2[:, k - 1])


@pytest.mark.parametrize("backbone", BACKBONES)
@pytest.mark.parametrize("kind", ["deepseek", "top"])
def test_aux_loss_trains_head_and_trunk(backbone, kind):
    model = _build_model(aux_mtp_type=kind, **backbone).train()
    x = torch.randint(0, VOCAB, (2, SEQ + 1))
    inputs, targets = x[:, :-1], x[:, 1:]
    preds = model({"input_ids": inputs})
    batch = InferenceResultBatch(targets={"target_ids": targets}, predictions=preds)
    if backbone["looped"]:
        loss_fn = MTPCrossEntropyLossIterHiddenStateAligned(
            target_key="target_ids", prediction_key="logits", mtp_prediction_key="each_recurrence_logits",
            mtp_lambda=0, discount_factor=1, ponder_weight=0.05, align_first_head=False,
            hidden_state_alignment_weight=0, aux_mtp_weight=0.3,
        )
    else:
        loss_fn = CLMRecurrenceCosineSimPenaltyLoss(
            target_key="target_ids", prediction_key="logits", penalty_alpha=0, aux_mtp_weight=0.3
        )
    out = loss_fn(batch)
    total, main, aux = out[0], out[1], out[2]
    assert torch.isfinite(aux) and aux > 0
    # dense: penalty_alpha=0. looped: mtp_lambda=0, alignment weight 0, ponder weight 0.05 (out[3] = raw ponder).
    expected = main + 0.3 * aux + (0.05 * out[3] if backbone["looped"] else 0.0)
    torch.testing.assert_close(total, expected)
    total.backward()
    head = model.aux_mtp.proj.weight if kind == "deepseek" else model.aux_top["lm_head"].weight
    assert head.grad is not None and head.grad.abs().sum() > 0
    assert model.transformer.wte.weight.grad.abs().sum() > 0


def test_loss_rejects_inconsistent_config():
    x = torch.randint(0, VOCAB, (1, SEQ + 1))
    loss_fn = CLMRecurrenceCosineSimPenaltyLoss(target_key="t", prediction_key="logits", penalty_alpha=0, aux_mtp_weight=0.3)
    batch = InferenceResultBatch(targets={"t": x[:, 1:]}, predictions=_build_model(False, None)({"input_ids": x[:, :-1]}))
    with pytest.raises(ValueError, match="no aux-MTP outputs"):
        loss_fn(batch)
    loss_fn.aux_mtp_weight = 0.0
    batch = InferenceResultBatch(targets={"t": x[:, 1:]}, predictions=_build_model(False, "top")({"input_ids": x[:, :-1]}))
    with pytest.raises(ValueError, match="never be trained"):
        loss_fn(batch)


def test_deepseek_block_lns_follows_backbone():
    dense = _build_model(looped=False, aux_mtp_type="deepseek")
    dense.processed_layers_in_this_run = dense.n_layer  # state when the aux block runs
    assert dense.aux_mtp.block._lns_getter() == pytest.approx(1.0 / (dense.n_layer + 1))
    looped = _build_model(looped=True, aux_mtp_type="deepseek", ws_gate_ablation_mode="last_only", T=3)
    assert looped.aux_mtp.block._lns_getter() == pytest.approx(1.0 / 3)
