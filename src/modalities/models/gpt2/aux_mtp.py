"""Published multi-token-prediction baselines attached to the final representation.

These are the comparison methods for the LoopMTP resubmission. Both attach to ``h_final``, the
representation that is fed to the LM head:

- dense model: output of the last transformer block
- looped model, ``ws_gate_ablation_mode: last_only``: the last iteration's state x^(T)
- looped model, learned gate: the gated aggregation z

``aux_mtp_type`` on :class:`GPT2LLM` selects the method:

``"deepseek"``
    DeepSeek-V3 sequential MTP with depth D=1 (Liu et al., 2024, Sec. 2.2). For position i:

        h'_i  = M [ RMSNorm(h_final_i) ; RMSNorm(Emb(x_{i+1})) ]      M in R^{d x 2d}
        h1_i  = TRM(h'_{1:S-1})                                        one extra causal block
        p_i   = OutHead(RMSNorm(h1_i))   -> CE against x_{i+2}

    The embedding and the output projection (``lm_head``) are shared with the main model. The
    module has its own norms, projection and transformer block.

``"top"``
    Token Order Prediction (Zuhri et al., 2025, arXiv:2508.19228): one extra unembedding head
    ``u_TOP`` that reads the same normalized hidden state as the NTP head. It is trained with a
    ListNet ranking loss over the proximity of upcoming tokens; see
    :func:`modalities.loss_functions.top_listnet_loss`.

Both modules feed only the auxiliary loss term (``aux_mtp_weight`` in the loss config). The
main ``logits`` output is unchanged, so downstream evaluation is unaffected. At inference the
extra modules are dead weight, and conversion/eval code should drop the ``aux_mtp.*`` and
``aux_top.*`` parameters.
"""

from typing import Callable

import torch
from torch import nn

AUX_MTP_TYPES = ("deepseek", "top")


class DeepSeekMTPModule(nn.Module):
    """DeepSeek-V3 MTP module with depth 1.

    The output head is not owned here; the caller applies the shared ``lm_head``.
    """

    def __init__(
        self,
        n_embd: int,
        block: nn.Module,
        norm_factory: Callable[[], nn.Module],
    ):
        super().__init__()
        # Names contain ".aux_norm_" so GPT2LLM.weight_decay_groups puts them in the layernorm group.
        self.aux_norm_h = norm_factory()
        self.aux_norm_e = norm_factory()
        self.proj = nn.Linear(2 * n_embd, n_embd, bias=False)
        self.block = block
        self.aux_norm_out = norm_factory()

    def forward(self, h_final: torch.Tensor, token_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h_final: [B, S, D], the representation that feeds the main LM head (before its norm).
            token_embeddings: [B, S, D], the input token embeddings Emb(x_0..x_{S-1}).

        Returns:
            [B, S-1, D] normalized hidden states. Position i is used to predict x_{i+2}.
        """
        h = self.aux_norm_h(h_final[:, :-1])
        e = self.aux_norm_e(token_embeddings[:, 1:])
        x = self.proj(torch.cat([h, e], dim=-1))
        x = self.block(x)
        return self.aux_norm_out(x)
