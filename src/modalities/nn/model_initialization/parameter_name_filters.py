from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class WeightInitTypes(Enum):
    PLAIN = "plain"
    SCALED = "scaled"
    SCALED_EMBED = "scaled_embed"


class SupportWeightInitModels(Enum):
    GPT2 = "gpt2"
    # Control for the LoopMTP init confound: the "gpt2" regexes only reach transformer.h.<i>.attn/mlp,
    # so in looped models (transformer.h.0.gpt2_blocks.<j>...) only wte/wpe/lm_head get N(0, std) and
    # the trunk keeps PyTorch's default init. This profile does exactly that on any GPT2LLM, so a dense
    # model can be trained with the looped models' effective init.
    GPT2_TRUNK_DEFAULT_INIT = "gpt2_trunk_default_init"
    COCA = "coca"


class RegexFilter(BaseModel):
    weights: list[str]
    biases: Optional[list[str]] = Field(default_factory=list)


NAMED_PARAMETER_INIT_GROUPS = {
    SupportWeightInitModels.GPT2: {
        # as per https://arxiv.org/abs/2312.16903
        # plain: All linear and embedding layers and embedding layers
        #        are initialized by sampling from a normal distribution.
        #        NOTE: layer norms are ALWAYS initialized beforehand at instantiation time!
        WeightInitTypes.PLAIN: RegexFilter(
            weights=[
                # attention projection weights
                r"transformer\.h\.\d+\.attn\.(q_attn|k_attn|v_attn|c_proj)\.weight",
                # hidden feed forward in attention block
                r"transformer\.h\.\w+\.mlp\.(W|V|W_2)\.weight",  # SwiGLU
                r"transformer\.h\.\w+\.mlp\.(c_fc|c_proj)\.weight",  # gelu
                # embedding weights
                r"transformer\.wte\.weight",
                r"transformer\.wpe\.weight",
                # lm_head weights (although usually tied with transformer.wte.weight)
                r"transformer\.lm_head\.weight",
                # aux-MTP baselines (models/gpt2/aux_mtp.py): the DeepSeek MTP block is initialized
                # like a dense trunk block; the TOP head like lm_head
                r"aux_mtp\.block\.attn\.(q_attn|k_attn|v_attn|c_proj)\.weight",
                r"aux_mtp\.block\.mlp\.(W|V|W_2)\.weight",  # SwiGLU
                r"aux_mtp\.block\.mlp\.(c_fc|c_proj)\.weight",  # gelu
                r"aux_mtp\.proj\.weight",
                r"aux_top\.lm_head\.weight",
            ],
            biases=[
                # NOTE: some bias terms might not be present due to user configuration
                r"transformer\.h\.\d+\.attn\.(q_attn|k_attn|v_attn|c_proj)\.bias",
                r"transformer\.h\.\w+\.mlp\.(W|V|W_2)\.bias",  # SwiGLU
                r"transformer\.h\.\w+\.mlp\.(c_fc|c_proj)\.bias",  # gelu
                r"transformer\.lm_head\.bias",  # typically not present
            ],
        ),
        # scaled: In the attention block, we scale the final projection in the FFN (W_2)
        #         and the projection before the FFN (W_o), as defined in
        #         https://arxiv.org/abs/2312.16903
        WeightInitTypes.SCALED: RegexFilter(
            weights=[
                r"transformer\.h\.\d+\.attn\.c_proj\.weight",
                r"transformer\.h\.\w+\.mlp\.W_2.weight",  # SwiGLU
                r"transformer\.h\.\w+\.mlp\.c_proj\.weight",  # gelu
                r"aux_mtp\.block\.attn\.c_proj\.weight",
                r"aux_mtp\.block\.mlp\.W_2\.weight",  # SwiGLU
                r"aux_mtp\.block\.mlp\.c_proj\.weight",  # gelu
            ]
        ),
        WeightInitTypes.SCALED_EMBED: RegexFilter(
            weights=[
                # embedding weights
                r"transformer\.wte\.weight",
                r"transformer\.wpe\.weight",
                r"transformer\.lm_head\.weight",
                r"aux_top\.lm_head\.weight",
            ]
        ),
    },
    SupportWeightInitModels.GPT2_TRUNK_DEFAULT_INIT: {
        WeightInitTypes.PLAIN: RegexFilter(
            weights=[r"transformer\.wte\.weight", r"transformer\.wpe\.weight", r"transformer\.lm_head\.weight"],
            biases=[r"transformer\.lm_head\.bias"],
        ),
        WeightInitTypes.SCALED: RegexFilter(weights=[]),
        WeightInitTypes.SCALED_EMBED: RegexFilter(
            weights=[r"transformer\.wte\.weight", r"transformer\.wpe\.weight", r"transformer\.lm_head\.weight"]
        ),
    },
    SupportWeightInitModels.COCA: {
        # we reject all bias and weight parameters belonging to norms
        WeightInitTypes.PLAIN: RegexFilter(
            weights=[r"^(?!.*norm)(?!.*ln_).*\.weight$"], biases=[r"^(?!.*norm)(?!.*ln_).*\.bias$"]
        ),
        WeightInitTypes.SCALED: RegexFilter(weights=[], biases=[]),
        WeightInitTypes.SCALED_EMBED: RegexFilter(weights=[], biases=[]),
    },
}
