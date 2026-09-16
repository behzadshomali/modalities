import re
from pathlib import Path

from kernels import get_kernel

import torch.nn as nn
from torch.distributed.fsdp import FSDPModule as FSDP2
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP1
from torch.distributed.tensor import DTensor
from torch.optim import Adam, AdamW, Adafactor, Optimizer

from modalities.checkpointing.checkpoint_loading import FSDP1CheckpointLoadingIF
from modalities.exceptions import OptimizerError
from modalities.models.model import NNModel
from modalities.util import get_local_number_of_trainable_parameters, print_rank_0
from modalities.utils.logger_utils import get_logger
from modalities.utils.typing_utils import FSDPX

OptimizerGroups = list[dict[str, list[nn.Parameter] | float]]

def default_is_muon(name, x):
    skip_keys = ["embed_tokens", "lm_head", "tok_embeddings", "output"]
    return x.ndim >= 2 and not any(key in name for key in skip_keys)


def get_default_muon_param_groups(model, weight_decay, weight_decay_groups_excluded, is_muon_func=default_is_muon):
    muon_params_wd, muon_names_wd = [], []
    muon_params_no_wd, muon_names_no_wd = [], []
    non_muon_params_wd, non_muon_names_wd = [], []
    non_muon_params_no_wd, non_muon_names_no_wd = [], []
    
    # Determine if weight decay should be applied
    has_weight_decay_groups = weight_decay > 0 and len(weight_decay_groups_excluded) > 0
    
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        
        # Check if parameter should be excluded from weight decay
        exclude_wd = any(excluded in n for excluded in weight_decay_groups_excluded) if has_weight_decay_groups else False
        
        if is_muon_func(n, p):
            if exclude_wd:
                muon_params_no_wd.append(p)
                muon_names_no_wd.append(n)
            else:
                muon_params_wd.append(p)
                muon_names_wd.append(n)
        else:
            if exclude_wd:
                non_muon_params_no_wd.append(p)
                non_muon_names_no_wd.append(n)
            else:
                non_muon_params_wd.append(p)
                non_muon_names_wd.append(n)
    
    # Build parameter groups based on whether we have weight decay groups
    if not has_weight_decay_groups:
        # Simple case: 2 groups (muon/non-muon with same weight decay)
        param_groups = [
            {
                "params": muon_params_wd + muon_params_no_wd,
                "names": muon_names_wd + muon_names_no_wd,
                "use_muon": True,
                "weight_decay": weight_decay,
            },
            {
                "params": non_muon_params_wd + non_muon_params_no_wd,
                "names": non_muon_names_wd + non_muon_names_no_wd,
                "use_muon": False,
                "weight_decay": weight_decay,
            },
        ]
    else:
        # Complex case: 4 groups (muon/non-muon × with/without weight decay)
        param_groups = [
            {
                "params": muon_params_wd,
                "names": muon_names_wd,
                "use_muon": True,
                "weight_decay": weight_decay,
            },
            {
                "params": muon_params_no_wd,
                "names": muon_names_no_wd,
                "use_muon": True,
                "weight_decay": 0.0,
            },
            {
                "params": non_muon_params_wd,
                "names": non_muon_names_wd,
                "use_muon": False,
                "weight_decay": weight_decay,
            },
            {
                "params": non_muon_params_no_wd,
                "names": non_muon_names_no_wd,
                "use_muon": False,
                "weight_decay": 0.0,
            },
        ]

    # Drop empty param groups. With weight-decay exclusion enabled we always construct
    # the full set of (muon/non-muon) x (wd/no-wd) groups, but for a given model some of
    # these can end up with zero parameters. An empty group is a no-op for the optimizer,
    # leaves no trace when the optimizer state is saved (flatten_optimizer_state_dict keys
    # everything by parameter FQN), yet breaks loading: torch's _unflatten_optim_state_dict
    # does pg_state[-1]["params"][0] per in-memory group and raises IndexError on an empty
    # one. Removing empty groups keeps save/load symmetric and avoids that crash.
    param_groups = [group for group in param_groups if len(group["params"]) > 0]

    _assert_completeness_of_muon_param_groups(model, param_groups)
    return param_groups


def _assert_completeness_of_muon_param_groups(model: nn.Module, param_groups: list[dict]) -> None:
    """
    Checks that the number of trainable parameters in the muon param groups
    sums up to the total number of trainable model parameters as expected.
    """
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    num_in_groups = sum(p.numel() for group in param_groups for p in group["params"])
    print(f"Number of trainable parameters in model: {num_trainable:,}")
    print(f"Number of parameters in Muon param groups: {num_in_groups:,}")
    if num_in_groups != num_trainable:
        raise OptimizerError(
            f"Inconsistent number of parameters in Muon param groups: found {num_in_groups}, "
            f"but model has {num_trainable} trainable parameters."
        )


class OptimizerFactory:
    @staticmethod
    def get_adam(
        lr: float,
        betas: tuple[float, float],
        eps: float,
        weight_decay: float,
        weight_decay_groups_excluded: list[str],
        wrapped_model: nn.Module,
    ) -> Optimizer:
        optimizer_groups = get_optimizer_groups(wrapped_model, weight_decay, weight_decay_groups_excluded)
        optimizer = Adam(params=optimizer_groups, lr=lr, betas=betas, eps=eps)
        return optimizer

    @staticmethod
    def get_adam_w(
        lr: float,
        betas: tuple[float, float],
        eps: float,
        weight_decay: float,
        weight_decay_groups_excluded: list[str],
        wrapped_model: nn.Module,
    ) -> Optimizer:
        optimizer_groups = get_optimizer_groups(wrapped_model, weight_decay, weight_decay_groups_excluded)
        optimizer = AdamW(params=optimizer_groups, lr=lr, betas=betas, eps=eps)
        return optimizer

    def get_muon(
        lr: float,
        adamw_eps: float,
        adamw_betas: tuple[float, float],
        momentum: float,
        nesterov: bool,
        ns_steps: int,
        weight_decay: float,
        weight_decay_groups_excluded: list[str],
        wrapped_model: nn.Module,
    ) -> Optimizer:
        optimizer = get_kernel("motif-technologies/optimizer")
        # get_default_muon_param_groups = optimizer.muon.get_default_muon_param_groups
        
        params = get_default_muon_param_groups(wrapped_model, weight_decay, weight_decay_groups_excluded)
        optimizer = optimizer.Muon(
            params,
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps
        )
        return optimizer
    
    def get_adafactor(
        lr: float,
        wrapped_model: nn.Module,
        beta2_decay: float,
        eps: tuple[float | None, float],
        d: float,
        weight_decay: float,
        weight_decay_groups_excluded: list[str],
    ) -> Optimizer:

        optimizer_groups = get_optimizer_groups(wrapped_model, weight_decay, weight_decay_groups_excluded)
        optimizer = Adafactor(
            params=optimizer_groups,
            lr=lr,
            beta2_decay=beta2_decay,
            eps=eps,
            d=d,
        )
        return optimizer

    @staticmethod
    def get_fsdp1_checkpointed_optimizer_(
        checkpoint_loading: FSDP1CheckpointLoadingIF,
        checkpoint_path: Path,
        wrapped_model: FSDP1,
        optimizer: Optimizer,
    ) -> Optimizer:
        """Loads an FSDP1-checkpointed optimizer from a checkpoint file.

        Args:
            checkpoint_loading (FSDP1CheckpointLoadingIF): The FDSP1 checkpoint loading strategy.
            checkpoint_path (Path): The path to the checkpoint file.
            wrapped_model (FSDP1): The FSDP1 model associated with the optimizer.
            optimizer (Optimizer): The optimizer to load the checkpoint into.

        Returns:
            Optimizer: The optimizer loaded from the checkpoint.
        """
        checkpoint_loading.load_optimizer_checkpoint_(
            file_path=checkpoint_path, optimizer=optimizer, model=wrapped_model
        )
        return optimizer


def get_optimizer_groups(model: FSDP, weight_decay: float, weight_decay_groups_excluded: list[str]) -> OptimizerGroups:
    """
    divide model parameters into optimizer groups (with or without weight decay)

    inspired by:
    - https://github.com/pytorch/pytorch/issues/101343
    - https://github.com/karpathy/nanoGPT
    """
    if weight_decay == 0 or len(weight_decay_groups_excluded) == 0:
        # there will be 1 optimizer group, i.e. all parameters have the same weight decay
        optimizer_groups = [{"params": list(model.parameters()), "weight_decay": weight_decay}]
        optimizer_groups_names = ["all"]
    else:
        # there will be N optimizer groups, i.e. one for each model parameter group
        _check_existence_of_weight_decay_groups_excluded(model, weight_decay_groups_excluded)
        optimizer_groups, optimizer_groups_names = _create_optimizer_groups(
            model, weight_decay, weight_decay_groups_excluded
        )

    _assert_completeness_of_optimizer_groups(model, optimizer_groups)
    _print_optimizer_groups_overview(optimizer_groups, optimizer_groups_names)
    return optimizer_groups


def _check_existence_of_weight_decay_groups_excluded(model: nn.Module, weight_decay_groups_excluded: list[str]) -> None:
    """
    checks the existence of all groups
    that are to be excluded from weight decay

    Example GPT2:
        weight_decay_groups = {
            "linear": [".attn", ".mlp", ".lm_head.weight"],
            "embedding": [".wte", ".wpe"], "layernorm": [".*_norm"]]
        }
        weight_decay_groups_excluded = ["embedding", "layernorm"]
    """
    # FSDP 1
    if hasattr(model, "module"):
        nn_model: NNModel = model.module
    # FSDP 2
    else:
        nn_model = model
    weight_decay_groups = nn_model.weight_decay_groups
    for group in weight_decay_groups_excluded:
        if group not in weight_decay_groups.keys():
            get_logger(name="optimizer_factory").warning(
                f"group = {group} specified in weight_decay_groups_excluded is not "
                + f"in models optimizer_module_groups = {list(weight_decay_groups.keys())}. "
                + "(This might be due to pipeline parallelism and is not necessarily an error.)"
            )


def _create_optimizer_groups(
    model: FSDPX, weight_decay: float, weight_decay_groups_excluded: list[str]
) -> tuple[OptimizerGroups, list[str]]:
    """
    create optimizer groups of parameters with different weight decays that are to be used in Adam or AdamW
    """
    # FSDP 1
    if isinstance(model, FSDP1):
        nn_model: NNModel = model.module
        weight_decay_groups = nn_model.weight_decay_groups
        params = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}

    # FSDP 2
    elif isinstance(model, FSDP2):
        nn_model = model
        weight_decay_groups = nn_model.weight_decay_groups
        params = {
            name: param
            for name, param in model.named_parameters()
            if param.requires_grad and (not isinstance(param, DTensor) or param.to_local().numel() > 0)
        }

    else:
        raise OptimizerError(
            f"model {type(model)} is not an instance of FSDP1 or FSDP2. " "Please use the correct model type."
        )

    if (
        False
    ):  # This is for debugging only, and may serve as a convenient helper tool during the development of new models
        _print_params(params)

    if len(params) == 0:
        raise OptimizerError(
            f"model {type(model)} has no parameters with requires_grad=True (i.e., no traininable parameters)."
        )

    optimizer_groups = _build_optimizer_groups_via_weight_decay_split(
        weight_decay, weight_decay_groups_excluded, weight_decay_groups, params
    )
    return optimizer_groups, ["with_weight_decay", "without_weight_decay"]


def _build_optimizer_groups_via_weight_decay_split(
    weight_decay: float,
    weight_decay_groups_excluded: list[str],
    weight_decay_groups: dict[str, list[str]],
    params: dict[str, nn.Parameter],
) -> OptimizerGroups:
    params_per_weight_decay_groups: list[dict[str, object]] = [
        {
            "params": _filter_params_for_weight_decay_group(params, regex_expressions=weight_decay_groups[group]),
            "exclude": group in weight_decay_groups_excluded,
        }
        for group in weight_decay_groups.keys()
    ]

    # combine all parameter lists into two optimizer groups, one with and one without weight decay
    optimizer_groups: OptimizerGroups = [
        {
            "params": sum((p["params"] for p in params_per_weight_decay_groups if not p["exclude"]), []),
            "weight_decay": weight_decay,
        },
        {
            "params": sum((p["params"] for p in params_per_weight_decay_groups if p["exclude"]), []),
            "weight_decay": 0.0,
        },
    ]

    if len(optimizer_groups[0]["params"]) == 0 or len(optimizer_groups[1]["params"]) == 0:
        raise OptimizerError(
            "One of the optimizer groups has zero parameters. "
            "This indicates that the weight_decay_groups_excluded configuration is not compatible "
            "with the configured pipeline stages."
        )

    return optimizer_groups


def _filter_params_for_weight_decay_group(
    params: dict[str, list[nn.Parameter]], regex_expressions: list[str]
) -> list[nn.Parameter]:
    """
    filter parameters by their name.
    a parameter is kept if and only if it contains at least one of the regex expressions.
    """
    return [
        parameter
        for name, parameter in params.items()
        if any([bool(re.search(regex_expression, name)) for regex_expression in regex_expressions])
    ]


def _print_params(params) -> None:
    """
    for debugging only
    """
    for i, name in enumerate(params.keys()):
        print_rank_0(f"{i + 1} {name}")


def _print_optimizer_groups_overview(optimizer_groups: OptimizerGroups, optimizer_groups_names: list[str]) -> None:
    """
    for each optimizer group, the following is printed:
        - the number of modules
        - the number of parameters
        - the weight decay
    """
    assert len(optimizer_groups) == len(optimizer_groups_names)
    num_modules_all, num_params_all = 0, 0
    print_rank_0("=> optimizer groups:")
    for optimizer_group, optimizer_group_name in zip(optimizer_groups, optimizer_groups_names):
        num_modules = len(optimizer_group["params"])
        num_params = sum(parameter.numel() for parameter in optimizer_group["params"])
        print_rank_0(
            f"{optimizer_group_name} ({num_modules} modules with {num_params:,} parameters): "
            f"weight_decay = {optimizer_group['weight_decay']}"
        )
        num_modules_all += num_modules
        num_params_all += num_params
    print_rank_0(f"=> all ({num_modules_all} modules with {num_params_all:,} parameters)")


def _assert_completeness_of_optimizer_groups(model: nn.Module, optimizer_groups: OptimizerGroups) -> None:
    """
    checks that the number of parameters in the optimizer groups
    sum up to the total number of model parameters as expected
    """
    num_params_check = get_local_number_of_trainable_parameters(model)
    if isinstance(model, FSDP1):
        num_params = sum(p.numel() for optimizer_group in optimizer_groups for p in optimizer_group["params"])
    elif isinstance(model, FSDP2):
        num_params = sum(
            (p.to_local().numel() if isinstance(p, DTensor) else p.numel())
            for optimizer_group in optimizer_groups
            for p in optimizer_group["params"]
        )
    else:
        raise OptimizerError(
            f"Model {type(model)} is not an instance of FSDP1 or FSDP2. Please use the correct model type."
        )
    if num_params != num_params_check:
        raise OptimizerError(
            f"ERROR! Inconsistent number of parameters (found {num_params}, "
            + f"should be {num_params_check}) after split into optimizer parameter groups."
        )
