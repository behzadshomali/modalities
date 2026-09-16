import os
from functools import partial
from pathlib import Path

import torch
from omegaconf import DictConfig
from torch.distributed.checkpoint.default_planner import _EmptyStateDictLoadPlanner
from torch.distributed.checkpoint.filesystem import FileSystemReader
from torch.distributed.checkpoint.metadata import STATE_DICT_TYPE
from torch.distributed.checkpoint.state_dict_loader import _load_state_dict

from modalities.config.config import ConfigDictType, load_app_config_dict, save_yaml_config_dict
from modalities.utils.env import EnvOverride


def convert_dcp_to_torch(dcp_checkpoint_dir: str, output_dir: str, model_key: str = "model_raw") -> str:
    """Converts a DCP (Distributed Checkpoint) checkpoint—including
       FSDP2, PP, or TP checkpoints—to a standard PyTorch checkpoint.

    Args:
        dcp_checkpoint_dir (str): Directory containing the DCP checkpoint files (may include FSDP2, PP, or TP).
        output_dir (str): Directory to save the converted PyTorch checkpoint.
        model_key (str): Key of the model configuration in the modalities config.
    Returns:
        str: Path to the converted config file.
    """
    os.makedirs(output_dir, exist_ok=True)
    torch_checkpoint_file = os.path.join(output_dir, "pytorch_model.bin")
    torch_config_file = convert_config_file(dcp_checkpoint_dir, output_dir, model_key, torch_checkpoint_file)
    # TODO This is the (adapted) code from torch's dcp_to_torch_save(dcp_checkpoint_dir, torch_checkpoint_file)
    #      since we only want to convert the model state dict here. In future torch versions this function might
    #      support converting only parts of the checkpoint.
    #      (from torch.distributed.checkpoint.format_utils import dcp_to_torch_save)
    sd: STATE_DICT_TYPE = {}
    planner = _EmptyStateDictLoadPlanner(keys=["app.model"], allow_partial_load=True)
    _load_state_dict(sd, storage_reader=FileSystemReader(dcp_checkpoint_dir), planner=planner, no_dist=True)
    torch.save(sd["app"]["model"], torch_checkpoint_file)
    return torch_config_file


def convert_config_file(dcp_checkpoint_dir: str, output_dir: str, model_key: str, torch_checkpoint_file: str) -> str:
    """Converts the modalities config file for DCP to a config file for standard PyTorch checkpoint loading.
    Args:
        dcp_checkpoint_dir (str): Directory containing the DCP checkpoint files.
        output_dir (str): Directory to save the converted config file.
        model_key (str): Key of the model configuration in the modalities config.
        torch_checkpoint_file (str): Path to the converted PyTorch checkpoint file.
    Returns:
        str: Path to the converted config file.
    """
    config_src, dcp_config = load_dcp_config(dcp_checkpoint_dir)
    config_dst: str = os.path.join(output_dir, os.path.basename(config_src))
    if os.path.exists(config_dst):
        raise FileExistsError(f"Config file '{config_dst}' already exists.")
    torch_config: ConfigDictType = {
        "checkpointed_model": {
            "component_key": "model",
            "variant_key": "fsdp1_checkpointed",
            "config": {
                "checkpoint_loading": {
                    "component_key": "checkpoint_loading",
                    "variant_key": "torch",
                    "config": {
                        "device": "cpu",
                        "precision": "FP32",
                    },
                },
                "model": {
                    "instance_key": "model",
                    "pass_type": "BY_REFERENCE",
                },
                "checkpoint_path": torch_checkpoint_file,
            },
        },
    }
    if model_key not in dcp_config:
        raise KeyError(
            f"Model key '{model_key}' not found in config file '{config_src}'."
            f" Available keys: {list(dcp_config.keys())}"
        )
    torch_config["model"] = dcp_config[model_key]
    torch_config["model"]["config"]["use_meta_device"] = False
    save_yaml_config_dict(torch_config, Path(config_dst))
    return config_dst


def _offline_warmstart_resolver_fun(var_name: str, checkpoint_dir: str) -> DictConfig:
    """Stands in for the `warmstart_env` resolver when a config is read outside of training.

    See `load_dcp_config` for why this is needed.
    """
    if var_name != "checkpoint_paths":
        raise ValueError(f"Unknown variable name {var_name}. Should be 'checkpoint_paths'.")
    return DictConfig({"checkpoint_folder_path": checkpoint_dir})


def load_dcp_config(dcp_checkpoint_dir: str) -> tuple[str, ConfigDictType]:
    with EnvOverride({"LOCAL_RANK": "0", "RANK": "0", "WORLD_SIZE": "1"}):
        config_src: str | None = find_yaml_config_in_dir(dcp_checkpoint_dir)
        if config_src is None:
            config_src = find_yaml_config_in_dir(str(Path(dcp_checkpoint_dir).parent))
        if config_src is None:
            raise FileNotFoundError("No YAML config file found in checkpoint directory or its parent.")
        # A run that was requeued stores its *warmstart* config next to the checkpoints, and that
        # config interpolates `${warmstart_env:checkpoint_paths}` -- a resolver registered only by
        # the `modalities warmstart` entrypoint, which passes the last_checkpoint_info file. Since
        # OmegaConf resolves the whole file eagerly, without a stand-in here every checkpoint from
        # a resumed run is unloadable outside training (evaluation, conversion, inference).
        # Pointing it at the checkpoint we are loading anyway keeps the config self-consistent.
        resolver_funs = {
            "warmstart_env": partial(_offline_warmstart_resolver_fun, checkpoint_dir=dcp_checkpoint_dir)
        }
        dcp_config = load_app_config_dict(
            Path(config_src), experiment_id="-1", additional_resolver_funs=resolver_funs
        )
        return config_src, dcp_config


def find_yaml_config_in_dir(directory: str) -> str | None:
    """Finds the first YAML config file in the given directory.

    Args:
        directory (str): Directory to search for YAML files.

    Returns:
        str | None: Path to the found YAML file or None if not found.
    """
    if not os.path.isdir(directory) or not os.access(directory, os.R_OK):
        # Directory does not exist or is not accessible
        return None
    for filename in os.listdir(directory):
        if filename.endswith(".yaml") or filename.endswith(".yml"):
            return os.path.join(directory, filename)
    return None
