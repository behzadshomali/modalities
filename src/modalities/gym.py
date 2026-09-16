import os
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Callable

import torch
import torch.distributed as dist
import torch.nn as nn

from modalities.checkpointing.checkpoint_saving import CheckpointSaving
from modalities.checkpointing.stateful.app_state import AppState
from modalities.dataloader.dataloader import LLMDataLoader
from modalities.evaluator import Evaluator
from modalities.loss_functions import Loss
from modalities.models.parallelism.pipeline_parallelism import Pipeline
from modalities.trainer import Trainer
from modalities.training.training_progress import TrainingProgress
from modalities.util import print_rank_0


# Path of a sentinel file that, when present, forces a checkpoint at the next step boundary.
# The SLURM batch script creates it from its pre-timeout signal trap so that a requeued job
# resumes from a checkpoint taken right before the walltime kill, rather than from the last
# checkpoint on the regular `checkpointing_interval_in_steps` grid.
CHECKPOINT_NOW_FILE_ENV_VAR = "MODALITIES_CHECKPOINT_NOW_FILE"


def _forced_checkpoint_requested() -> bool:
    """Checks whether an out-of-schedule checkpoint was requested via the sentinel file.

    Only the global rank 0 touches the filesystem; the decision is then broadcast so that all
    ranks agree and enter the (collective) checkpoint saving together.

    Returns:
        bool: True if a checkpoint should be taken at this step boundary.
    """
    sentinel_path = os.environ.get(CHECKPOINT_NOW_FILE_ENV_VAR)
    if not sentinel_path:
        return False

    is_rank_0 = not dist.is_initialized() or dist.get_rank() == 0
    requested = torch.tensor(
        [1 if is_rank_0 and Path(sentinel_path).exists() else 0],
        dtype=torch.uint8,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    if dist.is_initialized():
        dist.broadcast(requested, src=0)
    return bool(requested.item())


def _clear_forced_checkpoint_request() -> None:
    """Consumes a pending out-of-schedule checkpoint request by removing the sentinel file.

    This MUST only be called once the checkpoint has actually been written: the SLURM batch
    script treats the sentinel disappearing as its "checkpoint is on disk" confirmation and
    requeues the job immediately afterwards. Deleting it any earlier kills the (collective)
    save mid-write, leaving an empty checkpoint folder and no `last_checkpoint_info.json`,
    so the next segment silently cold-starts from scratch.

    Removing it here also means we take exactly one extra checkpoint rather than checkpointing
    on every remaining step until the job is killed.
    """
    sentinel_path = os.environ.get(CHECKPOINT_NOW_FILE_ENV_VAR)
    if not sentinel_path:
        return

    if not dist.is_initialized() or dist.get_rank() == 0:
        Path(sentinel_path).unlink(missing_ok=True)


class Gym:
    """Class to perform the model training, including evaluation and checkpointing."""

    def __init__(self, trainer: Trainer, evaluator: Evaluator, loss_fun: Loss, num_ranks: int) -> None:
        """Initializes a Gym object.

        Args:
            trainer (Trainer): Trainer object to perform the training.
            evaluator (Evaluator): Evaluator object to perform the evaluation.
            loss_fun (Loss): Loss function applied during training and evaluation.
            num_ranks (int): Number of ranks used for distributed training.
        """
        self.trainer = trainer
        self.evaluator = evaluator
        self.loss_fun = loss_fun
        self.num_ranks = num_ranks

    def run(
        self,
        app_state: AppState,
        training_log_interval_in_steps: int,
        checkpointing_interval_in_steps: int,
        evaluation_interval_in_steps: int,
        train_data_loader: LLMDataLoader,
        evaluation_data_loaders: list[LLMDataLoader],
        checkpoint_saving: CheckpointSaving,
        scheduled_pipeline: Pipeline | None = None,
    ):
        """Runs the model training, including evaluation and checkpointing.

        Args:
            app_state (AppState): Application state containing the model, optimizer and lr scheduler.
            training_log_interval_in_steps (int): Interval in steps to log training progress.
            checkpointing_interval_in_steps (int): Interval in steps to save checkpoints.
            evaluation_interval_in_steps (int): Interval in steps to perform evaluation.
            train_data_loader (LLMDataLoader): Data loader with the training data.
            evaluation_data_loaders (list[LLMDataLoader]): List of data loaders with the evaluation data.
            checkpoint_saving (CheckpointSaving): Routine for saving checkpoints.
            scheduled_pipeline (Pipeline | None, optional): In case of pipeline parallelism, this is used to
                operate the model. Defaults to None.
        """
        evaluation_callback: Callable[[int], None] = partial(
            self._run_evaluation,
            model=app_state.model,
            evaluation_data_loaders=evaluation_data_loaders,
            evaluation_interval_in_steps=evaluation_interval_in_steps,
            scheduled_pipeline=scheduled_pipeline,
        )

        checkpointing_callback: Callable[[TrainingProgress], None] = partial(
            self._run_checkpointing,
            app_state=app_state,
            checkpoint_saving=checkpoint_saving,
            checkpointing_interval_in_steps=checkpointing_interval_in_steps,
        )

        print_rank_0(f"Start model training at {datetime.now()}.")
        self.trainer.train(
            app_state=app_state,
            train_loader=train_data_loader,
            loss_fun=self.loss_fun,
            evaluation_callback=evaluation_callback,
            checkpointing_callback=checkpointing_callback,
            training_log_interval_in_steps=training_log_interval_in_steps,
            scheduled_pipeline=scheduled_pipeline,
        )
        print_rank_0(f"Training done at {datetime.now()}.")

    def _run_checkpointing(
        self,
        app_state: AppState,
        training_progress: TrainingProgress,
        checkpoint_saving: CheckpointSaving,
        checkpointing_interval_in_steps: int,
    ):
        # NOTE: the modulo is evaluated first and is identical on all ranks, so short-circuiting
        # never leaves ranks disagreeing about whether to call the collective helper below.
        if (
            training_progress.num_seen_steps_total % checkpointing_interval_in_steps == 0
            or _forced_checkpoint_requested()
        ) and training_progress.num_seen_steps_total > 0:
            checkpoint_saving.save_checkpoint(
                training_progress=training_progress,
                evaluation_result=None,  # TODO implement checkpointing based on preceding evaluation results
                app_state=app_state,
                early_stopping_criterion_fulfilled=False,  # TODO: implement early stopping
            )
            # Only now is the checkpoint on disk, so only now may we signal that back to the
            # batch script waiting on the sentinel to requeue us.
            _clear_forced_checkpoint_request()

    def _run_evaluation(
        self,
        model: nn.Module,
        num_train_steps_done: int,
        evaluation_data_loaders: list[LLMDataLoader],
        evaluation_interval_in_steps: int,
        scheduled_pipeline: Pipeline | None = None,
    ):
        if num_train_steps_done % evaluation_interval_in_steps == 0:
            self.evaluator.evaluate(
                model=model,
                data_loaders=evaluation_data_loaders,
                loss_fun=self.loss_fun,
                num_train_steps_done=num_train_steps_done,
                scheduled_pipeline=scheduled_pipeline,
            )
