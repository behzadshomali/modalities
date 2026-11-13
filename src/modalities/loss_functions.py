from abc import ABC, abstractmethod
from typing import List, Tuple, overload

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss

from modalities.batch import InferenceResultBatch


# softmax(W - d) over the next-occurrence distance d decays like exp(-d), so entries beyond
# d = 64 carry relative mass < e^-64, which is invisible in fp32. Truncating the window there is
# therefore exact for any window_size >= 64, and it avoids materializing a [B, S, V] target.
TOP_EFFECTIVE_WINDOW = 64


def top_listnet_loss(top_logits: torch.Tensor, labels: torch.Tensor, window_size: int = 4096) -> torch.Tensor:
    """Token Order Prediction loss (Zuhri et al., 2025, arXiv:2508.19228, Eq. 5 + Alg. 1).

    The target at position t ranks upcoming tokens by proximity. Following the reference
    ``seq_to_top`` applied to the already-shifted labels (labels[t] = x_{t+1}), the token
    ``labels[t+j]`` gets score ``W - j`` at its *first* occurrence in ``labels[t : t+W]``, and every
    other vocabulary entry gets -inf. The loss is ListNet,
    ``-sum_v softmax(y_t)_v * log_softmax(u_TOP(h_t))_v``, averaged over positions.

    Since softmax(W - j) = softmax(-j), only the first TOP_EFFECTIVE_WINDOW offsets matter in fp32,
    so the loss gathers those log-probs instead of building the dense target. Near the end of the
    sequence the window is cut at S (the reference pads the input with W extra tokens instead).
    Unlike the reference triton kernel, which stores scores in fp16 (spacing 2 above 2048, which
    ties the two nearest tokens when W=4096), the scores here are exact.

    Args:
        top_logits: [B, S, V] output of the TOP head.
        labels: [B, S] next-token targets (already shifted).
        window_size: W of the TOP paper (default 4096, their setting).
    """
    per_position, has_target = top_listnet_per_position(top_logits, labels, window_size)
    return per_position.sum() / has_target.sum().clamp(min=1)


def top_listnet_per_position(
    top_logits: torch.Tensor, labels: torch.Tensor, window_size: int = 4096
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position TOP ListNet loss [B, S] and the mask of positions that have a target."""
    B, S, V = top_logits.shape
    K = min(window_size, TOP_EFFECTIVE_WINDOW)
    labels = labels.long()
    pad = torch.full((B, K - 1), -1, dtype=labels.dtype, device=labels.device)
    ids = torch.cat([labels, pad], dim=1).unfold(1, K, 1)  # [B, S, K], ids[b, t, j] = labels[b, t + j]
    valid = (ids >= 0) & (ids < V)
    same = ids.unsqueeze(-1) == ids.unsqueeze(-2)  # [B, S, K, K]: same[..., j, j']
    earlier = torch.ones(K, K, dtype=torch.bool, device=ids.device).tril(diagonal=-1)  # j' < j
    first = valid & ~(same & earlier).any(-1)
    offsets = torch.arange(K, device=ids.device, dtype=torch.float32)
    scores = torch.where(first, -offsets, torch.full_like(offsets, float("-inf")))
    has_target = first.any(-1)  # True everywhere unless labels are invalid
    target = torch.where(has_target.unsqueeze(-1), torch.softmax(scores, dim=-1), torch.zeros_like(scores))
    target = target.nan_to_num(0.0)

    logits = top_logits.float()
    log_probs = logits.gather(-1, ids.clamp(0, V - 1)) - torch.logsumexp(logits, dim=-1, keepdim=True)
    per_position = -(target * log_probs).sum(-1)  # [B, S]
    return per_position, has_target


def compute_aux_mtp_loss(
    raw_outputs: dict, labels: torch.Tensor, ce_loss_fun: nn.Module, top_window: int
) -> torch.Tensor | None:
    """Raw (unweighted) loss of the published-MTP baseline head, or None if the model has none.

    - "aux_mtp_logits" (DeepSeek-V3 MTP, D=1): [B, S-1, V], position i predicts x_{i+2} = labels[:, i+1].
    - "aux_top_logits" (TOP): [B, S, V], ListNet over upcoming-token proximity.
    """
    if not isinstance(raw_outputs, dict):
        return None
    if "aux_mtp_logits" in raw_outputs:
        aux_logits = raw_outputs["aux_mtp_logits"]
        aux_labels = labels[:, 1:].to(aux_logits.device).long()
        return ce_loss_fun(aux_logits.contiguous().view(-1, aux_logits.size(-1)), aux_labels.contiguous().view(-1))
    if "aux_top_logits" in raw_outputs:
        top_logits = raw_outputs["aux_top_logits"]
        return top_listnet_loss(top_logits, labels.to(top_logits.device), window_size=top_window)
    return None


def _check_aux_mtp_consistency(aux_loss: torch.Tensor | None, aux_mtp_weight: float, tag: str) -> None:
    if aux_mtp_weight > 0 and aux_loss is None:
        raise ValueError(
            f"{tag}: aux_mtp_weight={aux_mtp_weight} > 0 but the model returns no aux-MTP outputs. "
            "Set model_raw.config.aux_mtp_type to 'deepseek' or 'top'."
        )
    if aux_mtp_weight == 0 and aux_loss is not None:
        raise ValueError(
            f"{tag}: the model has an aux-MTP head (aux_mtp_type is set) but aux_mtp_weight is 0, so the "
            "head would never be trained. Set aux_mtp_weight > 0 or remove aux_mtp_type."
        )


class Loss(ABC):
    def __init__(self, tag: str):
        self._tag = tag

    @property
    def tag(self) -> str:
        return self._tag

    @abstractmethod
    def __call__(self, forward_batch: InferenceResultBatch) -> torch.Tensor:
        """
        Calculates the loss
        :return: Loss tensor
        """
        raise NotImplementedError


class CLMCrossEntropyLoss(Loss):
    def __init__(self, target_key: str, prediction_key: str, tag: str = "CLMCrossEntropyLoss"):
        super().__init__(tag)
        self.target_key = target_key
        self.prediction_key = prediction_key
        # Mean over the tokens in the local-batch (batch per rank)
        self.loss_fun = CrossEntropyLoss(reduction="mean")

    @overload
    def __call__(self, forward_batch: InferenceResultBatch) -> torch.Tensor:
        ...

    @overload
    def __call__(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ...

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        labels, lm_logits = self._parse_arguments(args, kwargs)

        # move labels to correct device to enable model parallelism
        labels = labels.to(lm_logits.device)
        shift_logits = lm_logits.contiguous()
        shift_labels = labels.contiguous().long()
        # Flatten the tokens. We compute here, the loss per token.
        loss = self.loss_fun(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        return loss

    def _parse_arguments(
        self,
        args: list[torch.Tensor] | list[InferenceResultBatch],
        kwargs: dict[str, torch.Tensor] | dict[str, InferenceResultBatch],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if len(args) == 1 and isinstance(args[0], InferenceResultBatch):
            forward_batch = args[0]
            labels = forward_batch.get_targets(self.target_key)
            lm_logits = forward_batch.get_predictions(self.prediction_key)
        elif "forward_batch" in kwargs and isinstance(kwargs["forward_batch"], InferenceResultBatch):
            forward_batch = kwargs["forward_batch"]
            labels = forward_batch.get_targets(self.target_key)
            lm_logits = forward_batch.get_predictions(self.prediction_key)
        elif len(args) == 2 and all(isinstance(arg, torch.Tensor) for arg in args):
            lm_logits, labels = args
        elif (
            "outputs" in kwargs
            and "targets" in kwargs
            and isinstance(kwargs["outputs"], torch.Tensor)
            and isinstance(kwargs["targets"], torch.Tensor)
        ):
            lm_logits = kwargs["outputs"]
            labels = kwargs["targets"]
        elif (
            len(args) == 1
            and "targets" in kwargs
            and isinstance(args[0], torch.Tensor)
            and isinstance(kwargs["targets"], torch.Tensor)
        ):
            lm_logits = args[0]
            labels = kwargs["targets"]
        else:
            raise TypeError("Invalid arguments for CLMCrossEntropyLoss.__call__")
        return labels, lm_logits
    

class CLMRecurrenceCosineSimPenaltyLoss(CLMCrossEntropyLoss):
    def __init__(
        self, 
        target_key: str, 
        prediction_key: str, 
        penalty_alpha: float = 1.0,
        aux_mtp_weight: float = 0.0,
        aux_top_window: int = 4096,
        tag: str = "CLMRecurrenceCosineSimPenaltyLoss"
    ):
        """
        Args:
            target_key: Key to retrieve targets from the batch.
            prediction_key: Key to retrieve predictions from the batch.
            penalty_alpha: Coefficient (lambda) for the recurrence penalty term.
            aux_mtp_weight: Weight of the published-MTP baseline term (DeepSeek-MTP / TOP), which
                requires model aux_mtp_type. When active, the third returned element is this raw
                aux loss (logged as the "aux" metric) instead of the penalty.
            aux_top_window: TOP window size W (only used for aux_mtp_type="top").
            tag: Name of the loss module.
        """
        super().__init__(target_key, prediction_key, tag)
        self.penalty_alpha = penalty_alpha
        self.aux_mtp_weight = aux_mtp_weight
        self.aux_top_window = aux_top_window

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        # 1. Parse arguments using the parent class logic to get raw inputs
        labels, raw_outputs = self._parse_arguments(args, kwargs)

        # 2. Extract Logits and Penalty
        # Check if the output is the dictionary format provided in the prompt
        recurrence_embedding_cosine_similarity = torch.tensor(-10.0, device=labels.device)
        recurrence_embedding_mse_similarity = torch.tensor(-10.0, device=labels.device)
        
        if isinstance(raw_outputs, dict):
            # Extract logits (h)
            lm_logits = raw_outputs.get("logits")
            
            # Extract the similarity penalty if it exists
            if "recurrence_embedding_cosine_similarity" in raw_outputs:
                recurrence_embedding_cosine_similarity = raw_outputs["recurrence_embedding_cosine_similarity"]
                
                # Ensure penalty is on the correct device
                if recurrence_embedding_cosine_similarity.device != lm_logits.device:
                    recurrence_embedding_cosine_similarity = recurrence_embedding_cosine_similarity.to(lm_logits.device)
            if "recurrence_embedding_mse_similarity" in raw_outputs:
                recurrence_embedding_mse_similarity = raw_outputs["recurrence_embedding_mse_similarity"]
                
                # Ensure penalty is on the correct device
                if recurrence_embedding_mse_similarity.device != lm_logits.device:
                    recurrence_embedding_mse_similarity = recurrence_embedding_mse_similarity.to(lm_logits.device)
        else:
            # Fallback: Assumption that raw_outputs are just the logits (standard behavior)
            lm_logits = raw_outputs

        # 3. Standard Cross Entropy Calculation
        # Move labels to correct device
        labels = labels.to(lm_logits.device)
        shift_logits = lm_logits.contiguous()
        shift_labels = labels.contiguous().long()

        # Flatten tokens for CE Loss
        ce_loss = self.loss_fun(
            shift_logits.view(-1, shift_logits.size(-1)), 
            shift_labels.view(-1)
        )

        # 4. Combine Losses
        # L_total = L_ce + (weight * L_penalty)

        # (1,1), (0,1), (0.5,0) --> y = 4x^2 - 4x + 1
        penalty = 4 * (recurrence_embedding_cosine_similarity ** 2) - 4 * recurrence_embedding_cosine_similarity + 1
        total_loss = ce_loss + (self.penalty_alpha * penalty)

        aux_loss = compute_aux_mtp_loss(raw_outputs, labels, self.loss_fun, self.aux_top_window)
        _check_aux_mtp_consistency(aux_loss, self.aux_mtp_weight, self.tag)
        if aux_loss is not None:
            total_loss = total_loss + self.aux_mtp_weight * aux_loss
            return total_loss, ce_loss, aux_loss

        return total_loss, ce_loss, self.penalty_alpha * penalty
    

class CLMRecurrenceEntropyPenaltyLoss(CLMCrossEntropyLoss):
    def __init__(
        self, 
        target_key: str, 
        prediction_key: str, 
        penalty_alpha: float = 1.0, 
        tag: str = "CLMRecurrenceEntropyPenaltyLoss"
    ):
        """
        Args:
            target_key: Key to retrieve targets from the batch.
            prediction_key: Key to retrieve predictions from the batch.
            penalty_alpha: Coefficient (lambda) for the recurrence penalty term.
            tag: Name of the loss module.
        """
        super().__init__(target_key, prediction_key, tag)
        self.penalty_alpha = penalty_alpha

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        # 1. Parse arguments using the parent class logic to get raw inputs
        labels, raw_outputs = self._parse_arguments(args, kwargs)

        
        
        if isinstance(raw_outputs, dict):
            # Extract logits (h)
            lm_logits = raw_outputs.get("logits")
            
            # Extract the each_recurrence_entropy if it exists
            if "each_recurrence_entropy" in raw_outputs:
                each_recurrence_entropy = raw_outputs["each_recurrence_entropy"]
                
                # Ensure penalty is on the correct device
                if each_recurrence_entropy.device != lm_logits.device:
                    each_recurrence_entropy = each_recurrence_entropy.to(lm_logits.device)

        else:
            raise ValueError("Expected raw_outputs to be a dictionary containing at least 'logits' and 'each_recurrence_entropy'.")

        # 3. Standard Cross Entropy Calculation
        # Move labels to correct device
        labels = labels.to(lm_logits.device)
        shift_logits = lm_logits.contiguous()
        shift_labels = labels.contiguous().long()

        # Flatten tokens for CE Loss
        ce_loss = self.loss_fun(
            shift_logits.view(-1, shift_logits.size(-1)), 
            shift_labels.view(-1)
        )

        entropy_weights = torch.tensor([i for i in range(1, len(each_recurrence_entropy)+1)], device=lm_logits.device, dtype=each_recurrence_entropy.dtype) # TODO: maybe start from 0 so we don't care about the first iteration entropy as it always exists
        normalized_entropy_weights = entropy_weights / entropy_weights.sum()
        penalty = sum(e * w for e, w in zip(each_recurrence_entropy, normalized_entropy_weights))

        total_loss = ce_loss + (self.penalty_alpha * penalty)
        return total_loss, ce_loss, self.penalty_alpha * penalty


class CLMRecurrenceWeightedLoss(CLMCrossEntropyLoss):
    def __init__(
        self, 
        target_key: str, 
        prediction_key: str, 
        penalty_alpha: float = 1.0, 
        tag: str = "CLMRecurrenceWeightedLoss"
    ):
        """
        Args:
            target_key: Key to retrieve targets from the batch.
            prediction_key: Key to retrieve predictions from the batch.
            penalty_alpha: Coefficient (lambda) for the recurrence penalty term.
            tag: Name of the loss module.
        """
        super().__init__(target_key, prediction_key, tag)
        self.penalty_alpha = penalty_alpha

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        # 1. Parse arguments using the parent class logic to get raw inputs
        labels, raw_outputs = self._parse_arguments(args, kwargs)

        
        
        if isinstance(raw_outputs, dict):
            # Extract logits (h)
            # lm_logits = raw_outputs.get("logits")
            
            # Extract the each_recurrence_logits if it exists
            # if "each_recurrence_logits" in raw_outputs:
            each_recurrence_logits = raw_outputs["each_recurrence_logits"]
            device = each_recurrence_logits[0].device
            
            # Ensure penalty is on the correct device
            # if each_recurrence_logits.device != lm_logits.device:
            #     each_recurrence_logits = each_recurrence_logits.to(lm_logits.device)
        else:
            raise ValueError("Expected raw_outputs to be a dictionary containing 'each_recurrence_logits'.")

        # 3. Standard Cross Entropy Calculation
        # Move labels to correct device
        labels = labels.to(device)
        shift_labels = labels.contiguous().long()

        ce_loss_list = []
        for r in range(len(each_recurrence_logits)):
            lm_logits = each_recurrence_logits[r]
            shift_logits = lm_logits.contiguous()

            # Flatten tokens for CE Loss
            ce_loss = self.loss_fun(
                shift_logits.view(-1, shift_logits.size(-1)), 
                shift_labels.view(-1)
            )
            ce_loss_list.append(ce_loss)

        loss_weights = torch.tensor([i for i in range(1, len(ce_loss_list)+1)], device=device, dtype=each_recurrence_logits[0].dtype)
        normalized_loss_weights = loss_weights / loss_weights.sum()

        total_loss = sum(l * w for l, w in zip(ce_loss_list, normalized_loss_weights))
        return total_loss, ce_loss_list[-1], torch.tensor(0.0)  # return the last ce_loss as representative


class MTPCrossEntropyLoss(Loss):
    def __init__(
        self, 
        target_key: str, 
        prediction_key: str, 
        mtp_prediction_key: str = "mtp_logits", 
        mtp_lambda: float = 1.0,
        perform_gradient_projection: bool = False,
        tag: str = "MTPCrossEntropyLoss"
    ):
        """
        Args:
            target_key: Key to retrieve targets from the batch.
            prediction_key: Key to retrieve the MAIN head logits.
            mtp_prediction_key: Key to retrieve the list of MTP head logits.
            mtp_lambda: Weighting factor for the MTP auxiliary loss. 
                        Paper suggests 1.0 or similar.
            perform_gradient_projection: If True, returns detailed losses to allow gradient projection.
            tag: Tag for logging.
        """
        super().__init__(tag)
        self.target_key = target_key
        self.prediction_key = prediction_key
        self.mtp_prediction_key = mtp_prediction_key
        self.mtp_lambda = mtp_lambda
        self.perform_gradient_projection = perform_gradient_projection
        
        # Mean over the tokens in the local-batch
        self.loss_fun = CrossEntropyLoss(reduction="mean")

    @overload
    def __call__(self, forward_batch: InferenceResultBatch) -> torch.Tensor:
        ...

    @overload
    def __call__(self, outputs: torch.Tensor, mtp_outputs: List[torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
        ...

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        labels, _, mtp_logits_list = self._parse_arguments(args, kwargs)

        # Move labels to correct device
        labels = labels.to(mtp_logits_list[0].device).long()
        shift_logits = mtp_logits_list[0].contiguous()
        shift_labels = labels.contiguous().long()
        
        # --- 1. Main Head Loss (Next Token Prediction) ---
        # If input is x_1...x_t, labels should be x_2...x_{t+1}
        
        # regular next-token prediction loss
        # based on the first iteration logits
        next_token_loss = self.loss_fun(
            shift_logits.view(-1, shift_logits.size(-1)), 
            shift_labels.view(-1)
        )

        # --- 2. MTP Heads Loss ---
        # if mtp_logits_list:
        mtp_loss_sum = 0.0
        mtp_component_losses = []
        
        for i, mtp_logits in enumerate(mtp_logits_list[1:]): # Skip the first one as its loss is already calculated in ce_loss
            # i=0 -> Head predicts 2nd future token (t+2)
            # i=1 -> Head predicts 3rd future token (t+3)
            
            # The 'distance' from the Main Head target is i + 1
            shift = i + 1
            
            mtp_logits = mtp_logits.contiguous()
            slice_logits = mtp_logits[:, :-shift, :].contiguous()
            slice_labels = labels[:, shift:].contiguous()
            
            if slice_labels.size(1) > 0:
                current_mtp_loss = self.loss_fun(
                    slice_logits.view(-1, slice_logits.size(-1)),
                    slice_labels.view(-1)
                )
                mtp_loss_sum += current_mtp_loss
                # We store the weighted component expected for backward
                # The total loss uses average: mtp_lambda * sum / N
                # So component is: mtp_lambda * current_mtp_loss / N
                if self.perform_gradient_projection:
                    N = len(mtp_logits_list) - 1
                    mtp_component_losses.append(self.mtp_lambda * current_mtp_loss / N)
        
        # Combine losses
        mtp_term = self.mtp_lambda * (mtp_loss_sum / (len(mtp_logits_list) - 1))
        total_loss = next_token_loss + mtp_term
        
        if self.perform_gradient_projection:
            return total_loss, next_token_loss, mtp_term, mtp_component_losses
            
        return total_loss, next_token_loss, mtp_term

    def _parse_arguments(
        self,
        args: list,
        kwargs: dict,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        
        if len(args) == 1 and isinstance(args[0], InferenceResultBatch):
            forward_batch = args[0]
            labels = forward_batch.get_targets(self.target_key)
            lm_logits = forward_batch.get_predictions(self.prediction_key)
        elif "forward_batch" in kwargs and isinstance(kwargs["forward_batch"], InferenceResultBatch):
            forward_batch = kwargs["forward_batch"]
            labels = forward_batch.get_targets(self.target_key)
            lm_logits = forward_batch.get_predictions(self.prediction_key)
        elif len(args) == 2 and all(isinstance(arg, torch.Tensor) for arg in args):
            lm_logits, labels = args
        elif (
            "outputs" in kwargs
            and "targets" in kwargs
            and isinstance(kwargs["outputs"], torch.Tensor)
            and isinstance(kwargs["targets"], torch.Tensor)
        ):
            lm_logits = kwargs["outputs"]
            labels = kwargs["targets"]
        elif (
            len(args) == 1
            and "targets" in kwargs
            and isinstance(args[0], torch.Tensor)
            and isinstance(kwargs["targets"], torch.Tensor)
        ):
            lm_logits = args[0]
            labels = kwargs["targets"]
        else:
            raise TypeError("Invalid arguments for CLMCrossEntropyLoss.__call__")
        
        # Extract MTP logits list
        mtp_logits_list = lm_logits[self.mtp_prediction_key]
        return labels, lm_logits, mtp_logits_list

class MTPCrossEntropyLossTemporalDiscounting(Loss):
    def __init__(
        self, 
        target_key: str, 
        prediction_key: str, 
        mtp_prediction_key: str = "mtp_logits", 
        mtp_lambda: float = 1.0,
        discount_factor: float = 0.9,
        mtp_lambda_scheduler = None,
        perform_gradient_projection: bool = False,
        monitor_gradient_conflicts: bool = False,
        tag: str = "MTPCrossEntropyLossTemporalDiscounting"
    ):
        """
        Args:
            target_key: Key to retrieve targets from the batch.
            prediction_key: Key to retrieve the MAIN head logits.
            mtp_prediction_key: Key to retrieve the list of MTP head logits.
            mtp_lambda: Weighting factor for the MTP auxiliary loss. 
                        Paper suggests 1.0 or similar. This is the initial value
                        if mtp_lambda_scheduler is provided.
            discount_factor: Temporal discount factor for future predictions.
            mtp_lambda_scheduler: Optional scheduler for dynamically adjusting mtp_lambda.
                                   If provided, uses scheduler.mtp_lambda instead of self.mtp_lambda.
            perform_gradient_projection: If True, returns detailed losses to allow gradient projection.
            tag: Tag for logging.
        """
        super().__init__(tag)
        self.target_key = target_key
        self.prediction_key = prediction_key
        self.mtp_prediction_key = mtp_prediction_key
        self.mtp_lambda = mtp_lambda
        self.discount_factor = discount_factor
        self.mtp_lambda_scheduler = mtp_lambda_scheduler
        self.perform_gradient_projection = perform_gradient_projection
        self.monitor_gradient_conflicts = monitor_gradient_conflicts

        
        # Mean over the tokens in the local-batch
        self.loss_fun = CrossEntropyLoss(reduction="mean")

    @overload
    def __call__(self, forward_batch: InferenceResultBatch) -> torch.Tensor:
        ...

    @overload
    def __call__(self, outputs: torch.Tensor, mtp_outputs: List[torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
        ...

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        labels, _, mtp_logits_list = self._parse_arguments(args, kwargs)

        # Move labels to correct device
        labels = labels.to(mtp_logits_list[0].device).long()
        shift_logits = mtp_logits_list[0].contiguous()
        shift_labels = labels.contiguous().long()
        
        # --- 1. Main Head Loss (Next Token Prediction) ---
        # If input is x_1...x_t, labels should be x_2...x_{t+1}
        
        # regular next-token prediction loss
        # based on the first iteration logits
        next_token_loss = self.loss_fun(
            shift_logits.view(-1, shift_logits.size(-1)), 
            shift_labels.view(-1)
        )

        # --- 2. MTP Heads Loss ---
        # if mtp_logits_list:
        mtp_loss_sum = 0.0
        mtp_component_losses = []
        
        # Use scheduled mtp_lambda if scheduler is provided, otherwise use the fixed value
        current_mtp_lambda = (
            self.mtp_lambda_scheduler.mtp_lambda 
            if self.mtp_lambda_scheduler is not None 
            else self.mtp_lambda
        )

        for i, mtp_logits in enumerate(mtp_logits_list[1:]): # Skip the first one as its loss is already calculated in ce_loss
            # i=0 -> Head predicts 2nd future token (t+2)
            # i=1 -> Head predicts 3rd future token (t+3)
            
            # The 'distance' from the Main Head target is i + 1
            shift = i + 1
            
            mtp_logits = mtp_logits.contiguous()
            slice_logits = mtp_logits[:, :-shift, :].contiguous()
            slice_labels = labels[:, shift:].contiguous()
            
            if slice_labels.size(1) > 0:
                current_mtp_loss = self.loss_fun(
                    slice_logits.view(-1, slice_logits.size(-1)),
                    slice_labels.view(-1)
                )
                weighted_loss = current_mtp_loss * (self.discount_factor ** shift)
                mtp_loss_sum += weighted_loss
                if self.perform_gradient_projection:
                    mtp_component_losses.append(current_mtp_lambda * weighted_loss)
        
        # Combine losses
        mtp_term = current_mtp_lambda * mtp_loss_sum
        total_loss = next_token_loss + mtp_term
        
        if self.perform_gradient_projection:
            return total_loss, next_token_loss, mtp_term, mtp_component_losses
            
        return total_loss, next_token_loss, mtp_term

    def _parse_arguments(
        self,
        args: list,
        kwargs: dict,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        
        if len(args) == 1 and isinstance(args[0], InferenceResultBatch):
            forward_batch = args[0]
            labels = forward_batch.get_targets(self.target_key)
            lm_logits = forward_batch.get_predictions(self.prediction_key)
        elif "forward_batch" in kwargs and isinstance(kwargs["forward_batch"], InferenceResultBatch):
            forward_batch = kwargs["forward_batch"]
            labels = forward_batch.get_targets(self.target_key)
            lm_logits = forward_batch.get_predictions(self.prediction_key)
        elif len(args) == 2 and all(isinstance(arg, torch.Tensor) for arg in args):
            lm_logits, labels = args
        elif (
            "outputs" in kwargs
            and "targets" in kwargs
            and isinstance(kwargs["outputs"], torch.Tensor)
            and isinstance(kwargs["targets"], torch.Tensor)
        ):
            lm_logits = kwargs["outputs"]
            labels = kwargs["targets"]
        elif (
            len(args) == 1
            and "targets" in kwargs
            and isinstance(args[0], torch.Tensor)
            and isinstance(kwargs["targets"], torch.Tensor)
        ):
            lm_logits = args[0]
            labels = kwargs["targets"]
        else:
            raise TypeError("Invalid arguments for CLMCrossEntropyLoss.__call__")
        
        # Extract MTP logits list
        mtp_logits_list = lm_logits[self.mtp_prediction_key]
        return labels, lm_logits, mtp_logits_list


def nce_loss(
    embedding1: torch.Tensor, embedding2: torch.Tensor, device: torch.device, is_asymmetric: bool, temperature: float
) -> torch.Tensor:
    """
    This implementation calculates the noise contrastive estimation loss between embeddings of two different modalities
    Implementation slightly adapted from https://arxiv.org/pdf/1912.06430.pdf, https://github.com/antoine77340/MIL-NCE_HowTo100M
    changes include adding a temperature value and the choice of calculating asymmetric loss w.r.t. one modality
    This implementation is adapted to contrastive loss from CoCa model https://arxiv.org/pdf/2205.01917.pdf

    Args:
        embedding1 (torch.Tensor): embeddings from modality 1 of size batch_size x embed_dim.
        embedding2 (torch.Tensor): embeddings from modality 2 of size batch_size x embed_dim.
        device (torch.device): torch device for calculating loss.
        is_asymmetric (bool): boolean value to specify if the loss is calculated in one direction or both directions.
        temperature (float): temperature value for regulating loss.

    Returns:
            torch.Tensor: loss tensor.
    """
    # calculating the similarity matrix of size (batch_size x batch_size)
    sim_matrix = torch.matmul(embedding1, embedding2.t()) / temperature
    # numerator of loss: using similarity scores for all positive pairs (e.g., image and its caption)
    numerator = sim_matrix * torch.eye(sim_matrix.shape[0], device=device)
    numerator = numerator.sum(dim=0).view(sim_matrix.shape[0], -1)
    numerator = torch.logsumexp(numerator, dim=1)
    if is_asymmetric:
        # denominator of loss: using all similarity scores for all pairs (positive and negative)
        denominator = torch.logsumexp(sim_matrix, dim=1)
    else:
        # calculate bidirectional loss
        numerator *= 2
        denominator = torch.logsumexp(sim_matrix, dim=1) + torch.logsumexp(sim_matrix.t(), dim=1)
    return torch.mean(denominator - numerator)  # calculated in log space


class NCELoss(Loss):
    def __init__(
        self,
        prediction_key1: str,
        prediction_key2: str,
        is_asymmetric: bool = True,
        temperature: float = 1.0,
        tag: str = "NCELoss",
    ):
        """
        Noise Contrastive Estimation Loss

        Args:
            prediction_key1 (str): key to access embedding 1.
            prediction_key2 (str): key to access embedding 2.
            is_asymmetric (bool, optional): specifies symmetric or asymmetric calculation of NCEloss. Defaults to True.
            temperature (float, optional): temperature. Defaults to 1.0.
            tag (str, optional): Defaults to "NCELoss".
        """
        super().__init__(tag)
        self.prediction_key1 = prediction_key1
        self.prediction_key2 = prediction_key2
        self.is_asymmetric = is_asymmetric
        self.temperature = temperature

    def __call__(self, forward_batch: InferenceResultBatch) -> torch.Tensor:
        """
        Args:
            forward_batch (InferenceResultBatch): data batch.

        Returns:
            torch.Tensor: loss tensor.
        """
        embedding1 = forward_batch.get_predictions(self.prediction_key1)
        embedding2 = forward_batch.get_predictions(self.prediction_key2)

        contiguous_embedding1 = embedding1.contiguous()
        contiguous_embedding2 = embedding2.contiguous()

        loss = nce_loss(
            contiguous_embedding1, contiguous_embedding2, embedding1.device, self.is_asymmetric, self.temperature
        )
        return loss

class MTPCrossEntropyLossTemporalDiscountingPonder(Loss):
    def __init__(
        self, 
        target_key: str, 
        prediction_key: str, 
        mtp_prediction_key: str = "mtp_logits", 
        mtp_lambda: float = 1.0,
        discount_factor: float = 0.9,
        mtp_lambda_scheduler = None,
        efficiency_lambda_scheduler = None,
        ponder_weight: float = 0.01,
        mixed_gate_loss: bool = False,
        tag: str = "MTPCrossEntropyLossTemporalDiscountingPonder"
    ):
        """
        Args:
            target_key: Key to retrieve targets from the batch.
            prediction_key: Key to retrieve the MAIN head logits.
            mtp_prediction_key: Key to retrieve the list of MTP head logits.
            mtp_lambda: Weighting factor for the MTP auxiliary loss. 
                        Paper suggests 1.0 or similar. This is the initial value
                        if mtp_lambda_scheduler is provided.
            discount_factor: Temporal discount factor for future predictions.
            mtp_lambda_scheduler: Optional scheduler for dynamically adjusting mtp_lambda.
                                   If provided, uses scheduler.mtp_lambda instead of self.mtp_lambda.
            perform_gradient_projection: If True, returns detailed losses to allow gradient projection.
            tag: Tag for logging.
        """
        super().__init__(tag)
        self.target_key = target_key
        self.prediction_key = prediction_key
        self.mtp_prediction_key = mtp_prediction_key
        self.mtp_lambda = mtp_lambda
        self.mixed_gate_loss = mixed_gate_loss
        self.discount_factor = discount_factor
        self.mtp_lambda_scheduler = mtp_lambda_scheduler
        self.efficiency_lambda_scheduler = efficiency_lambda_scheduler
        self.ponder_weight = ponder_weight

        
        # Mean over the tokens in the local-batch
        self.loss_fun = CrossEntropyLoss(reduction="mean")

    @overload
    def __call__(self, forward_batch: InferenceResultBatch) -> torch.Tensor:
        ...

    @overload
    def __call__(self, outputs: torch.Tensor, mtp_outputs: List[torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
        ...

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        labels, _, mtp_logits_list, ponder_regularization_loss, gates, pn_tensor = self._parse_arguments(args, kwargs)

        # Move labels to correct device
        labels = labels.to(mtp_logits_list[0].device).long()
        shift_logits = mtp_logits_list[0].contiguous()
        shift_labels = labels.contiguous().long()
        
        # --- 1. Main Head Loss (Next Token Prediction) ---
        # If input is x_1...x_t, labels should be x_2...x_{t+1}
        
        # regular next-token prediction loss
        # based on the first iteration logits
        next_token_loss = self.loss_fun(
            shift_logits.view(-1, shift_logits.size(-1)), 
            shift_labels.view(-1)
        )

        # --- 2. MTP Heads Loss ---
        # if mtp_logits_list:
        mtp_loss_sum = 0.0
        mtp_component_losses = []
        
        # Use scheduled mtp_lambda if scheduler is provided, otherwise use the fixed value
        current_mtp_lambda = (
            self.mtp_lambda_scheduler.mtp_lambda 
            if self.mtp_lambda_scheduler is not None 
            else self.mtp_lambda
        )

        current_ponder_weight = (
            self.efficiency_lambda_scheduler.mtp_lambda 
            if self.efficiency_lambda_scheduler is not None
            else self.ponder_weight
        )

        for i, mtp_logits in enumerate(mtp_logits_list[1:]):
            # Aligned with IterAligned convention:
            # i=0 -> r1 -> x_{t+1} (shift=0, same NTP target)
            # i=1 -> r2 -> x_{t+2} (shift=1)
            # i=K-1 -> rK -> x_{t+K} (shift=K-1)
            shift = i
            
            mtp_logits = mtp_logits.contiguous()
            if shift == 0:
                slice_logits = mtp_logits
                slice_labels = labels.contiguous()
            else:
                slice_logits = mtp_logits[:, :-shift, :].contiguous()
                slice_labels = labels[:, shift:].contiguous()
            
            if slice_labels.size(1) > 0:
                current_mtp_loss = self.loss_fun(
                    slice_logits.view(-1, slice_logits.size(-1)),
                    slice_labels.view(-1)
                )
                # gates shape: iterations x batch_size x seq_len x dim
                weighted_loss = current_mtp_loss * (self.discount_factor ** shift) 
                mtp_loss_sum += weighted_loss
    
        
        
        # Combine losses
        if len(mtp_logits_list) == 1:
            mtp_loss_avg = 0.0
        else:
            mtp_loss_avg = mtp_loss_sum / (len(mtp_logits_list) - 1)
        mtp_term = current_mtp_lambda * mtp_loss_avg
        ponder_term = current_ponder_weight * ponder_regularization_loss
        total_loss = next_token_loss + mtp_term + ponder_term
        
            
        return total_loss, next_token_loss, mtp_term, ponder_term
    
    def _parse_arguments(
        self,
        args: list,
        kwargs: dict,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor], torch.Tensor]:
        
        if len(args) == 1 and isinstance(args[0], InferenceResultBatch):
            forward_batch = args[0]
            labels = forward_batch.get_targets(self.target_key)
            lm_logits = forward_batch.get_predictions(self.prediction_key)
        elif "forward_batch" in kwargs and isinstance(kwargs["forward_batch"], InferenceResultBatch):
            forward_batch = kwargs["forward_batch"]
            labels = forward_batch.get_targets(self.target_key)
            lm_logits = forward_batch.get_predictions(self.prediction_key)
        elif len(args) == 2 and all(isinstance(arg, torch.Tensor) for arg in args):
            lm_logits, labels = args
        elif (
            "outputs" in kwargs
            and "targets" in kwargs
            and isinstance(kwargs["outputs"], torch.Tensor)
            and isinstance(kwargs["targets"], torch.Tensor)
        ):
            lm_logits = kwargs["outputs"]
            labels = kwargs["targets"]
        elif (
            len(args) == 1
            and "targets" in kwargs
            and isinstance(args[0], torch.Tensor)
            and isinstance(kwargs["targets"], torch.Tensor)
        ):
            lm_logits = args[0]
            labels = kwargs["targets"]
        else:
            raise TypeError("Invalid arguments for CLMCrossEntropyLoss.__call__")
        
        # Extract MTP logits list
        mtp_logits_list = lm_logits[self.mtp_prediction_key]
        ponder_regularization_loss = lm_logits["ponder_regularization_loss"]
        # gates = lm_logits["gates"]
        gates = lm_logits["gates_normalized"]
        pn_tensor = lm_logits.get("pn_tensor", None)  # Optional tensor for mixed gate loss
        return labels, lm_logits, mtp_logits_list, ponder_regularization_loss, gates, pn_tensor


class MTPCrossEntropyLossIterAligned(Loss):
    """Loss for the ATT_CROSS_EMBD aggregation mode.

    Expected mtp_logits_list layout (K recurrence iterations):
        [0]  combined_output logits  -> x_{t+1}  (main CE, no shift)
        [1]  r1 logits               -> x_{t+1}  (auxiliary CE, no shift; aligns r1 to t+1)
        [2]  r2 logits               -> x_{t+2}  (discounted CE, shift=1)
        ...
        [K]  rK logits               -> x_{t+K}  (discounted CE, shift=K-1)

    All auxiliary/MTP heads are weighted by mtp_lambda * discount_factor^shift.
    """

    def __init__(
        self,
        target_key: str,
        prediction_key: str,
        mtp_prediction_key: str = "mtp_logits",
        mtp_lambda: float = 1.0,
        discount_factor: float = 0.9,
        mtp_lambda_scheduler=None,
        efficiency_lambda_scheduler=None,
        ponder_weight: float = 0.01,
        align_first_head: bool = True,
        tag: str = "MTPCrossEntropyLossIterAligned",
    ):
        super().__init__(tag)
        self.target_key = target_key
        self.prediction_key = prediction_key
        self.mtp_prediction_key = mtp_prediction_key
        self.mtp_lambda = mtp_lambda
        self.discount_factor = discount_factor
        self.mtp_lambda_scheduler = mtp_lambda_scheduler
        self.efficiency_lambda_scheduler = efficiency_lambda_scheduler
        self.ponder_weight = ponder_weight
        self.align_first_head = align_first_head
        self.loss_fun = CrossEntropyLoss(reduction="mean")

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        labels, _, mtp_logits_list, ponder_regularization_loss, gates, pn_tensor = self._parse_arguments(args, kwargs)

        labels = labels.to(mtp_logits_list[0].device).long()

        # --- 1. Main head: combined_output -> x_{t+1} ---
        main_loss = self.loss_fun(
            mtp_logits_list[0].contiguous().view(-1, mtp_logits_list[0].size(-1)),
            labels.contiguous().view(-1),
        )

        current_mtp_lambda = (
            self.mtp_lambda_scheduler.mtp_lambda
            if self.mtp_lambda_scheduler is not None
            else self.mtp_lambda
        )
        current_ponder_weight = (
            self.efficiency_lambda_scheduler.mtp_lambda
            if self.efficiency_lambda_scheduler is not None
            else self.ponder_weight
        )

        # --- 2. Auxiliary + MTP heads ---
        # index 1 -> r1 -> x_{t+1} (shift=0)
        # index 2 -> r2 -> x_{t+2} (shift=1)
        # index i -> ri -> x_{t+i} (shift=i-1)
        mtp_loss_sum = 0.0
        cnt = 0
        if self.align_first_head:
            begin_idx = 1  # Start from index 1, which aligns with t+1
        else:
            begin_idx = 2  # Start from index 2, which aligns with t+2 (first head is treated as main head without shift)
        for i, mtp_logits in enumerate(mtp_logits_list[begin_idx:], start=begin_idx-1):
            shift = i  # i=0: r1->t+1, i=1: r2->t+2, ...
            mtp_logits = mtp_logits.contiguous()

            if shift == 0:
                slice_logits = mtp_logits
                slice_labels = labels.contiguous()
            else:
                slice_logits = mtp_logits[:, :-shift, :].contiguous()
                slice_labels = labels[:, shift:].contiguous()

            if slice_labels.size(1) > 0:
                current_mtp_loss = self.loss_fun(
                    slice_logits.view(-1, slice_logits.size(-1)),
                    slice_labels.view(-1),
                )
                mtp_loss_sum += current_mtp_loss * (self.discount_factor ** shift)
                cnt += 1

        num_aux_heads = len(mtp_logits_list) - 1 # Exclude combined_output head
        mtp_loss_avg = mtp_loss_sum / cnt if cnt > 0 else 0.0
        mtp_term = current_mtp_lambda * mtp_loss_avg
        ponder_term = current_ponder_weight * ponder_regularization_loss
        total_loss = main_loss + mtp_term + ponder_term

        return total_loss, main_loss, mtp_term, ponder_term

    def _parse_arguments(self, args, kwargs):
        if len(args) == 1 and isinstance(args[0], InferenceResultBatch):
            forward_batch = args[0]
            labels = forward_batch.get_targets(self.target_key)
            lm_logits = forward_batch.get_predictions(self.prediction_key)
        elif "forward_batch" in kwargs and isinstance(kwargs["forward_batch"], InferenceResultBatch):
            forward_batch = kwargs["forward_batch"]
            labels = forward_batch.get_targets(self.target_key)
            lm_logits = forward_batch.get_predictions(self.prediction_key)
        else:
            raise TypeError("Invalid arguments for MTPCrossEntropyLossIterAligned.__call__")

        mtp_logits_list = lm_logits[self.mtp_prediction_key]
        ponder_regularization_loss = lm_logits["ponder_regularization_loss"]
        gates = lm_logits["gates_normalized"]
        pn_tensor = lm_logits.get("pn_tensor", None)
        return labels, lm_logits, mtp_logits_list, ponder_regularization_loss, gates, pn_tensor
    
class MTPCrossEntropyLossIterHiddenStateAligned(Loss):
    """Loss for the ATT_CROSS_EMBD aggregation mode.

    Expected mtp_logits_list layout (K recurrence iterations):
        [0]  combined_output logits  -> x_{t+1}  (main CE, no shift)
        [1]  r1 logits               -> x_{t+1}  (auxiliary CE, no shift; aligns r1 to t+1)
        [2]  r2 logits               -> x_{t+2}  (discounted CE, shift=1)
        ...
        [K]  rK logits               -> x_{t+K}  (discounted CE, shift=K-1)

    All auxiliary/MTP heads are weighted by mtp_lambda * discount_factor^shift.

    ``alignment_schedule`` controls which future token the *hidden-state alignment* term
    pulls each iteration towards. It does not affect the CE terms above:
        "shifted"    -> iteration r aligns to x_{t+r+1}   (the paper's default)
        "next_token" -> every supervised iteration aligns to x_{t+1}
        "permuted"   -> the "shifted" offsets, reshuffled across iterations each batch
    """

    ALIGNMENT_SCHEDULES = ("shifted", "next_token", "permuted")

    def __init__(
        self,
        target_key: str,
        prediction_key: str,
        mtp_prediction_key: str = "mtp_logits",
        mtp_lambda: float = 1.0,
        discount_factor: float = 0.9,
        mtp_lambda_scheduler=None,
        efficiency_lambda_scheduler=None,
        ponder_weight: float = 0.01,
        align_first_head: bool = True,
        alignment_type: str = "cosine",  # or "mse",
        hidden_state_alignment_weight: float = 0.1,  # weight for the hidden state alignment loss
        alignment_schedule: str = "shifted",  # "shifted" | "next_token" | "permuted" — which future token each iteration is aligned to
        alignment_permutation_seed: int = 42,  # RNG seed for alignment_schedule="permuted"
        detach_lm_head_for_mtp: bool = False,  # DEPRECATED: detaching is now handled in the model's forward pass. Kept for config backward compatibility; this flag is ignored.
        aux_mtp_weight: float = 0.0,  # published-MTP baseline term (DeepSeek-MTP / TOP, model aux_mtp_type); when active, the 3rd returned element is this raw aux loss instead of mtp_only_loss
        aux_top_window: int = 4096,  # TOP window size W (aux_mtp_type="top" only)
        tag: str = "MTPCrossEntropyLossIterHiddenStateAligned",
    ):
        """Note: detach_lm_head_for_mtp is deprecated here. When lm_head/lm_head_norm
        should be shielded from MTP gradients, set detach_lm_head_for_mtp=True on the
        *model* (GPT2LLM). The model's forward pass now produces mtp_logits with the
        correct gradient properties, so the loss function simply uses them directly.
        """
        super().__init__(tag)
        self.target_key = target_key
        self.prediction_key = prediction_key
        self.mtp_prediction_key = mtp_prediction_key
        self.mtp_lambda = mtp_lambda
        self.discount_factor = discount_factor
        self.mtp_lambda_scheduler = mtp_lambda_scheduler
        self.efficiency_lambda_scheduler = efficiency_lambda_scheduler
        self.ponder_weight = ponder_weight
        self.align_first_head = align_first_head
        self.alignment_type = alignment_type
        self.hidden_state_alignment_weight = hidden_state_alignment_weight
        if alignment_schedule not in self.ALIGNMENT_SCHEDULES:
            raise ValueError(
                f"alignment_schedule must be one of {sorted(self.ALIGNMENT_SCHEDULES)}, got {alignment_schedule!r}"
            )
        self.alignment_schedule = alignment_schedule
        # CPU generator, seeded identically on every rank. Every rank calls the loss the
        # same number of times per step, so the drawn permutation stays in sync across the
        # data-parallel group without needing a broadcast.
        self.alignment_permutation_seed = alignment_permutation_seed
        self._alignment_generator = torch.Generator().manual_seed(alignment_permutation_seed)
        # detach_lm_head_for_mtp is accepted for backward compat but ignored;
        # detaching is now done in the model's forward pass.
        self.loss_fun = CrossEntropyLoss(reduction="mean")
        self.aux_mtp_weight = aux_mtp_weight
        self.aux_top_window = aux_top_window

    def _resolve_alignment_shifts(self, num_iterations: int, begin_idx: int) -> list[int]:
        """Label shift applied to each supervised iteration, ordered from ``begin_idx``.

        A shift of s means the iteration is pulled towards the embedding of x_{t+s+1},
        since ``labels`` is already shifted by one.

        - "shifted":    [begin_idx, begin_idx+1, ..., num_iterations-1] — the identity
          mapping used by the paper's main runs.
        - "next_token": all zeros, so every supervised iteration targets x_{t+1}. Isolates
          whether the gain comes from intermediate supervision per se rather than from the
          multi-token horizon.
        - "permuted":   the "shifted" offsets reshuffled, redrawn on every call. Each
          horizon is still supervised exactly once per batch; only the iteration->horizon
          assignment is scrambled. Isolates whether the monotone horizon ordering matters.
        """
        canonical = list(range(begin_idx, num_iterations))
        if self.alignment_schedule == "shifted":
            return canonical
        if self.alignment_schedule == "next_token":
            return [0] * len(canonical)
        # "permuted"
        if len(canonical) < 2:
            return canonical
        perm = torch.randperm(len(canonical), generator=self._alignment_generator).tolist()
        return [canonical[i] for i in perm]

    def _compute_alignment_loss(
        self,
        recurrence_hidden_states: list[torch.Tensor],  # [r1, r2, ...], each [B, S, D] — pre-LM-head hidden states
        labels: torch.Tensor,                          # [B, S] token ids
        alignment_weight_source: nn.Module,            # nn.Linear (LM head) or nn.Embedding (input embd); alignment targets come from .weight
    ) -> torch.Tensor:
        """
        For iteration r, the hidden state at position i should be close
        to the embedding of the token it's predicting: x_{i+r+1}.

        Since labels are already shifted (labels[i] = x_{i+1}), we need:
          - r=0: targets = labels[:, 0:]   (predict x_{t+1})
          - r=1: targets = labels[:, 1:]   (predict x_{t+2})
          - r=2: targets = labels[:, 2:]   (predict x_{t+3})

        ``alignment_schedule`` remaps which shift each iteration gets; see the class
        docstring and :meth:`_resolve_alignment_shifts`.
        """
        total_alignment_loss = 0.0
        count = 0

        if self.align_first_head:
            begin_idx = 0  # Start from index 0, which aligns with t+1
        else:
            begin_idx = 1  # Start from index 1, which aligns with t+2 (first head is treated as main head without shift)

        shifts = self._resolve_alignment_shifts(len(recurrence_hidden_states), begin_idx)
        for r, hidden in enumerate(recurrence_hidden_states[begin_idx:], start=begin_idx):
            # hidden: [B, S, D]
            shift = shifts[r - begin_idx]
            # For iteration r, target token at position i is labels[:, i+shift]
            if shift >= labels.size(1):
                continue

            target_ids = labels[:, shift:]              # [B, S - shift]
            valid_len = target_ids.size(1)
            hidden_trimmed = hidden[:, :valid_len]  # [B, S - shift, D]
            with torch.no_grad():
                weight = alignment_weight_source.weight
                if hasattr(weight, "full_tensor"):
                    weight = weight.full_tensor()  # gather sharded DTensor to a plain tensor
                target_embd = F.embedding(target_ids, weight).to(hidden_trimmed.dtype)  # [B, S - shift, D]


            if self.alignment_type == "cosine":
                # Cosine similarity: measures directional alignment
                # This is better than MSE because the LM head learns its
                # own scale — we only care that the hidden state POINTS
                # toward the right token's embedding, not that it has
                # the same magnitude.
                sim = F.cosine_similarity(hidden_trimmed, target_embd, dim=-1)  # [B, S-shift]
                loss_r = (1.0 - sim).mean() # range [0, 2], lower is better
            else:
                # Normalized MSE
                hidden_norm = F.normalize(hidden_trimmed, dim=-1)
                target_norm = F.normalize(target_embd, dim=-1)
                loss_r = F.mse_loss(hidden_norm, target_norm)

            total_alignment_loss += loss_r
            count += 1

        return total_alignment_loss / count if count > 0 else torch.tensor(0.0)

    def __call__(self, *args, **kwargs) -> torch.Tensor:
        labels, model_outputs, mtp_logits_list, ponder_regularization_loss, gates, pn_tensor, alignment_weight_source, recurrence_outputs = self._parse_arguments(args, kwargs)

        labels = labels.to(mtp_logits_list[0].device).long()

        # --- 1. Main head: combined_output -> x_{t+1} ---
        main_loss = self.loss_fun(
            mtp_logits_list[0].contiguous().view(-1, mtp_logits_list[0].size(-1)),
            labels.contiguous().view(-1),
        )

        current_mtp_lambda = (
            self.mtp_lambda_scheduler.mtp_lambda
            if self.mtp_lambda_scheduler is not None
            else self.mtp_lambda
        )
        current_ponder_weight = (
            self.efficiency_lambda_scheduler.mtp_lambda
            if self.efficiency_lambda_scheduler is not None
            else self.ponder_weight
        )

        # --- 2. Build per-iteration logits for auxiliary MTP CE loss ---
        # The model's forward pass already handles detaching lm_head/lm_head_norm
        # when detach_lm_head_for_mtp=True on the model. The pre-computed logits
        # in mtp_logits_list have the correct gradient properties.
        aux_logits_list = [mtp_logits_list[r] for r in range(1, len(mtp_logits_list))]

        # --- 3. Auxiliary + MTP heads CE loss ---
        # index 1 -> r1 -> x_{t+1} (shift=0)
        # index 2 -> r2 -> x_{t+2} (shift=1)
        # index i -> ri -> x_{t+i} (shift=i-1)
        mtp_loss_sum = 0.0
        ntp_mtp_loss = 0.0
        cnt = 0
        if self.align_first_head:
            begin_idx = 1  # Start from index 1, which aligns with t+1
        else:
            begin_idx = 2  # Start from index 2, which aligns with t+2 (first head is treated as main head without shift)
        for i, mtp_logits in enumerate(mtp_logits_list[begin_idx:], start=begin_idx-1):
            shift = i  # i=0: r1->t+1, i=1: r2->t+2, ...
            mtp_logits = aux_logits_list[i].contiguous()

            if shift == 0:
                slice_logits = mtp_logits
                slice_labels = labels.contiguous()
            else:
                slice_logits = mtp_logits[:, :-shift, :].contiguous()
                slice_labels = labels[:, shift:].contiguous()

            if slice_labels.size(1) > 0:
                current_mtp_loss = self.loss_fun(
                    slice_logits.view(-1, slice_logits.size(-1)),
                    slice_labels.view(-1),
                )
                mtp_loss_sum += current_mtp_loss * (self.discount_factor ** shift)
                cnt += 1
                if self.align_first_head and shift == 0:
                    ntp_mtp_loss = current_mtp_loss  # discount^0 = 1

        # --- 4. Alignment loss ---
        alignment_loss = self._compute_alignment_loss(
            recurrence_outputs, 
            labels, 
            alignment_weight_source
        )
        alignment_term = self.hidden_state_alignment_weight * alignment_loss
    
        mtp_loss_avg = mtp_loss_sum / cnt if cnt > 0 else 0.0
        mtp_term = current_mtp_lambda * mtp_loss_avg
        ponder_term = current_ponder_weight * ponder_regularization_loss
        total_loss = main_loss + mtp_term + ponder_term + alignment_term


        # Average CE over the heads that predict beyond t+1. `ntp_mtp_loss` is only populated
        # when align_first_head=True puts the t+1 head inside the sum, so the divisor has to
        # track whether a head was actually subtracted -- with align_first_head=False the t+1
        # head never enters the loop and all `cnt` heads are genuine MTP heads. Reading
        # mtp_loss_sum directly also avoids the 0/0 that mtp_term/current_mtp_lambda yields
        # whenever mtp_lambda is 0.
        num_mtp_heads = cnt - 1 if self.align_first_head else cnt
        mtp_only_loss = (mtp_loss_sum - ntp_mtp_loss) / num_mtp_heads if num_mtp_heads > 0 else 0.0
        raw_ponder = ponder_term / current_ponder_weight if current_ponder_weight != 0.0 else ponder_regularization_loss
        raw_alignment = alignment_term / self.hidden_state_alignment_weight if self.hidden_state_alignment_weight != 0.0 else alignment_loss

        # Published-MTP baseline (DeepSeek-MTP / TOP) on the final representation.
        aux_loss = compute_aux_mtp_loss(model_outputs, labels, self.loss_fun, self.aux_top_window)
        _check_aux_mtp_consistency(aux_loss, self.aux_mtp_weight, self.tag)
        if aux_loss is not None:
            total_loss = total_loss + self.aux_mtp_weight * aux_loss
            return total_loss, main_loss, aux_loss, raw_ponder, raw_alignment
        return total_loss, main_loss, mtp_only_loss, raw_ponder, raw_alignment

    def _parse_arguments(self, args, kwargs):
        if len(args) == 1 and isinstance(args[0], InferenceResultBatch):
            forward_batch = args[0]
            labels = forward_batch.get_targets(self.target_key)
            lm_logits = forward_batch.get_predictions(self.prediction_key)
        elif "forward_batch" in kwargs and isinstance(kwargs["forward_batch"], InferenceResultBatch):
            forward_batch = kwargs["forward_batch"]
            labels = forward_batch.get_targets(self.target_key)
            lm_logits = forward_batch.get_predictions(self.prediction_key)
        else:
            raise TypeError("Invalid arguments for MTPCrossEntropyLossIterHiddenStateAligned.__call__")

        mtp_logits_list = lm_logits[self.mtp_prediction_key]
        ponder_regularization_loss = lm_logits["ponder_regularization_loss"]
        gates = lm_logits["gates_normalized"]
        pn_tensor = lm_logits.get("pn_tensor", None)
        token_embedding_table = lm_logits.get("wte_weight", None)  # Input embeddings (fallback)
        lm_head_module = lm_logits.get("lm_head_weight", None)  # LM head (preferred for alignment)
        # Prefer LM head weights for alignment: aligns hidden states with W_lm,
        # the same space the CE loss optimises against.  Falls back to W_e if
        # the model doesn't expose the LM head (e.g. weight-tying makes them equal).
        alignment_weight_source = lm_head_module if lm_head_module is not None else token_embedding_table
        recurrence_outputs = lm_logits.get("each_recurrence_hidden_states", None)  # List of hidden states for each recurrence iteration

        return labels, lm_logits, mtp_logits_list, ponder_regularization_loss, gates, pn_tensor, alignment_weight_source, recurrence_outputs