#!/usr/bin/env python

from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig


@PreTrainedConfig.register_subclass("pah_act")
@dataclass
class PAHACTConfig(ACTConfig):
    """Configuration for Progress- and Ambiguity-aware History ACT.

    PAH-ACT keeps ACT's ten-action prediction/execution contract fixed and adds
    sparse history only for estimating a latent ordinal task stage. Stage labels
    are auxiliary training targets; they are never required during deployment.
    """

    chunk_size: int = 10
    n_action_steps: int = 10
    enforce_fixed_10_step_contract: bool = True

    history_observation_steps: int = 3
    history_stride: int = 10
    history_action_steps: int = 20

    progress_num_stages: int = 8
    progress_hidden_dim: int = 256
    progress_gru_layers: int = 1
    # Ablations retain history and current-stage supervision, changing only the
    # recursive prior or the initialization of the still-learnable transition.
    progress_use_recursive_prior: bool = True
    progress_transition_init: str = "ordered"
    progress_prior_weight: float = 0.5
    progress_teacher_prior_dropout: float = 0.25
    progress_teacher_prior_noise: float = 0.05
    progress_label_smoothing: float = 0.02
    progress_stage_loss_weight: float = 0.2
    progress_ordinal_loss_weight: float = 0.05
    progress_fraction_loss_weight: float = 0.05
    progress_transition_loss_weight: float = 0.05

    history_dropout: float = 0.1
    history_observation_scale: float = 1.0
    history_action_scale: float = 1.0
    progress_token_scale: float = 1.0
    progress_decoder_seed_scale: float = 1.0
    progress_query_film_scale: float = 0.5
    stage_expert_scale: float = 1.0
    stage_residual_regularization_weight: float = 0.001

    ambiguity_signature_loss_weight: float = 0.05
    ambiguity_contrast_loss_weight: float = 0.05
    ambiguity_memory_bank_size: int = 1024
    ambiguity_temperature: float = 0.1
    ambiguity_observation_similarity_threshold: float = 0.75
    ambiguity_action_similarity_threshold: float = 0.85

    history_action_dropout: float = 0.1
    history_action_noise_std: float = 0.01
    new_module_lr_multiplier: float = 5.0

    stage_annotation_path: str | None = None
    auto_stage_confidence: float = 0.5

    def __post_init__(self) -> None:
        super().__post_init__()

        if self.enforce_fixed_10_step_contract and (self.chunk_size != 10 or self.n_action_steps != 10):
            raise ValueError(
                "PAH-ACT fixes both `chunk_size` and `n_action_steps` to 10 "
                "for its canonical training/deployment contract. Set "
                "`enforce_fixed_10_step_contract=False` only for an explicitly "
                "matched external benchmark contract."
            )
        if self.history_observation_steps < 2:
            raise ValueError(
                "`history_observation_steps` must include at least one past and one current step."
            )
        if self.history_stride <= 0 or self.history_action_steps <= 0:
            raise ValueError("History stride and action-history length must be positive.")
        expected_action_history = (self.history_observation_steps - 1) * self.history_stride
        if self.history_action_steps != expected_action_history:
            raise ValueError(
                "`history_action_steps` must equal "
                "(history_observation_steps - 1) * history_stride; "
                f"expected {expected_action_history}, got {self.history_action_steps}."
            )
        if self.progress_num_stages < 2:
            raise ValueError("`progress_num_stages` must be at least 2.")
        if self.progress_hidden_dim <= 0 or self.progress_gru_layers <= 0:
            raise ValueError("Progress hidden size and GRU layer count must be positive.")
        if self.progress_transition_init not in {"ordered", "uniform"}:
            raise ValueError("`progress_transition_init` must be 'ordered' or 'uniform'.")
        if not 0.0 <= self.progress_label_smoothing < 1.0:
            raise ValueError("`progress_label_smoothing` must be in [0, 1).")
        if self.ambiguity_temperature <= 0:
            raise ValueError("`ambiguity_temperature` must be positive.")
        if self.ambiguity_memory_bank_size < 0:
            raise ValueError("`ambiguity_memory_bank_size` must be non-negative.")
        if self.new_module_lr_multiplier <= 0:
            raise ValueError("`new_module_lr_multiplier` must be positive.")

        unit_interval_fields = {
            "progress_prior_weight": self.progress_prior_weight,
            "progress_teacher_prior_dropout": self.progress_teacher_prior_dropout,
            "progress_teacher_prior_noise": self.progress_teacher_prior_noise,
            "history_dropout": self.history_dropout,
            "ambiguity_observation_similarity_threshold": (self.ambiguity_observation_similarity_threshold),
            "ambiguity_action_similarity_threshold": self.ambiguity_action_similarity_threshold,
            "history_action_dropout": self.history_action_dropout,
            "auto_stage_confidence": self.auto_stage_confidence,
        }
        for name, value in unit_interval_fields.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"`{name}` must be in [0, 1].")

        nonnegative_fields = {
            "progress_stage_loss_weight": self.progress_stage_loss_weight,
            "progress_ordinal_loss_weight": self.progress_ordinal_loss_weight,
            "progress_fraction_loss_weight": self.progress_fraction_loss_weight,
            "progress_transition_loss_weight": self.progress_transition_loss_weight,
            "history_observation_scale": self.history_observation_scale,
            "history_action_scale": self.history_action_scale,
            "progress_token_scale": self.progress_token_scale,
            "progress_decoder_seed_scale": self.progress_decoder_seed_scale,
            "progress_query_film_scale": self.progress_query_film_scale,
            "stage_expert_scale": self.stage_expert_scale,
            "stage_residual_regularization_weight": self.stage_residual_regularization_weight,
            "ambiguity_signature_loss_weight": self.ambiguity_signature_loss_weight,
            "ambiguity_contrast_loss_weight": self.ambiguity_contrast_loss_weight,
            "history_action_noise_std": self.history_action_noise_std,
        }
        for name, value in nonnegative_fields.items():
            if value < 0:
                raise ValueError(f"`{name}` must be non-negative.")

    @property
    def observation_delta_indices(self) -> list[int]:
        oldest = -(self.history_observation_steps - 1) * self.history_stride
        return list(range(oldest, 1, self.history_stride))

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(-self.history_action_steps, self.chunk_size))
