#!/usr/bin/env python
"""Progress- and Ambiguity-aware History Action Chunking Transformer."""

from __future__ import annotations

import logging
from collections import deque
from pathlib import Path
from typing import Any

import einops
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from lerobot.policies.act.modeling_act import ACT, ACTTemporalEnsembler
from lerobot.policies.pah_act.configuration_pah_act import PAHACTConfig
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE

HISTORY_ACTION = "pah_history_action"
HISTORY_ACTION_IS_PAD = "pah_history_action_is_pad"
PREVIOUS_PROGRESS_STAGE = "pah_previous_progress_stage"
PRIOR_STAGE_BELIEF = "pah_prior_stage_belief"
PROGRESS_STAGE = "pah_progress_stage"
PROGRESS_FRACTION = "pah_progress_fraction"
PROGRESS_CONFIDENCE = "pah_progress_confidence"
PROGRESS_SOURCE = "pah_progress_source"

LOGGER = logging.getLogger(__name__)


class HistoryGRU(nn.Module):
    """Small GRUCell stack whose parameters remain safe to serialize on CUDA."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.hidden_size = hidden_size
        self.cells = nn.ModuleList(
            [
                nn.GRUCell(input_size if layer == 0 else hidden_size, hidden_size)
                for layer in range(num_layers)
            ]
        )
        self.dropout = dropout

    def forward(self, sequence: Tensor, hidden: Tensor) -> tuple[Tensor, Tensor]:
        if sequence.ndim != 3 or hidden.ndim != 3:
            raise ValueError("HistoryGRU expects sequence (B,T,D) and hidden state (L,B,H).")
        if hidden.shape[0] != len(self.cells) or hidden.shape[-1] != self.hidden_size:
            raise ValueError("HistoryGRU received a hidden state with an incompatible shape.")

        layer_hidden = list(hidden.unbind(dim=0))
        outputs: list[Tensor] = []
        for timestep in range(sequence.shape[1]):
            layer_input = sequence[:, timestep]
            next_hidden: list[Tensor] = []
            for layer, cell in enumerate(self.cells):
                updated = cell(layer_input, layer_hidden[layer])
                next_hidden.append(updated)
                layer_input = updated
                if layer + 1 < len(self.cells) and self.dropout > 0:
                    layer_input = F.dropout(layer_input, p=self.dropout, training=self.training)
            layer_hidden = next_hidden
            outputs.append(layer_input)
        return torch.stack(outputs, dim=1), torch.stack(layer_hidden, dim=0)


class HistoryStageEstimator(nn.Module):
    """Estimate an ordinal stage belief from sparse observations and past actions."""

    def __init__(self, config: PAHACTConfig):
        super().__init__()
        self.config = config
        hidden_dim = config.progress_hidden_dim
        action_dim = config.action_feature.shape[0]

        self.observation_projection = nn.Sequential(
            nn.LayerNorm(config.dim_model),
            nn.Linear(config.dim_model, hidden_dim),
            nn.GELU(),
        )
        self.action_projection = nn.Sequential(
            nn.LayerNorm(action_dim),
            nn.Linear(action_dim, hidden_dim),
            nn.GELU(),
        )
        self.prior_projection = nn.Linear(config.progress_num_stages, hidden_dim)
        self.position_embedding = nn.Embedding(config.history_observation_steps, hidden_dim)
        self.missing_history_token = nn.Parameter(torch.zeros(hidden_dim))
        self.history_gru = HistoryGRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=config.progress_gru_layers,
            dropout=config.history_dropout if config.progress_gru_layers > 1 else 0.0,
        )
        self.stage_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, config.progress_num_stages),
        )
        self.fraction_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 1))

        if config.progress_transition_init == "uniform":
            transition_prior = torch.full(
                (config.progress_num_stages, config.progress_num_stages),
                1.0 / config.progress_num_stages,
            )
        else:
            transition_prior = self._initial_transition_prior(config.progress_num_stages)
        self.transition_logits = nn.Parameter(transition_prior.log())

    @staticmethod
    def _initial_transition_prior(num_stages: int) -> Tensor:
        source = torch.arange(num_stages)[:, None]
        destination = torch.arange(num_stages)[None, :]
        distance = (destination - source).abs().float()
        logits = -1.5 * distance
        logits = logits + 0.35 * (destination == source + 1)
        return logits.softmax(dim=-1)

    def forward(
        self,
        observation_history: Tensor,
        observation_is_pad: Tensor,
        action_history: Tensor,
        action_is_pad: Tensor,
        prior_belief: Tensor,
    ) -> dict[str, Tensor]:
        batch_size, num_observations, _ = observation_history.shape
        if num_observations != self.config.history_observation_steps:
            raise ValueError(
                "Observation history has the wrong length: "
                f"expected {self.config.history_observation_steps}, got {num_observations}."
            )

        observation_tokens = (
            self.observation_projection(observation_history) * self.config.history_observation_scale
        )
        action_tokens, action_group_is_pad = self._pool_action_groups(action_history, action_is_pad)
        action_tokens = action_tokens * self.config.history_action_scale

        tokens = observation_tokens.clone()
        tokens[:, :-1] = tokens[:, :-1] + action_tokens
        positions = self.position_embedding.weight.unsqueeze(0).to(tokens)
        tokens = tokens + positions

        past_is_missing = observation_is_pad[:, :-1] & action_group_is_pad
        missing_token = self.missing_history_token.to(tokens).view(1, 1, -1)
        tokens[:, :-1] = torch.where(past_is_missing.unsqueeze(-1), missing_token, tokens[:, :-1])

        if self.config.progress_use_recursive_prior:
            hidden = self.prior_projection(prior_belief)
        else:
            hidden = tokens.new_zeros(batch_size, self.config.progress_hidden_dim)
        hidden = hidden.unsqueeze(0).repeat(self.config.progress_gru_layers, 1, 1)
        valid_steps = torch.cat(
            [
                ~past_is_missing,
                torch.ones(batch_size, 1, dtype=torch.bool, device=tokens.device),
            ],
            dim=1,
        )
        for step in range(num_observations):
            _, candidate_hidden = self.history_gru(tokens[:, step : step + 1], hidden)
            update = valid_steps[:, step].view(1, batch_size, 1)
            hidden = torch.where(update, candidate_hidden, hidden)
        context = hidden[-1]

        evidence_logits = self.stage_head(context)
        transition = self.transition_logits.softmax(dim=-1)
        if self.config.progress_use_recursive_prior:
            predicted_belief = prior_belief @ transition
            posterior_logits = (
                evidence_logits + self.config.progress_prior_weight * predicted_belief.clamp_min(1e-6).log()
            )
        else:
            # Keep diagnostic shapes stable without introducing a prior path.
            predicted_belief = torch.full_like(evidence_logits, 1.0 / self.config.progress_num_stages)
            posterior_logits = evidence_logits
        belief = posterior_logits.softmax(dim=-1)
        fraction = self.fraction_head(context).squeeze(-1).sigmoid()

        return {
            "context": context,
            "evidence_logits": evidence_logits,
            "stage_logits": posterior_logits,
            "belief": belief,
            "transition": transition,
            "predicted_belief": predicted_belief,
            "fraction": fraction,
            "history_missing_fraction": past_is_missing.float().mean(dim=-1),
        }

    def _pool_action_groups(
        self,
        action_history: Tensor,
        action_is_pad: Tensor,
    ) -> tuple[Tensor, Tensor]:
        batch_size, num_actions, _ = action_history.shape
        if num_actions != self.config.history_action_steps:
            raise ValueError(
                f"Expected {self.config.history_action_steps} history actions, got {num_actions}."
            )

        num_groups = self.config.history_observation_steps - 1
        group_size = self.config.history_stride
        action_features = self.action_projection(action_history)
        action_features = action_features.view(batch_size, num_groups, group_size, -1)
        action_is_pad = action_is_pad.view(batch_size, num_groups, group_size)
        valid = (~action_is_pad).unsqueeze(-1).to(action_features)
        pooled = (action_features * valid).sum(dim=2)
        pooled = pooled / valid.sum(dim=2).clamp_min(1.0)
        group_is_pad = action_is_pad.all(dim=2)
        return pooled, group_is_pad


class PAHACT(ACT):
    """ACT decoder routed by a history-inferred ordinal stage distribution."""

    def __init__(self, config: PAHACTConfig):
        super().__init__(config)
        self.config = config
        self.stage_estimator = HistoryStageEstimator(config)

        self.stage_embedding = nn.Embedding(config.progress_num_stages, config.dim_model)
        self.context_projection = nn.Sequential(
            nn.LayerNorm(config.progress_hidden_dim),
            nn.Linear(config.progress_hidden_dim, config.dim_model),
            nn.GELU(),
        )
        self.progress_position_embedding = nn.Embedding(1, config.dim_model)
        self.decoder_seed_projection = nn.Sequential(
            nn.LayerNorm(config.dim_model),
            nn.Linear(config.dim_model, config.dim_model),
            nn.GELU(),
        )
        self.query_film = nn.Sequential(
            nn.LayerNorm(config.dim_model),
            nn.Linear(config.dim_model, config.dim_model * 2),
        )

        action_dim = config.action_feature.shape[0]
        self.stage_action_weight = nn.Parameter(
            torch.zeros(config.progress_num_stages, action_dim, config.dim_model)
        )
        self.stage_action_bias = nn.Parameter(torch.zeros(config.progress_num_stages, action_dim))
        self.action_signature_head = nn.Sequential(
            nn.LayerNorm(config.progress_hidden_dim),
            nn.Linear(config.progress_hidden_dim, config.chunk_size * action_dim),
        )
        self.last_progress_info: dict[str, Tensor] | None = None

    def forward(
        self,
        batch: dict[str, Tensor],
        prior_belief: Tensor | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | tuple[None, None], dict[str, Tensor]]:
        if self.config.use_vae and self.training:
            assert ACTION in batch, (
                "Actions must be provided when using the variational objective in training mode."
            )

        reference = _reference_tensor(batch)
        batch_size = reference.shape[0]
        current_state = _current_step(batch[OBS_STATE]) if self.config.robot_state_feature else None

        if self.config.use_vae and ACTION in batch and self.training:
            cls_embed = einops.repeat(self.vae_encoder_cls_embed.weight, "1 d -> b 1 d", b=batch_size)
            vae_inputs = [cls_embed]
            if current_state is not None:
                vae_inputs.append(self.vae_encoder_robot_state_input_proj(current_state).unsqueeze(1))
            vae_inputs.append(self.vae_encoder_action_input_proj(batch[ACTION]))
            vae_input = torch.cat(vae_inputs, dim=1)

            prefix_is_pad = torch.zeros(
                (batch_size, 2 if current_state is not None else 1),
                dtype=torch.bool,
                device=reference.device,
            )
            key_padding_mask = torch.cat([prefix_is_pad, batch["action_is_pad"]], dim=1)
            cls_token = self.vae_encoder(
                vae_input.permute(1, 0, 2),
                pos_embed=self.vae_encoder_pos_enc.clone().detach().permute(1, 0, 2),
                key_padding_mask=key_padding_mask,
            )[0]
            latent_parameters = self.vae_encoder_latent_output_proj(cls_token)
            mu = latent_parameters[:, : self.config.latent_dim]
            log_sigma_x2 = latent_parameters[:, self.config.latent_dim :]
            latent_sample = mu + log_sigma_x2.div(2).exp() * torch.randn_like(mu)
        else:
            mu = log_sigma_x2 = None
            latent_sample = torch.zeros(
                batch_size,
                self.config.latent_dim,
                dtype=torch.float32,
                device=reference.device,
            )

        (
            observation_history,
            observation_is_pad,
            current_encoder_tokens,
            current_encoder_positions,
        ) = self._encode_observations(batch)

        history_action = batch.get(HISTORY_ACTION)
        history_action_is_pad = batch.get(HISTORY_ACTION_IS_PAD)
        if history_action is None:
            history_action = reference.new_zeros(
                batch_size,
                self.config.history_action_steps,
                self.config.action_feature.shape[0],
            )
            history_action_is_pad = torch.ones(
                batch_size,
                self.config.history_action_steps,
                dtype=torch.bool,
                device=reference.device,
            )
        if history_action_is_pad is None:
            history_action_is_pad = torch.zeros(
                history_action.shape[:2], dtype=torch.bool, device=history_action.device
            )

        prior_belief = self._resolve_prior_belief(batch, prior_belief, reference)
        progress_info = self.stage_estimator(
            observation_history,
            observation_is_pad,
            history_action,
            history_action_is_pad,
            prior_belief,
        )

        stage_context = progress_info["belief"] @ self.stage_embedding.weight
        progress_context = self.context_projection(progress_info["context"]) + stage_context
        progress_info["progress_context"] = progress_context
        progress_info["current_observation_embedding"] = observation_history[:, -1]

        encoder_tokens = [self.encoder_latent_input_proj(latent_sample), *current_encoder_tokens]
        encoder_positions = list(self.encoder_1d_feature_pos_embed.weight.unsqueeze(1))
        encoder_positions.extend(current_encoder_positions)
        if self.config.progress_token_scale > 0:
            encoder_tokens.append(progress_context * self.config.progress_token_scale)
            encoder_positions.append(self.progress_position_embedding.weight)

        encoder_tokens_tensor = torch.stack(encoder_tokens, dim=0)
        encoder_positions_tensor = torch.stack(encoder_positions, dim=0)
        encoder_output = self.encoder(encoder_tokens_tensor, pos_embed=encoder_positions_tensor)

        decoder_seed = self.decoder_seed_projection(progress_context)
        decoder_input = (
            decoder_seed.unsqueeze(0).expand(self.config.chunk_size, -1, -1)
            * self.config.progress_decoder_seed_scale
        )

        base_query = self.decoder_pos_embed.weight.unsqueeze(1).expand(-1, batch_size, -1)
        query_scale, query_shift = self.query_film(progress_context).chunk(2, dim=-1)
        query_scale = query_scale.tanh().unsqueeze(0)
        query_shift = query_shift.tanh().unsqueeze(0)
        conditioned_query = (
            base_query * (1.0 + self.config.progress_query_film_scale * query_scale)
            + self.config.progress_query_film_scale * query_shift
        )

        decoder_output = self.decoder(
            decoder_input,
            encoder_output,
            encoder_pos_embed=encoder_positions_tensor,
            decoder_pos_embed=conditioned_query,
        ).transpose(0, 1)
        shared_actions = self.action_head(decoder_output)

        stage_residuals = torch.einsum(
            "bsd,kad->bska", decoder_output, self.stage_action_weight
        ) + self.stage_action_bias.view(1, 1, self.config.progress_num_stages, -1)
        routed_residual = torch.einsum("bska,bk->bsa", stage_residuals, progress_info["belief"])
        actions = shared_actions + self.config.stage_expert_scale * routed_residual

        progress_info["action_signature"] = self.action_signature_head(progress_info["context"])
        progress_info["query_delta_norm"] = (
            (conditioned_query - base_query).transpose(0, 1).norm(dim=-1).mean(dim=-1)
        )
        progress_info["stage_residual_norm"] = routed_residual.norm(dim=-1).mean(dim=-1)
        progress_info["prior_belief"] = prior_belief
        self.last_progress_info = {key: value.detach() for key, value in progress_info.items()}
        return actions, (mu, log_sigma_x2), progress_info

    def _encode_observations(
        self,
        batch: dict[str, Tensor],
    ) -> tuple[Tensor, Tensor, list[Tensor], list[Tensor]]:
        history_length = self.config.history_observation_steps
        evidence_by_modality: list[Tensor] = []
        current_tokens: list[Tensor] = []
        current_positions: list[Tensor] = []

        if self.config.robot_state_feature:
            state_sequence = _as_state_sequence(batch[OBS_STATE])
            state_features = self.encoder_robot_state_input_proj(state_sequence)
            evidence_by_modality.append(state_features)
            current_tokens.append(state_features[:, -1])

        if self.config.env_state_feature:
            env_sequence = _as_state_sequence(batch[OBS_ENV_STATE])
            env_features = self.encoder_env_state_input_proj(env_sequence)
            evidence_by_modality.append(env_features)
            current_tokens.append(env_features[:, -1])

        if self.config.image_features:
            for image in batch[OBS_IMAGES]:
                image_sequence = _as_image_sequence(image)
                batch_size, num_steps, channels, height, width = image_sequence.shape
                flattened = image_sequence.reshape(batch_size * num_steps, channels, height, width)
                camera_features = self.backbone(flattened)["feature_map"]
                camera_features = self.encoder_img_feat_input_proj(camera_features)
                _, feature_dim, feature_height, feature_width = camera_features.shape
                camera_features = camera_features.view(
                    batch_size,
                    num_steps,
                    feature_dim,
                    feature_height,
                    feature_width,
                )
                evidence_by_modality.append(camera_features.mean(dim=(-1, -2)))

                current_camera_features = camera_features[:, -1]
                camera_positions = self.encoder_cam_feat_pos_embed(current_camera_features).to(
                    dtype=current_camera_features.dtype
                )
                current_camera_features = einops.rearrange(current_camera_features, "b c h w -> (h w) b c")
                camera_positions = einops.rearrange(camera_positions, "b c h w -> (h w) b c")
                current_tokens.extend(list(current_camera_features))
                current_positions.extend(list(camera_positions))

        if not evidence_by_modality:
            raise ValueError("PAH-ACT requires at least one state, environment-state, or image observation.")

        aligned_modalities = [
            _left_pad_time(sequence, history_length)[0] for sequence in evidence_by_modality
        ]
        observation_history = torch.stack(aligned_modalities, dim=0).mean(dim=0)
        observation_is_pad = self._observation_padding(batch, observation_history)
        return observation_history, observation_is_pad, current_tokens, current_positions

    def _observation_padding(self, batch: dict[str, Tensor], observation_history: Tensor) -> Tensor:
        candidate_keys: list[str] = []
        if self.config.robot_state_feature:
            candidate_keys.append(f"{OBS_STATE}_is_pad")
        if self.config.env_state_feature:
            candidate_keys.append(f"{OBS_ENV_STATE}_is_pad")
        candidate_keys.extend(f"{key}_is_pad" for key in self.config.image_features)

        padding = next((batch[key] for key in candidate_keys if key in batch), None)
        if padding is None:
            return torch.zeros(
                observation_history.shape[:2],
                dtype=torch.bool,
                device=observation_history.device,
            )
        if padding.ndim == 1:
            padding = padding.unsqueeze(1)
        padding = padding.bool().to(observation_history.device)
        padded_values, left_padding = _left_pad_time(
            padding.unsqueeze(-1), self.config.history_observation_steps
        )
        return padded_values.squeeze(-1).bool() | left_padding

    def _resolve_prior_belief(
        self,
        batch: dict[str, Tensor],
        prior_belief: Tensor | None,
        reference: Tensor,
    ) -> Tensor:
        batch_size = reference.shape[0]
        if not self.config.progress_use_recursive_prior:
            # Ignore teacher labels, explicit priors and cached posteriors alike.
            return reference.new_full(
                (batch_size, self.config.progress_num_stages), 1.0 / self.config.progress_num_stages
            )
        if prior_belief is None:
            prior_belief = batch.get(PRIOR_STAGE_BELIEF)
        if prior_belief is None and PREVIOUS_PROGRESS_STAGE in batch:
            previous_stage = batch[PREVIOUS_PROGRESS_STAGE].long().view(-1)
            prior_belief = F.one_hot(
                previous_stage.clamp(0, self.config.progress_num_stages - 1),
                num_classes=self.config.progress_num_stages,
            ).to(reference)
            if self.training:
                uniform = torch.full_like(prior_belief, 1.0 / self.config.progress_num_stages)
                if self.config.progress_teacher_prior_noise > 0:
                    prior_belief = (
                        1.0 - self.config.progress_teacher_prior_noise
                    ) * prior_belief + self.config.progress_teacher_prior_noise * uniform
                if self.config.progress_teacher_prior_dropout > 0:
                    drop_prior = (
                        torch.rand(batch_size, 1, device=reference.device)
                        < self.config.progress_teacher_prior_dropout
                    )
                    prior_belief = torch.where(drop_prior, uniform, prior_belief)
        if prior_belief is None:
            prior_belief = reference.new_zeros(batch_size, self.config.progress_num_stages)
            prior_belief[:, 0] = 1.0
        if prior_belief.shape != (batch_size, self.config.progress_num_stages):
            raise ValueError(
                "`prior_stage_belief` must have shape "
                f"({batch_size}, {self.config.progress_num_stages}), got {tuple(prior_belief.shape)}."
            )
        prior_belief = prior_belief.to(device=reference.device, dtype=reference.dtype)
        return prior_belief / prior_belief.sum(dim=-1, keepdim=True).clamp_min(1e-6)


class PAHACTPolicy(PreTrainedPolicy):
    """LeRobot wrapper for Progress- and Ambiguity-aware History ACT."""

    config_class = PAHACTConfig
    name = "pah_act"

    def __init__(
        self,
        config: PAHACTConfig,
        dataset_meta: Any | None = None,
        **kwargs,
    ):
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.model = PAHACT(config)
        if config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler = ACTTemporalEnsembler(
                config.temporal_ensemble_coeff, config.chunk_size
            )

        lookup = _build_progress_lookup(config, dataset_meta)
        self.register_buffer("_progress_stage_lookup", lookup["stage"], persistent=False)
        self.register_buffer("_progress_fraction_lookup", lookup["fraction"], persistent=False)
        self.register_buffer("_progress_confidence_lookup", lookup["confidence"], persistent=False)
        self.register_buffer("_progress_source_lookup", lookup["source"], persistent=False)
        self.register_buffer("_episode_start_lookup", lookup["episode_start"], persistent=False)
        self.register_buffer(
            "_annotated_episode_lookup",
            lookup["annotated_episode"],
            persistent=False,
        )
        action_signature_dim = config.chunk_size * config.action_feature.shape[0]
        self.register_buffer(
            "_ambiguity_observation_bank",
            torch.empty(0, config.dim_model),
            persistent=False,
        )
        self.register_buffer(
            "_ambiguity_action_bank",
            torch.empty(0, action_signature_dim),
            persistent=False,
        )
        self.register_buffer(
            "_ambiguity_task_bank",
            torch.empty(0, dtype=torch.long),
            persistent=False,
        )
        self.reset()

    def get_optim_params(self) -> list[dict[str, Any]]:
        new_module_prefixes = (
            "model.stage_estimator",
            "model.stage_embedding",
            "model.context_projection",
            "model.decoder_seed_projection",
            "model.query_film",
            "model.stage_action_",
            "model.action_signature_head",
        )
        return [
            {
                "params": [
                    parameter
                    for name, parameter in self.named_parameters()
                    if not name.startswith("model.backbone")
                    and not name.startswith(new_module_prefixes)
                    and parameter.requires_grad
                ]
            },
            {
                "params": [
                    parameter
                    for name, parameter in self.named_parameters()
                    if name.startswith(new_module_prefixes) and parameter.requires_grad
                ],
                "lr": self.config.optimizer_lr * self.config.new_module_lr_multiplier,
            },
            {
                "params": [
                    parameter
                    for name, parameter in self.named_parameters()
                    if name.startswith("model.backbone") and parameter.requires_grad
                ],
                "lr": self.config.optimizer_lr_backbone,
            },
        ]

    def reset(self) -> None:
        if self.config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler.reset()
        else:
            self._action_queue: deque[Tensor] = deque([], maxlen=self.config.n_action_steps)
        self._observation_history: deque[dict[str, Tensor]] = deque(
            [], maxlen=(self.config.history_observation_steps - 1) * self.config.history_stride + 1
        )
        self._executed_action_history: deque[Tensor] = deque([], maxlen=self.config.history_action_steps)
        self._stage_belief: Tensor | None = None
        self._history_batch_size: int | None = None

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        self.eval()
        self._remember_observation(batch)
        if self.config.temporal_ensemble_coeff is not None:
            history_batch = self._build_inference_history_batch(batch)
            actions = self._predict_action_chunk(history_batch)
            action = self.temporal_ensembler.update(actions)
            self._executed_action_history.append(action.detach().clone())
            return action

        if len(self._action_queue) == 0:
            history_batch = self._build_inference_history_batch(batch)
            actions = self._predict_action_chunk(history_batch)[:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))

        action = self._action_queue.popleft()
        self._executed_action_history.append(action.detach().clone())
        return action

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        self.eval()
        if not self._has_temporal_observation(batch):
            self._remember_observation(batch)
            batch = self._build_inference_history_batch(batch)
        return self._predict_action_chunk(batch)

    @torch.no_grad()
    def _predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        prepared = self._prepare_batch(batch, add_progress_targets=False)
        if self.config.progress_use_recursive_prior and self._stage_belief is not None:
            prepared[PRIOR_STAGE_BELIEF] = self._stage_belief
        actions, _, progress_info = self.model(prepared)
        self._stage_belief = (
            progress_info["belief"].detach() if self.config.progress_use_recursive_prior else None
        )
        return actions

    def forward(
        self,
        batch: dict[str, Tensor],
        reduction: str = "mean",
    ) -> tuple[Tensor, dict[str, float]]:
        if reduction not in {"mean", "none"}:
            raise ValueError(f"Unsupported reduction: {reduction}.")

        batch = self._prepare_batch(batch, add_progress_targets=True)
        actions_hat, (mu_hat, log_sigma_x2_hat), progress_info = self.model(batch)

        action_mask = (~batch["action_is_pad"]).unsqueeze(-1).to(actions_hat)
        per_sample_l1 = (F.l1_loss(batch[ACTION], actions_hat, reduction="none") * action_mask).mean(
            dim=(1, 2)
        )
        per_sample_loss = per_sample_l1
        loss_dict: dict[str, float] = {"l1_loss": per_sample_l1.mean().item()}

        if self.config.use_vae:
            per_sample_kld = (-0.5 * (1 + log_sigma_x2_hat - mu_hat.pow(2) - log_sigma_x2_hat.exp())).sum(
                dim=-1
            )
            per_sample_loss = per_sample_loss + self.config.kl_weight * per_sample_kld
            loss_dict["kld_loss"] = per_sample_kld.mean().item()

        progress_loss, progress_metrics = self._progress_losses(batch, progress_info)
        ambiguity_loss, ambiguity_metrics = self._ambiguity_losses(batch, progress_info)
        per_sample_loss = per_sample_loss + progress_loss + ambiguity_loss
        loss_dict.update(progress_metrics)
        loss_dict.update(ambiguity_metrics)
        loss_dict["progress_query_delta_norm"] = progress_info["query_delta_norm"].mean().item()
        loss_dict["stage_residual_norm"] = progress_info["stage_residual_norm"].mean().item()
        loss_dict["history_missing_fraction"] = progress_info["history_missing_fraction"].mean().item()
        residual_regularizer = (
            self.config.stage_residual_regularization_weight * progress_info["stage_residual_norm"]
        )
        per_sample_loss = per_sample_loss + residual_regularizer
        loss_dict["stage_residual_regularizer"] = residual_regularizer.mean().item()
        stage_entropy = -(progress_info["belief"] * progress_info["belief"].clamp_min(1e-6).log()).sum(dim=-1)
        loss_dict["progress_stage_entropy"] = stage_entropy.mean().item()

        return (per_sample_loss.mean() if reduction == "mean" else per_sample_loss), loss_dict

    def _prepare_batch(
        self,
        batch: dict[str, Tensor],
        *,
        add_progress_targets: bool,
    ) -> dict[str, Tensor]:
        batch = dict(batch)
        if ACTION in batch and "action_is_pad" in batch:
            action_sequence = batch[ACTION]
            action_padding = batch["action_is_pad"]
            expected_full_length = self.config.history_action_steps + self.config.chunk_size
            if action_sequence.shape[1] == expected_full_length:
                history_action = action_sequence[:, : self.config.history_action_steps]
                history_action_is_pad = action_padding[:, : self.config.history_action_steps]
                if self.training and (
                    self.config.history_action_dropout > 0 or self.config.history_action_noise_std > 0
                ):
                    history_action = history_action.clone()
                    history_action_is_pad = history_action_is_pad.clone()
                    if self.config.history_action_dropout > 0:
                        dropped = (
                            torch.rand(
                                history_action_is_pad.shape,
                                device=history_action.device,
                            )
                            < self.config.history_action_dropout
                        )
                        history_action_is_pad = history_action_is_pad | dropped
                    if self.config.history_action_noise_std > 0:
                        noise = torch.randn_like(history_action) * self.config.history_action_noise_std
                        history_action = history_action + noise * (~history_action_is_pad).unsqueeze(-1)
                batch[HISTORY_ACTION] = history_action
                batch[HISTORY_ACTION_IS_PAD] = history_action_is_pad
                batch[ACTION] = action_sequence[:, -self.config.chunk_size :]
                batch["action_is_pad"] = action_padding[:, -self.config.chunk_size :]
            elif action_sequence.shape[1] == self.config.chunk_size:
                batch[HISTORY_ACTION] = action_sequence.new_zeros(
                    action_sequence.shape[0],
                    self.config.history_action_steps,
                    action_sequence.shape[-1],
                )
                batch[HISTORY_ACTION_IS_PAD] = torch.ones(
                    action_sequence.shape[0],
                    self.config.history_action_steps,
                    dtype=torch.bool,
                    device=action_sequence.device,
                )
            else:
                raise ValueError(
                    "PAH-ACT action data must contain either the configured target chunk or "
                    f"{self.config.history_action_steps} history + {self.config.chunk_size} target steps; "
                    f"got length {action_sequence.shape[1]}."
                )
        elif add_progress_targets and ACTION in batch:
            raise KeyError("Training batches that contain actions must also contain `action_is_pad`.")

        if add_progress_targets:
            self._lookup_progress_targets(batch)

        if self.config.image_features:
            batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]
        return batch

    def _lookup_progress_targets(self, batch: dict[str, Tensor]) -> None:
        if PROGRESS_STAGE in batch or self._progress_stage_lookup.numel() == 0:
            return
        if "index" not in batch or "episode_index" not in batch:
            return

        indices = batch["index"].long().view(-1)
        episode_indices = batch["episode_index"].long().view(-1)
        if indices.min() < 0 or indices.max() >= self._progress_stage_lookup.numel():
            raise IndexError("Batch contains frame indices outside the progress-target lookup.")
        if episode_indices.min() < 0 or episode_indices.max() >= self._episode_start_lookup.numel():
            raise IndexError("Batch contains episode indices outside the episode-start lookup.")
        if (
            self.config.stage_annotation_path is not None
            and not self._annotated_episode_lookup[episode_indices].all()
        ):
            missing_episodes = episode_indices[~self._annotated_episode_lookup[episode_indices]]
            raise ValueError(
                "The explicit progress-stage sidecar does not cover batch episodes "
                f"{missing_episodes.unique().tolist()}."
            )

        # Teacher priors use the stage at t-H, where H is the action-chunk
        # horizon, independently of the observation-history sampling stride.
        # Clamp within each episode so early frames never use another episode.
        previous_indices = torch.maximum(
            indices - self.config.chunk_size,
            self._episode_start_lookup[episode_indices],
        )
        batch[PROGRESS_STAGE] = self._progress_stage_lookup[indices]
        batch[PREVIOUS_PROGRESS_STAGE] = self._progress_stage_lookup[previous_indices]
        batch[PROGRESS_FRACTION] = self._progress_fraction_lookup[indices]
        batch[PROGRESS_CONFIDENCE] = self._progress_confidence_lookup[indices]
        batch[PROGRESS_SOURCE] = self._progress_source_lookup[indices]

    def _progress_losses(
        self,
        batch: dict[str, Tensor],
        progress_info: dict[str, Tensor],
    ) -> tuple[Tensor, dict[str, float]]:
        batch_size = progress_info["belief"].shape[0]
        zero = progress_info["belief"].new_zeros(batch_size)
        if PROGRESS_STAGE not in batch:
            return zero, {}

        target = batch[PROGRESS_STAGE].long().view(-1)
        confidence = batch.get(PROGRESS_CONFIDENCE)
        if confidence is None:
            confidence = torch.ones_like(target, dtype=progress_info["belief"].dtype)
        confidence = confidence.to(progress_info["belief"]).view(-1)

        stage_loss = F.cross_entropy(
            progress_info["stage_logits"],
            target,
            reduction="none",
            label_smoothing=self.config.progress_label_smoothing,
        )
        target_one_hot = F.one_hot(target, num_classes=self.config.progress_num_stages).to(
            progress_info["belief"]
        )
        ordinal_loss = (
            (progress_info["belief"].cumsum(dim=-1) - target_one_hot.cumsum(dim=-1)).abs().mean(dim=-1)
        )

        transition_loss = zero
        if self.config.progress_use_recursive_prior:
            transition_loss = F.nll_loss(
                progress_info["predicted_belief"].clamp_min(1e-6).log(),
                target,
                reduction="none",
            )
        per_sample = confidence * (
            self.config.progress_stage_loss_weight * stage_loss
            + self.config.progress_ordinal_loss_weight * ordinal_loss
            + self.config.progress_transition_loss_weight * transition_loss
        )

        metrics = {
            "progress_stage_loss": stage_loss.mean().item(),
            "progress_ordinal_loss": ordinal_loss.mean().item(),
            "progress_transition_loss": transition_loss.mean().item(),
            "progress_stage_accuracy": (progress_info["belief"].argmax(dim=-1) == target)
            .float()
            .mean()
            .item(),
            "progress_stage_mae": (progress_info["belief"].argmax(dim=-1).float() - target.float())
            .abs()
            .mean()
            .item(),
            "progress_confidence": confidence.mean().item(),
        }

        if PROGRESS_FRACTION in batch:
            fraction_target = batch[PROGRESS_FRACTION].to(progress_info["fraction"]).view(-1)
            fraction_loss = F.smooth_l1_loss(progress_info["fraction"], fraction_target, reduction="none")
            per_sample = per_sample + confidence * self.config.progress_fraction_loss_weight * fraction_loss
            metrics["progress_fraction_loss"] = fraction_loss.mean().item()

        return per_sample, metrics

    def _ambiguity_losses(
        self,
        batch: dict[str, Tensor],
        progress_info: dict[str, Tensor],
    ) -> tuple[Tensor, dict[str, float]]:
        if (
            self.config.ambiguity_signature_loss_weight == 0
            and self.config.ambiguity_contrast_loss_weight == 0
        ):
            # With both objectives disabled, do not collect future-action targets
            # in the memory bank or keep the signature head in the loss graph.
            return progress_info["action_signature"].new_zeros(batch[ACTION].shape[0]), {
                "ambiguity_signature_loss": 0.0,
                "ambiguity_contrast_loss": 0.0,
                "ambiguity_pair_fraction": 0.0,
                "ambiguity_routing_accuracy": 0.0,
                "ambiguity_valid_anchor_fraction": 0.0,
                "ambiguity_memory_bank_size": float(self._ambiguity_action_bank.shape[0]),
            }
        target_signature = batch[ACTION].masked_fill(batch["action_is_pad"].unsqueeze(-1), 0.0).flatten(1)
        predicted_signature = progress_info["action_signature"]
        normalized_target = F.normalize(target_signature.detach().float(), dim=-1, eps=1e-6)
        normalized_prediction = F.normalize(predicted_signature.float(), dim=-1, eps=1e-6)
        observation_signature = F.normalize(
            progress_info["current_observation_embedding"].detach().float(),
            dim=-1,
            eps=1e-6,
        )

        signature_loss = 1.0 - (normalized_prediction * normalized_target).sum(dim=-1)
        per_sample = self.config.ambiguity_signature_loss_weight * signature_loss

        batch_size = target_signature.shape[0]
        task_indices = batch.get("task_index")
        if task_indices is None:
            task_indices = torch.zeros(batch_size, dtype=torch.long, device=target_signature.device)
        else:
            task_indices = task_indices.long().view(-1)

        candidate_observation = torch.cat(
            [observation_signature, self._ambiguity_observation_bank.float()], dim=0
        )
        candidate_action = torch.cat([normalized_target, self._ambiguity_action_bank.float()], dim=0)
        candidate_task = torch.cat([task_indices, self._ambiguity_task_bank], dim=0)
        num_candidates = candidate_action.shape[0]

        ambiguous_pair_count = target_signature.new_zeros(())
        contrast_loss = target_signature.new_zeros(())
        routing_accuracy = target_signature.new_zeros(())
        valid_negative_rows = target_signature.new_zeros(())
        if num_candidates > 1 and self.config.ambiguity_contrast_loss_weight > 0:
            observation_similarity = observation_signature @ candidate_observation.T
            action_similarity = normalized_target @ candidate_action.T
            positive_mask = torch.zeros(
                batch_size,
                num_candidates,
                dtype=torch.bool,
                device=target_signature.device,
            )
            positive_mask[
                torch.arange(batch_size, device=target_signature.device),
                torch.arange(batch_size, device=target_signature.device),
            ] = True
            same_task = task_indices[:, None] == candidate_task[None, :]
            ambiguous = (
                (observation_similarity >= self.config.ambiguity_observation_similarity_threshold)
                & (action_similarity <= self.config.ambiguity_action_similarity_threshold)
                & same_task
                & ~positive_mask
            )
            ambiguous_pair_count = ambiguous.float().sum()

            routing_logits = (normalized_prediction @ candidate_action.T) / self.config.ambiguity_temperature
            valid_rows = ambiguous.any(dim=-1)
            valid_negative_rows = valid_rows.float().sum()
            if valid_rows.any():
                denominator_mask = ambiguous | positive_mask
                masked_logits = routing_logits.masked_fill(~denominator_mask, -torch.inf)
                positive_logits = routing_logits[
                    torch.arange(batch_size, device=target_signature.device),
                    torch.arange(batch_size, device=target_signature.device),
                ]
                row_losses = -positive_logits + torch.logsumexp(masked_logits, dim=-1)
                contrast_loss = row_losses[valid_rows].mean()
                scaled_row_losses = torch.where(valid_rows, row_losses, torch.zeros_like(row_losses))
                scaled_row_losses = scaled_row_losses * batch_size / valid_rows.sum().clamp_min(1)
                per_sample = per_sample + self.config.ambiguity_contrast_loss_weight * scaled_row_losses
                routing_accuracy = (
                    (
                        masked_logits[valid_rows].argmax(dim=-1)
                        == torch.arange(batch_size, device=target_signature.device)[valid_rows]
                    )
                    .float()
                    .mean()
                )

        if self.training:
            self._update_ambiguity_bank(
                observation_signature,
                normalized_target,
                task_indices,
            )

        metrics = {
            "ambiguity_signature_loss": signature_loss.mean().item(),
            "ambiguity_contrast_loss": contrast_loss.item(),
            "ambiguity_pair_fraction": (
                ambiguous_pair_count / max(batch_size * max(num_candidates - 1, 1), 1)
            ).item(),
            "ambiguity_routing_accuracy": routing_accuracy.item(),
            "ambiguity_valid_anchor_fraction": (valid_negative_rows / batch_size).item(),
            "ambiguity_memory_bank_size": float(self._ambiguity_action_bank.shape[0]),
        }
        return per_sample, metrics

    @torch.no_grad()
    def _update_ambiguity_bank(
        self,
        observation_signature: Tensor,
        action_signature: Tensor,
        task_indices: Tensor,
    ) -> None:
        capacity = self.config.ambiguity_memory_bank_size
        if capacity == 0:
            return
        self._ambiguity_observation_bank = torch.cat(
            [self._ambiguity_observation_bank, observation_signature.detach()]
        )[-capacity:]
        self._ambiguity_action_bank = torch.cat([self._ambiguity_action_bank, action_signature.detach()])[
            -capacity:
        ]
        self._ambiguity_task_bank = torch.cat([self._ambiguity_task_bank, task_indices.detach()])[-capacity:]

    def _remember_observation(self, batch: dict[str, Tensor]) -> None:
        reference = _reference_tensor_from_feature_keys(batch, self.config)
        batch_size = reference.shape[0]
        if self._history_batch_size is not None and batch_size != self._history_batch_size:
            self.reset()
        self._history_batch_size = batch_size

        observation: dict[str, Tensor] = {}
        for key in self.config.input_features:
            if key in batch and isinstance(batch[key], Tensor):
                value = batch[key]
                if key in (OBS_STATE, OBS_ENV_STATE):
                    value = _current_step(value)
                elif key in self.config.image_features and value.ndim == 5:
                    value = value[:, -1]
                observation[key] = value.detach().clone()
        self._observation_history.append(observation)

    def _build_inference_history_batch(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        if not self._observation_history:
            raise RuntimeError("No observation is available for PAH-ACT history construction.")

        history_batch = dict(batch)
        offsets = self.config.observation_delta_indices
        last_index = len(self._observation_history) - 1
        for key in self.config.input_features:
            if key not in self._observation_history[-1]:
                continue
            values: list[Tensor] = []
            padding: list[bool] = []
            for offset in offsets:
                history_index = last_index + offset
                is_pad = history_index < 0
                history_index = max(history_index, 0)
                values.append(self._observation_history[history_index][key])
                padding.append(is_pad)
            history_batch[key] = torch.stack(values, dim=1)
            history_batch[f"{key}_is_pad"] = (
                torch.tensor(
                    padding,
                    dtype=torch.bool,
                    device=values[0].device,
                )
                .unsqueeze(0)
                .expand(values[0].shape[0], -1)
            )

        reference = _reference_tensor_from_feature_keys(history_batch, self.config)
        action_dim = self.config.action_feature.shape[0]
        history_actions = list(self._executed_action_history)
        missing = self.config.history_action_steps - len(history_actions)
        if history_actions:
            action_reference = history_actions[0]
        else:
            action_reference = reference.new_zeros(reference.shape[0], action_dim)
        padded_actions = [torch.zeros_like(action_reference) for _ in range(missing)] + history_actions
        history_batch[HISTORY_ACTION] = torch.stack(padded_actions, dim=1)
        history_batch[HISTORY_ACTION_IS_PAD] = (
            torch.tensor(
                [True] * missing + [False] * len(history_actions),
                dtype=torch.bool,
                device=reference.device,
            )
            .unsqueeze(0)
            .expand(reference.shape[0], -1)
        )
        return history_batch

    def _has_temporal_observation(self, batch: dict[str, Tensor]) -> bool:
        for key in self.config.image_features:
            if key in batch:
                return batch[key].ndim == 5
        if self.config.robot_state_feature and OBS_STATE in batch:
            return batch[OBS_STATE].ndim == 3
        if self.config.env_state_feature and OBS_ENV_STATE in batch:
            return batch[OBS_ENV_STATE].ndim == 3
        return False


def _build_progress_lookup(
    config: PAHACTConfig,
    dataset_meta: Any | None,
) -> dict[str, Tensor]:
    empty_long = torch.empty(0, dtype=torch.long)
    empty_float = torch.empty(0, dtype=torch.float32)
    if dataset_meta is None or getattr(dataset_meta, "episodes", None) is None:
        return {
            "stage": empty_long,
            "fraction": empty_float,
            "confidence": empty_float,
            "source": empty_long,
            "episode_start": empty_long,
            "annotated_episode": torch.empty(0, dtype=torch.bool),
        }

    episodes = dataset_meta.episodes
    num_episodes = len(episodes)
    if num_episodes == 0:
        return {
            "stage": empty_long,
            "fraction": empty_float,
            "confidence": empty_float,
            "source": empty_long,
            "episode_start": empty_long,
            "annotated_episode": torch.empty(0, dtype=torch.bool),
        }

    total_frames = max(int(episodes[index]["dataset_to_index"]) for index in range(num_episodes))
    stage = torch.zeros(total_frames, dtype=torch.long)
    fraction = torch.zeros(total_frames, dtype=torch.float32)
    confidence = torch.full((total_frames,), config.auto_stage_confidence, dtype=torch.float32)
    source = torch.zeros(total_frames, dtype=torch.long)
    episode_start = torch.zeros(num_episodes, dtype=torch.long)
    annotated_episode = torch.zeros(num_episodes, dtype=torch.bool)

    for episode_index in range(num_episodes):
        episode = episodes[episode_index]
        start = int(episode["dataset_from_index"])
        end = int(episode["dataset_to_index"])
        episode_start[episode_index] = start
        length = end - start
        if length <= 1:
            episode_fraction = torch.zeros(max(length, 0), dtype=torch.float32)
        else:
            episode_fraction = torch.arange(length, dtype=torch.float32) / (length - 1)
        fraction[start:end] = episode_fraction
        stage[start:end] = torch.clamp(
            torch.floor(episode_fraction * config.progress_num_stages).long(),
            max=config.progress_num_stages - 1,
        )

    annotation_path = _resolve_annotation_path(config.stage_annotation_path, dataset_meta)
    if annotation_path is not None:
        if not annotation_path.is_file():
            raise FileNotFoundError(f"Progress-stage sidecar does not exist: {annotation_path}")
        annotated_episode = _apply_stage_annotations(
            annotation_path,
            episodes,
            stage,
            confidence,
            source,
            config.progress_num_stages,
        )

    return {
        "stage": stage,
        "fraction": fraction,
        "confidence": confidence,
        "source": source,
        "episode_start": episode_start,
        "annotated_episode": annotated_episode,
    }


def _resolve_annotation_path(path: str | None, dataset_meta: Any) -> Path | None:
    if path is None:
        return None
    annotation_path = Path(path).expanduser()
    if not annotation_path.is_absolute() and getattr(dataset_meta, "root", None) is not None:
        annotation_path = Path(dataset_meta.root) / annotation_path
    return annotation_path


def _apply_stage_annotations(
    annotation_path: Path,
    episodes: Any,
    stage: Tensor,
    confidence: Tensor,
    source: Tensor,
    num_stages: int,
) -> Tensor:
    import pandas as pd

    if annotation_path.suffix.lower() == ".parquet":
        annotations = pd.read_parquet(annotation_path)
    elif annotation_path.suffix.lower() == ".csv":
        annotations = pd.read_csv(annotation_path)
    else:
        raise ValueError("Stage annotations must be a .parquet or .csv sidecar.")

    required = {
        "episode_index",
        "start_frame_index",
        "end_frame_index",
        "stage_index",
    }
    missing = required - set(annotations.columns)
    if missing:
        raise ValueError(f"Stage annotation sidecar is missing columns: {sorted(missing)}.")

    source_codes = {"uniform": 0, "auto": 1, "manual": 2}
    annotated_episode = torch.zeros(len(episodes), dtype=torch.bool)
    source_frame_counts: dict[str, int] = {}
    for episode_value, episode_annotations in annotations.groupby("episode_index", sort=False):
        episode_index = int(episode_value)
        if not 0 <= episode_index < len(episodes):
            raise ValueError(f"Annotation episode {episode_index} is outside the dataset.")
        episode = episodes[episode_index]
        episode_start = int(episode["dataset_from_index"])
        episode_length = int(episode["dataset_to_index"]) - episode_start
        ordered = episode_annotations.sort_values(
            ["start_frame_index", "end_frame_index"],
            kind="stable",
        )
        starts = ordered["start_frame_index"].astype(int).tolist()
        ends = ordered["end_frame_index"].astype(int).tolist()
        stage_indices = ordered["stage_index"].astype(int).tolist()
        if starts != [0, *ends[:-1]] or not ends or ends[-1] != episode_length:
            raise ValueError(
                f"Stage annotations for episode {episode_index} must form a gap-free, "
                f"non-overlapping cover of [0, {episode_length})."
            )
        if stage_indices != list(range(num_stages)):
            raise ValueError(
                f"Stage annotations for episode {episode_index} must contain ordered stages "
                f"0..{num_stages - 1} exactly once; got {stage_indices}."
            )

        for row in ordered.itertuples(index=False):
            local_start = int(row.start_frame_index)
            local_end = int(row.end_frame_index)
            stage_index = int(row.stage_index)
            if not 0 <= local_start < local_end <= episode_length:
                raise ValueError(
                    f"Invalid local frame range [{local_start}, {local_end}) for episode "
                    f"{episode_index} of length {episode_length}."
                )

            absolute_start = episode_start + local_start
            absolute_end = episode_start + local_end
            stage[absolute_start:absolute_end] = stage_index
            row_confidence = float(getattr(row, "confidence", 1.0))
            if not 0.0 <= row_confidence <= 1.0:
                raise ValueError(f"Stage confidence must be finite and in [0, 1], got {row_confidence}.")
            confidence[absolute_start:absolute_end] = row_confidence
            row_source = str(getattr(row, "source", "manual")).lower()
            source[absolute_start:absolute_end] = source_codes.get(row_source, 1)
            source_frame_counts[row_source] = source_frame_counts.get(row_source, 0) + (
                local_end - local_start
            )
        annotated_episode[episode_index] = True
    LOGGER.info(
        "Loaded progress-stage sidecar %s: %d episodes, %d frames, source_frames=%s",
        annotation_path,
        int(annotated_episode.sum()),
        sum(source_frame_counts.values()),
        dict(sorted(source_frame_counts.items())),
    )
    return annotated_episode


def _as_state_sequence(value: Tensor) -> Tensor:
    if value.ndim == 2:
        return value.unsqueeze(1)
    if value.ndim == 3:
        return value
    raise ValueError(f"State observation must have shape (B,D) or (B,T,D), got {tuple(value.shape)}.")


def _as_image_sequence(value: Tensor) -> Tensor:
    if value.ndim == 4:
        return value.unsqueeze(1)
    if value.ndim == 5:
        return value
    raise ValueError(f"Image observation must have shape (B,C,H,W) or (B,T,C,H,W), got {tuple(value.shape)}.")


def _left_pad_time(sequence: Tensor, target_length: int) -> tuple[Tensor, Tensor]:
    current_length = sequence.shape[1]
    if current_length >= target_length:
        trimmed = sequence[:, -target_length:]
        padding = torch.zeros(trimmed.shape[:2], dtype=torch.bool, device=trimmed.device)
        return trimmed, padding
    missing = target_length - current_length
    pad_shape = (sequence.shape[0], missing, *sequence.shape[2:])
    padded = torch.cat([sequence.new_zeros(pad_shape), sequence], dim=1)
    padding = torch.cat(
        [
            torch.ones(sequence.shape[0], missing, dtype=torch.bool, device=sequence.device),
            torch.zeros(sequence.shape[0], current_length, dtype=torch.bool, device=sequence.device),
        ],
        dim=1,
    )
    return padded, padding


def _current_step(value: Tensor) -> Tensor:
    return value[:, -1] if value.ndim >= 3 else value


def _reference_tensor(batch: dict[str, Tensor]) -> Tensor:
    if OBS_IMAGES in batch:
        return batch[OBS_IMAGES][0]
    if OBS_STATE in batch:
        return batch[OBS_STATE]
    if OBS_ENV_STATE in batch:
        return batch[OBS_ENV_STATE]
    raise ValueError("PAH-ACT needs an image, robot state, or environment-state tensor.")


def _reference_tensor_from_feature_keys(
    batch: dict[str, Tensor],
    config: PAHACTConfig,
) -> Tensor:
    for key in config.image_features:
        if key in batch:
            return batch[key]
    if config.robot_state_feature and OBS_STATE in batch:
        return batch[OBS_STATE]
    if config.env_state_feature and OBS_ENV_STATE in batch:
        return batch[OBS_ENV_STATE]
    raise ValueError("PAH-ACT could not find a configured observation in the batch.")
