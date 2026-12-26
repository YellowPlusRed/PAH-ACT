#!/usr/bin/env python

from typing import Any

import torch

from lerobot.policies.act.processor_act import make_act_pre_post_processors
from lerobot.policies.pah_act.configuration_pah_act import PAHACTConfig
from lerobot.processor import PolicyAction, PolicyProcessorPipeline


def make_pah_act_pre_post_processors(
    config: PAHACTConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Create ACT-compatible normalization pipelines for PAH-ACT."""

    return make_act_pre_post_processors(config=config, dataset_stats=dataset_stats)
