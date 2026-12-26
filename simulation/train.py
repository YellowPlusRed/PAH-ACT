"""Shared names imported by the two training entry points."""
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.pah_act.modeling_pah_act import (
    PREVIOUS_PROGRESS_STAGE, PROGRESS_FRACTION, PROGRESS_STAGE, PAHACTConfig, PAHACTPolicy,
)
S = "observation.state"
V = ["observation.images.camera1", "observation.images.camera2"]
