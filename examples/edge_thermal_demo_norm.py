"""Same thermal demo with the drift fix: PerFrameNorm first layer + augmented training.

PerFrameNorm("standardize") alone cancels gain/offset drift but makes the model
blur-sensitive (blur shrinks each frame's variance). Training on randomly
blurred, drifted and dead-pixel frames closes that gap.

Compare against the baseline:
    glasstrace edge --module examples/edge_thermal_demo.py
    glasstrace edge --module examples/edge_thermal_demo_norm.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from edge_thermal_demo import ThermalNet, load_data, train  # noqa: E402, F401


def load_model():
    torch.manual_seed(0)
    return train(ThermalNet(normalize=True), steps=300, augmented=True)
