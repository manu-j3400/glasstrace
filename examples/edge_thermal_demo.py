"""Edge-eval demo: a tiny thermal "hot target" detector.

Generates synthetic 32x32 single-channel thermal frames (cool background,
some frames contain a warm blob), trains a small CNN for a few seconds on
CPU, then runs `glasstrace.edge.evaluate_edge` against an edge budget.

Swap `load_model()` / `load_data()` for your real thermal model and frames.

Run directly:
    python examples/edge_thermal_demo.py

Or through the CLI (uses load_model / load_data below):
    glasstrace edge --module examples/edge_thermal_demo.py \
        --max-latency-ms 20 --max-memory-mb 5 --max-accuracy-drop 0.15
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from glasstrace.edge import PerFrameNorm, sensor_augment

SIZE = 32


def make_frames(n: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthetic thermal frames. Label 1 = a warm target is in the frame."""
    g = torch.Generator().manual_seed(seed)
    frames = 0.2 + 0.05 * torch.randn(n, 1, SIZE, SIZE, generator=g)  # cool, noisy background
    labels = torch.randint(0, 2, (n,), generator=g)
    yy, xx = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
    for i in range(n):
        if labels[i] == 1:
            cy, cx = torch.randint(6, SIZE - 6, (2,), generator=g).tolist()
            radius = 2.0 + 2.0 * torch.rand(1, generator=g).item()
            blob = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * radius**2))
            frames[i, 0] += 0.25 * blob
    return frames, labels


class ThermalNet(nn.Module):
    def __init__(self, normalize: bool = False):
        super().__init__()
        # PerFrameNorm makes the model immune to sensor gain/offset drift.
        self.norm = PerFrameNorm() if normalize else nn.Identity()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(8)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(16)
        self.fc1 = nn.Linear(16 * 8 * 8, 64)
        self.fc2 = nn.Linear(64, 2)

    def forward(self, x):
        x = self.norm(x)
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2)
        x = F.max_pool2d(F.relu(self.bn2(self.conv2(x))), 2)
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


def train(model: nn.Module, steps: int = 150, augmented: bool = False) -> nn.Module:
    x, y = make_frames(512, seed=1)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    model.train()
    for step in range(steps):
        idx = torch.randint(0, len(x), (64,))
        xb = sensor_augment(x[idx]) if augmented else x[idx]
        loss = F.cross_entropy(model(xb), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def load_model() -> nn.Module:
    torch.manual_seed(0)
    return train(ThermalNet())


def load_data() -> tuple[torch.Tensor, torch.Tensor]:
    return make_frames(128, seed=2)


if __name__ == "__main__":
    from glasstrace.edge import EdgeBudget, evaluate_edge

    model = load_model()
    frames, labels = load_data()
    report = evaluate_edge(
        model, frames, labels,
        budget=EdgeBudget(max_latency_ms=20, max_memory_mb=5, max_accuracy_drop=0.15),
    )
    print(report.text())
    print("HTML report:", report.save_html("edge_thermal_report.html"))
