"""Tests for glasstrace.edge."""

import json
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn as nn

from glasstrace.edge import (
    EdgeBudget,
    blur,
    dead_pixels,
    evaluate_edge,
    fgsm,
    gaussian_noise,
    model_size_mb,
    thermal_drift,
    top1_accuracy,
)

ROOT = Path(__file__).resolve().parents[1]


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 4, 3, padding=1)
        self.bn = nn.BatchNorm2d(4)
        self.fc = nn.Linear(4 * 8 * 8, 2)

    def forward(self, x):
        return self.fc(torch.relu(self.bn(self.conv(x))).flatten(1))


def _data(n=16):
    g = torch.Generator().manual_seed(0)
    return torch.randn(n, 1, 8, 8, generator=g), torch.randint(0, 2, (n,), generator=g)


def test_top1_accuracy():
    out = torch.tensor([[2.0, 1.0], [0.0, 3.0], [1.0, 0.0]])
    assert abs(top1_accuracy(out, torch.tensor([0, 1, 1])) - 2 / 3) < 1e-6


def test_perturbations_keep_shape_and_change_input():
    model = TinyCNN().eval()
    x, y = _data()
    for p in [gaussian_noise(0.1), blur(3), thermal_drift(), dead_pixels(0.2), fgsm(0.1)]:
        out = p(x, model, y)
        assert out.shape == x.shape, p.__name__
        assert not torch.allclose(out, x), p.__name__


def test_perturbations_are_deterministic():
    model = TinyCNN().eval()
    x, y = _data()
    for p in [gaussian_noise(0.1), dead_pixels(0.2)]:
        assert torch.equal(p(x, model, y), p(x, model, y))


def test_blur_skips_non_image_input():
    x = torch.randn(4, 10)
    assert torch.equal(blur()(x, None, None), x)


def test_model_size_positive_and_int8_smaller_for_linear_heavy_model():
    from glasstrace.edge import quantize_int8

    m = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))
    assert model_size_mb(m) > 0
    assert model_size_mb(quantize_int8(m)) < model_size_mb(m)


def test_evaluate_edge_report_structure():
    model = TinyCNN()
    x, y = _data()
    report = evaluate_edge(model, x, y, runs=3, warmup=1,
                           budget=EdgeBudget(max_latency_ms=1e6, max_memory_mb=1e6,
                                             max_accuracy_drop=1.0))
    names = [v.name for v in report.variants]
    assert names == ["float32", "int8-dynamic"]
    f32 = report.variants[0]
    assert f32.latency_p50_ms > 0 and f32.latency_p95_ms >= f32.latency_p50_ms
    assert 0.0 <= f32.clean_metric <= 1.0
    assert len(f32.perturbed_metric) == 6
    assert f32.slowest_layers and {"Layer", "Type", "ms"} <= set(f32.slowest_layers[0])
    assert f32.passed
    text = report.text()
    assert "Summary" in text and "Robustness" in text and "PASS" in text


def test_budget_failure_is_reported():
    model = TinyCNN()
    x, y = _data()
    report = evaluate_edge(model, x, y, runs=3, warmup=1, quantize=False,
                           budget=EdgeBudget(max_memory_mb=1e-9))
    v = report.variants[0]
    assert v.budget_checks == {"memory": False}
    assert not v.passed
    assert "FAIL: memory" in report.text()


def test_no_budget_means_no_verdict():
    model = TinyCNN()
    x, y = _data()
    report = evaluate_edge(model, x, y, runs=2, warmup=0, quantize=False, perturbations=[])
    assert report.variants[0].budget_checks == {}
    assert report.variants[0].worst_drop == 0.0


def test_failing_perturbation_is_noted_not_raised():
    def broken(x, model, labels):
        raise RuntimeError("boom")
    broken.__name__ = "broken"

    model = TinyCNN()
    x, y = _data()
    report = evaluate_edge(model, x, y, runs=2, warmup=0, quantize=False,
                           perturbations=[broken, gaussian_noise(0.1)])
    v = report.variants[0]
    assert "broken" not in v.perturbed_metric
    assert any("broken skipped" in n for n in v.notes)


def test_save_html_and_json(tmp_path):
    model = TinyCNN()
    x, y = _data()
    report = evaluate_edge(model, x, y, runs=2, warmup=0, quantize=False,
                           budget=EdgeBudget(max_latency_ms=1e6))
    html_path = report.save_html(str(tmp_path / "r.html"))
    json_path = report.save_json(str(tmp_path / "r.json"))
    assert "glasstrace edge report" in Path(html_path).read_text()
    data = json.loads(Path(json_path).read_text())
    assert data["variants"][0]["name"] == "float32"
    assert data["variants"][0]["passed"] is True


def test_cli_edge_runs_demo_and_gates_on_budget(tmp_path):
    demo = ROOT / "examples" / "edge_thermal_demo.py"
    ok = subprocess.run(
        [sys.executable, "-m", "glasstrace.cli", "edge", "--module", str(demo),
         "--runs", "3", "--max-latency-ms", "100000", "--json", str(tmp_path / "e.json")],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert ok.returncode == 0, ok.stderr
    assert "Summary" in ok.stdout

    fail = subprocess.run(
        [sys.executable, "-m", "glasstrace.cli", "edge", "--module", str(demo),
         "--runs", "3", "--max-memory-mb", "0.000001"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert fail.returncode == 1


def test_onnx_variants_measured():
    import pytest

    pytest.importorskip("onnxruntime")
    model = TinyCNN()
    x, y = _data(32)
    report = evaluate_edge(model, x, y, runs=3, warmup=1, quantize=False, onnx=True,
                           budget=EdgeBudget(max_memory_mb=1e6))
    names = [v.name for v in report.variants]
    assert names == ["float32", "onnx-fp32", "onnx-int8-static"]
    f32, ofp32, oint8 = report.variants
    # ONNX fp32 should agree with PyTorch on clean data
    assert abs(ofp32.clean_metric - f32.clean_metric) < 1e-6
    assert len(ofp32.perturbed_metric) == 6
    assert ofp32.slowest_layers, "expected ORT profiler rows"
    assert oint8.model_size_mb > 0  # tiny models can grow from QDQ overhead
    assert all(v.budget_checks == {"memory": True} for v in report.variants)


def test_onnx_model_matches_torch_outputs():
    import pytest

    pytest.importorskip("onnxruntime")
    from glasstrace.edge_onnx import OnnxModel, export_onnx

    model = TinyCNN().eval()
    x, _ = _data(4)
    onnx_model = OnnxModel(export_onnx(model, x))
    with torch.no_grad():
        assert torch.allclose(onnx_model(x), model(x), atol=1e-4)


def test_conversion_regression_counts_as_drop():
    from glasstrace.edge import VariantResult, _apply_reference

    f32 = VariantResult("float32", 1, 1, 1, None, 1.0, {"noise": 1.0}, [])
    broken = VariantResult("int8", 1, 1, 1, None, 0.56, {"noise": 0.56}, [])
    _apply_reference([f32, broken], EdgeBudget(max_accuracy_drop=0.1))
    assert abs(broken.worst_drop - 0.44) < 1e-9
    assert broken.budget_checks["robustness"] is False
    assert any("conversion changed clean accuracy" in n for n in broken.notes)
    assert f32.worst_drop == 0.0


def test_per_frame_norm_cancels_gain_and_offset():
    from glasstrace.edge import PerFrameNorm

    x = torch.randn(4, 1, 8, 8)
    center = PerFrameNorm("center")
    assert torch.allclose(center(x), center(x + 3.0), atol=1e-4)  # offset cancelled
    std = PerFrameNorm()
    assert torch.allclose(std(x), std(1.7 * x + 3.0), atol=1e-4)  # gain + offset cancelled


def test_drift_hint_added_when_drift_hurts():
    from glasstrace.edge import VariantResult, _apply_reference

    v = VariantResult("float32", 1, 1, 1, None, 1.0, {"thermal_drift(+0.2, x1.1)": 0.5}, [])
    _apply_reference([v], EdgeBudget())
    assert any("PerFrameNorm" in n for n in v.notes)


def test_sensor_augment_shape_and_change():
    from glasstrace.edge import sensor_augment

    torch.manual_seed(0)
    x = torch.randn(16, 1, 8, 8)
    out = sensor_augment(x)
    assert out.shape == x.shape and not torch.allclose(out, x)
    assert sensor_augment(torch.randn(4, 10)).shape == (4, 10)  # non-image input works
