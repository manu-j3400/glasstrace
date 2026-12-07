"""Edge evaluation: will this model still work on a small, low-power board?

`evaluate_edge()` runs a model and answers four questions in one report:

1. Speed      - end-to-end latency (p50 / p95) and the slowest layers.
2. Memory     - model size, plus peak GPU memory when CUDA is available.
3. Robustness - accuracy on clean input vs. degraded input (sensor noise,
                blur, thermal drift, dead pixels, an FGSM adversarial attack).
4. Budget     - pass / fail against limits you set (latency, memory,
                accuracy drop).

Each check runs on the original float model and, optionally, on an int8
dynamically-quantized copy, so you can see what quantization buys and costs.

Example:
    from glasstrace.edge import EdgeBudget, evaluate_edge

    report = evaluate_edge(
        model, images, labels,
        budget=EdgeBudget(max_latency_ms=50, max_memory_mb=20, max_accuracy_drop=0.10),
    )
    print(report.text())
    report.save_html("edge_report.html")
"""

from __future__ import annotations

import copy
import html
import io
import json
import statistics
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from tabulate import tabulate

from glasstrace.hooks import ModuleTracer

Metric = Callable[[torch.Tensor, torch.Tensor], float]
Perturbation = Callable[[torch.Tensor, nn.Module, torch.Tensor], torch.Tensor]

LAYER_TYPES: tuple[type, ...] = (
    nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear,
    nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm,
)
try:  # quantized Linear is not an nn.Linear subclass; hook it too
    from torch.ao.nn.quantized.dynamic import Linear as _QLinear

    LAYER_TYPES = LAYER_TYPES + (_QLinear,)
except ImportError:  # pragma: no cover - quantization removed from this torch build
    pass


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def top1_accuracy(outputs: torch.Tensor, labels: torch.Tensor) -> float:
    """Fraction of samples whose argmax prediction matches the label."""
    preds = outputs.argmax(dim=-1)
    return (preds == labels).float().mean().item()


# --------------------------------------------------------------------------- #
# Perturbations: each takes (inputs, model, labels) and returns new inputs.
# Inputs are expected as float tensors; image ops expect (N, C, H, W).
# --------------------------------------------------------------------------- #

def _seeded(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def gaussian_noise(std: float = 0.1, seed: int = 0) -> Perturbation:
    """Additive sensor noise, scaled to the input's own standard deviation."""
    def apply(x, model, labels):
        scale = x.std().item() or 1.0
        noise = torch.randn(x.shape, generator=_seeded(seed)) * std * scale
        return x + noise.to(x.device, x.dtype)
    apply.__name__ = f"noise(std={std})"
    return apply


def blur(kernel: int = 3) -> Perturbation:
    """Box blur, like an out-of-focus or vibrating camera."""
    def apply(x, model, labels):
        if x.dim() != 4:
            return x
        c = x.shape[1]
        w = torch.ones(c, 1, kernel, kernel, device=x.device, dtype=x.dtype) / kernel**2
        return F.conv2d(x, w, padding=kernel // 2, groups=c)
    apply.__name__ = f"blur(k={kernel})"
    return apply


def thermal_drift(offset: float = 0.2, gain: float = 1.1) -> Perturbation:
    """Uncalibrated thermal sensor: global gain plus offset, in units of input std."""
    def apply(x, model, labels):
        scale = x.std().item() or 1.0
        return x * gain + offset * scale
    apply.__name__ = f"thermal_drift(+{offset}, x{gain})"
    return apply


def dead_pixels(fraction: float = 0.05, seed: int = 0) -> Perturbation:
    """Random pixels stuck at zero, like a damaged sensor."""
    def apply(x, model, labels):
        mask = torch.rand(x.shape, generator=_seeded(seed)) >= fraction
        return x * mask.to(x.device, x.dtype)
    apply.__name__ = f"dead_pixels({fraction:.0%})"
    return apply


def fgsm(epsilon: float = 0.05) -> Perturbation:
    """Fast Gradient Sign Method: a one-step adversarial attack.

    Epsilon is in units of the input's standard deviation. Needs a float model
    with gradients; quantized models are attacked with the float model's
    gradients, which is the usual transfer setting."""
    def apply(x, model, labels):
        x_adv = x.clone().detach().requires_grad_(True)
        with torch.enable_grad():
            loss = F.cross_entropy(model(x_adv), labels)
            loss.backward()
        scale = x.std().item() or 1.0
        return (x + epsilon * scale * x_adv.grad.sign()).detach()
    apply.__name__ = f"fgsm(eps={epsilon})"
    apply.needs_grad = True
    return apply


class PerFrameNorm(nn.Module):
    """Per-frame normalization against sensor drift. Use as the first layer and train with it.

    mode="standardize" (default): subtract each frame's mean and divide by its
        std. Cancels gain and offset drift exactly. On its own it makes the
        model sensitive to anything that changes a frame's variance (blur,
        noise level), so train with `sensor_augment` too. In the thermal demo
        that pair takes the worst-case accuracy drop from 0.47 to 0.00.
    mode="center": subtract the mean only. Cancels offset drift, keeps blur
        behavior, but dead pixels become large negative spikes.

    Exports cleanly to ONNX (mean/std/sub/div only).
    """

    def __init__(self, mode: str = "standardize", eps: float = 1e-5):
        super().__init__()
        if mode not in ("center", "standardize"):
            raise ValueError("mode must be 'center' or 'standardize'")
        self.mode = mode
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dims = tuple(range(1, x.dim()))
        x = x - x.mean(dim=dims, keepdim=True)
        if self.mode == "standardize":
            x = x / (x.std(dim=dims, keepdim=True) + self.eps)
        return x


def sensor_augment(x: torch.Tensor, blur_p: float = 0.3, gain: float = 0.2,
                   offset: float = 0.1, dead_max: float = 0.05) -> torch.Tensor:
    """Training-time augmentation mirroring the edge perturbations (N, C, H, W).

    Randomly blurs ~blur_p of the batch, applies per-frame gain in
    [1 - gain/2, 1 + gain/2] and offset in [-offset/2, offset/2] (in units of
    the batch std), and zeroes up to dead_max of pixels per frame.
    """
    n = x.shape[0]
    scale = x.std().item() or 1.0
    if x.dim() == 4:
        mask = (torch.rand(n, 1, 1, 1, device=x.device) < blur_p).to(x.dtype)
        blurred = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
        x = mask * blurred + (1 - mask) * x
    shape = (n,) + (1,) * (x.dim() - 1)
    g = 1 + gain * (torch.rand(shape, device=x.device) - 0.5)
    b = offset * scale * (torch.rand(shape, device=x.device) - 0.5)
    x = x * g + b
    dead = torch.rand_like(x) < dead_max * torch.rand(shape, device=x.device)
    return x.masked_fill(dead, 0.0)


def default_perturbations() -> list[Perturbation]:
    return [
        gaussian_noise(0.1),
        gaussian_noise(0.3),
        blur(3),
        thermal_drift(),
        dead_pixels(0.05),
        fgsm(0.05),
    ]


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #

@dataclass
class EdgeBudget:
    """Limits the model must meet. Leave any field as None to skip that check."""

    max_latency_ms: float | None = None      # p95 end-to-end, per batch
    max_memory_mb: float | None = None       # model size (and peak GPU memory if CUDA)
    max_accuracy_drop: float | None = None   # worst-case drop vs. clean, as a fraction


@dataclass
class VariantResult:
    """Everything measured for one version of the model (float or int8)."""

    name: str
    latency_p50_ms: float
    latency_p95_ms: float
    model_size_mb: float
    peak_gpu_mb: float | None
    clean_metric: float
    perturbed_metric: dict[str, float]
    slowest_layers: list[dict]
    budget_checks: dict[str, bool] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    reference_metric: float | None = None  # float32 clean metric, for converted variants

    @property
    def worst_drop(self) -> float:
        """Largest metric drop vs. the float32 clean baseline.

        Measured against the original model, not this variant's own clean
        score, so a conversion (quantization, export) that breaks accuracy on
        clean data counts as a drop instead of hiding it."""
        ref = self.clean_metric if self.reference_metric is None else self.reference_metric
        scores = [self.clean_metric, *self.perturbed_metric.values()]
        return max(0.0, ref - min(scores))

    @property
    def passed(self) -> bool:
        return all(self.budget_checks.values())


@dataclass
class EdgeReport:
    variants: list[VariantResult]
    budget: EdgeBudget
    device: str
    batch_shape: tuple

    def text(self) -> str:
        lines = [f"glasstrace edge report  (device={self.device}, batch={self.batch_shape})", ""]

        summary = []
        for v in self.variants:
            summary.append({
                "Variant": v.name,
                "p50 ms": f"{v.latency_p50_ms:.2f}",
                "p95 ms": f"{v.latency_p95_ms:.2f}",
                "Size MB": f"{v.model_size_mb:.2f}",
                "Peak GPU MB": "-" if v.peak_gpu_mb is None else f"{v.peak_gpu_mb:.1f}",
                "Clean": f"{v.clean_metric:.3f}"
                + ("" if v.reference_metric is None
                   else f" ({v.clean_metric - v.reference_metric:+.3f})"),
                "Worst drop": f"{v.worst_drop:.3f}",
                "Budget": _verdict(v),
            })
        lines += ["Summary", tabulate(summary, headers="keys", tablefmt="simple"), ""]

        names = list(self.variants[0].perturbed_metric) if self.variants else []
        if names:
            rob = []
            for p in names:
                row = {"Perturbation": p}
                for v in self.variants:
                    val = v.perturbed_metric.get(p)
                    row[v.name] = "-" if val is None else f"{val:.3f} ({val - v.clean_metric:+.3f})"
                rob.append(row)
            lines += ["Robustness (metric, change vs clean)",
                      tabulate(rob, headers="keys", tablefmt="simple"), ""]

        for v in self.variants:
            if v.slowest_layers:
                lines += [f"Slowest layers - {v.name}",
                          tabulate(v.slowest_layers, headers="keys", tablefmt="simple"), ""]
            for n in v.notes:
                lines.append(f"note ({v.name}): {n}")
        return "\n".join(lines).rstrip() + "\n"

    def to_dict(self) -> dict:
        return {
            "device": self.device,
            "batch_shape": list(self.batch_shape),
            "budget": asdict(self.budget),
            "variants": [
                {**asdict(v), "worst_drop": v.worst_drop, "passed": v.passed}
                for v in self.variants
            ],
        }

    def save_json(self, path: str = "glasstrace_edge.json") -> str:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))
        return path

    def save_html(self, path: str = "glasstrace_edge.html") -> str:
        body = html.escape(self.text())
        doc = (
            "<!DOCTYPE html><html><head><meta charset='utf-8'>"
            "<title>glasstrace edge report</title>"
            "<style>body{font-family:ui-monospace,monospace;background:#0f1115;color:#e6e6e6;"
            "padding:24px}pre{white-space:pre;overflow-x:auto;font-size:13px}"
            ".pass{color:#4ade80}.fail{color:#f87171}</style></head><body>"
            f"<h2>glasstrace edge report</h2><pre>{body}</pre></body></html>"
        )
        doc = doc.replace("PASS", "<span class='pass'>PASS</span>")
        doc = doc.replace("FAIL", "<span class='fail'>FAIL</span>")
        Path(path).write_text(doc)
        return path


def _verdict(v: VariantResult) -> str:
    if not v.budget_checks:
        return "-"
    if v.passed:
        return "PASS"
    failed = [k for k, ok in v.budget_checks.items() if not ok]
    return "FAIL: " + ", ".join(failed)


# --------------------------------------------------------------------------- #
# Measurement helpers
# --------------------------------------------------------------------------- #

def model_size_mb(model: nn.Module) -> float:
    """Serialized state_dict size: a fair proxy for on-device weight storage."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def _latency(model: nn.Module, x: torch.Tensor, runs: int, warmup: int, device: str):
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        _sync(device)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            _sync(device)
            times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    p95_idx = min(len(times) - 1, max(0, round(0.95 * len(times)) - 1))
    return statistics.median(times), times[p95_idx]


def _slowest_layers(model: nn.Module, x: torch.Tensor, top_n: int) -> list[dict]:
    tracer = ModuleTracer(target_types=LAYER_TYPES)
    tracer.attach(model)
    try:
        with torch.no_grad():
            model(x)
    finally:
        tracer.detach()
    total = sum(e.duration_ms for e in tracer.events) or 1.0
    rows = sorted(tracer.events, key=lambda e: e.duration_ms, reverse=True)[:top_n]
    return [
        {
            "Layer": e.module_path,
            "Type": e.module_type,
            "ms": round(e.duration_ms, 3),
            "% of hooked": round(e.duration_ms / total * 100, 1),
            "Output": "x".join(map(str, e.output_shape)) if e.output_shape else "-",
        }
        for e in rows
    ]


def quantize_int8(model: nn.Module) -> nn.Module:
    """Dynamic int8 quantization of Linear layers (CPU).

    Conv layers stay float: dynamic quantization only covers Linear/RNN.
    For full int8 conv graphs, export to the board's runtime (TensorRT,
    TFLite, ONNX Runtime) and benchmark there."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from torch.ao.quantization import quantize_dynamic
        q = quantize_dynamic(copy.deepcopy(model).cpu().eval(), {nn.Linear}, dtype=torch.qint8)
    return q


def _measure_variant(
    name: str,
    model: nn.Module,
    grad_model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    metric: Metric,
    perturbations: list[Perturbation],
    budget: EdgeBudget,
    runs: int,
    warmup: int,
    device: str,
    top_n: int,
) -> VariantResult:
    notes: list[str] = []
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    p50, p95 = _latency(model, inputs, runs, warmup, device)
    peak_gpu = torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else None
    size = getattr(model, "onnx_size_mb", None) or model_size_mb(model)

    with torch.no_grad():
        clean = metric(model(inputs), labels)

    perturbed: dict[str, float] = {}
    for p in perturbations:
        pname = getattr(p, "__name__", repr(p))
        try:
            x_p = p(inputs, grad_model, labels)
            with torch.no_grad():
                perturbed[pname] = metric(model(x_p), labels)
        except Exception as exc:  # keep going; one bad perturbation shouldn't sink the report
            notes.append(f"{pname} skipped: {type(exc).__name__}: {exc}")

    if hasattr(model, "slowest_nodes"):
        try:
            layers = model.slowest_nodes(inputs, top_n)
        except Exception as exc:
            layers = []
            notes.append(f"ONNX Runtime profiling skipped: {type(exc).__name__}: {exc}")
    else:
        layers = _slowest_layers(model, inputs, top_n)

    result = VariantResult(
        name=name,
        latency_p50_ms=p50,
        latency_p95_ms=p95,
        model_size_mb=size,
        peak_gpu_mb=peak_gpu,
        clean_metric=clean,
        perturbed_metric=perturbed,
        slowest_layers=layers,
        notes=notes,
    )

    if budget.max_latency_ms is not None:
        result.budget_checks["latency"] = p95 <= budget.max_latency_ms
    if budget.max_memory_mb is not None:
        mem = max(size, peak_gpu or 0.0)
        result.budget_checks["memory"] = mem <= budget.max_memory_mb
    if budget.max_accuracy_drop is not None:
        result.budget_checks["robustness"] = result.worst_drop <= budget.max_accuracy_drop
    return result


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #

def evaluate_edge(
    model: nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    budget: EdgeBudget | None = None,
    metric: Metric = top1_accuracy,
    perturbations: list[Perturbation] | None = None,
    quantize: bool = True,
    runs: int = 30,
    warmup: int = 5,
    device: str | None = None,
    top_n: int = 8,
    onnx: bool = False,
    calibration: torch.Tensor | None = None,
) -> EdgeReport:
    """Evaluate a model for edge deployment. See the module docstring.

    Args:
        model: a classifier-style model (outputs logits). For detection or
            other tasks, pass your own `metric(outputs, labels) -> float`.
        inputs: one evaluation batch, e.g. (N, C, H, W) thermal frames.
        labels: targets for `metric` (class indices for the default metric).
        budget: limits to check; None reports numbers without pass/fail.
        perturbations: defaults to noise, blur, thermal drift, dead pixels, FGSM.
        quantize: also evaluate an int8 dynamically-quantized copy (CPU only).
        runs / warmup: timed and untimed forward passes for latency.
        device: "cuda", "cpu" or "mps"; defaults to the model's device.
        onnx: also export to ONNX and evaluate it in ONNX Runtime (fp32, plus
            full int8 static quantization that covers Conv layers). Needs
            `pip install "glasstrace[edge]"`.
        calibration: representative inputs for int8 static quantization;
            defaults to the first 64 of `inputs`.
    """
    budget = budget or EdgeBudget()
    perturbations = default_perturbations() if perturbations is None else perturbations
    if device is None:
        p = next(model.parameters(), None)
        device = p.device.type if p is not None else "cpu"

    model = model.to(device).eval()
    inputs = inputs.to(device)
    labels = labels.to(device)

    variants = [
        _measure_variant("float32", model, model, inputs, labels, metric,
                         perturbations, budget, runs, warmup, device, top_n)
    ]

    if quantize:
        try:
            q = quantize_int8(model)
            cpu_model = copy.deepcopy(model).cpu().eval()
            q_result = _measure_variant(
                "int8-dynamic", q, cpu_model, inputs.cpu(), labels.cpu(), metric,
                perturbations, budget, runs, warmup, "cpu", top_n,
            )
            if device != "cpu":
                q_result.notes.append(
                    "int8 variant measured on CPU (dynamic quantization is CPU-only)"
                )
            if not any(isinstance(m, nn.Linear) for m in model.modules()):
                q_result.notes.append("model has no Linear layers, so int8-dynamic equals float32")
            variants.append(q_result)
        except Exception as exc:
            variants[0].notes.append(f"int8 quantization skipped: {type(exc).__name__}: {exc}")

    if onnx:
        variants.extend(_onnx_variants(model, inputs, labels, metric, perturbations, budget,
                                       runs, warmup, top_n, calibration))

    _apply_reference(variants, budget)

    return EdgeReport(variants=variants, budget=budget, device=device,
                      batch_shape=tuple(inputs.shape))


def _onnx_variants(model, inputs, labels, metric, perturbations, budget,
                   runs, warmup, top_n, calibration) -> list[VariantResult]:
    """Export to ONNX and measure fp32 and int8-static variants in ONNX Runtime."""
    from glasstrace.edge_onnx import OnnxModel, export_onnx, quantize_static_int8

    cpu_model = copy.deepcopy(model).cpu().eval()
    x, y = inputs.cpu(), labels.cpu()
    out: list[VariantResult] = []
    try:
        fp32_bytes = export_onnx(cpu_model, x)
    except Exception as exc:
        note_holder = VariantResult("onnx-fp32", 0, 0, 0, None, 0, {}, [])
        note_holder.notes.append(f"ONNX export failed: {type(exc).__name__}: {exc}")
        return [note_holder]

    out.append(_measure_variant("onnx-fp32", OnnxModel(fp32_bytes), cpu_model, x, y, metric,
                                perturbations, budget, runs, warmup, "cpu", top_n))
    try:
        calib = calibration if calibration is not None else x[:64]
        int8_bytes = quantize_static_int8(fp32_bytes, calib)
        out.append(_measure_variant("onnx-int8-static", OnnxModel(int8_bytes), cpu_model, x, y,
                                    metric, perturbations, budget, runs, warmup, "cpu", top_n))
    except Exception as exc:
        out[-1].notes.append(f"int8 static quantization skipped: {type(exc).__name__}: {exc}")
    return out


DRIFT_HINT_THRESHOLD = 0.10


def _drift_hints(variants: list[VariantResult]) -> None:
    """Suggest the fix when a model breaks under sensor gain/offset drift."""
    for v in variants:
        for name, score in v.perturbed_metric.items():
            if name.startswith("thermal_drift") and v.clean_metric - score >= DRIFT_HINT_THRESHOLD:
                v.notes.append(
                    f"{name} costs {v.clean_metric - score:.3f}: the model depends on absolute "
                    "sensor levels. Fix: PerFrameNorm as the first layer + train with "
                    "sensor_augment (see examples/edge_thermal_demo_norm.py)."
                )
                break


def _apply_reference(variants: list[VariantResult], budget: EdgeBudget) -> None:
    """Score converted variants against the float32 baseline and flag regressions."""
    if not variants:
        return
    _drift_hints(variants[:1])
    ref = variants[0].clean_metric
    for v in variants[1:]:
        v.reference_metric = ref
        delta = v.clean_metric - ref
        if delta < -0.02:
            v.notes.append(
                f"conversion changed clean accuracy by {delta:+.3f} vs float32 "
                f"({ref:.3f} -> {v.clean_metric:.3f}); check the quantization backend"
            )
        if budget.max_accuracy_drop is not None:
            v.budget_checks["robustness"] = v.worst_drop <= budget.max_accuracy_drop

