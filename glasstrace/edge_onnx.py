"""ONNX Runtime backend for glasstrace edge.

Small boards (Raspberry Pi, Jetson, most NPUs) usually run models through
ONNX Runtime or a runtime that starts from ONNX, not through PyTorch. This
module exports a PyTorch model to ONNX, optionally quantizes it to full int8
with static (calibrated) quantization, which covers Conv layers unlike
PyTorch dynamic quantization, and wraps the result so `evaluate_edge` can
measure it like any other variant.

Needs the optional extra:  pip install "glasstrace[edge]"
"""

from __future__ import annotations

import io
import json
import logging
import os
import tempfile
import warnings
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn


def _require_ort():
    try:
        import onnxruntime as ort  # noqa: F401
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            'ONNX Runtime backend needs the edge extra: pip install "glasstrace[edge]"'
        ) from exc
    return ort


def export_onnx(model: nn.Module, sample: torch.Tensor, opset: int = 17) -> bytes:
    """Export a model to ONNX bytes with a dynamic batch dimension."""
    buf = io.BytesIO()
    model = model.cpu().eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            model,
            (sample.cpu()[:1],),
            buf,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
            opset_version=opset,
            dynamo=False,
        )
    return buf.getvalue()


def quantize_static_int8(onnx_bytes: bytes, calibration: torch.Tensor) -> bytes:
    """Full int8 static quantization (QDQ format), calibrated on real inputs.

    Weights are int8 per-channel, activations uint8, with scales computed from
    `calibration` (a batch of representative inputs, e.g. 32-128 real frames).
    """
    _require_ort()
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    calib = calibration.detach().cpu().numpy().astype(np.float32)

    class _Reader(CalibrationDataReader):
        def __init__(self):
            self._it = iter({"input": calib[i : i + 1]} for i in range(len(calib)))

        def get_next(self):
            return next(self._it, None)

    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "fp32.onnx"), os.path.join(d, "int8.onnx")
        with open(src, "wb") as f:
            f.write(onnx_bytes)
        root = logging.getLogger()
        prev_level = root.level
        root.setLevel(logging.ERROR)  # ORT logs "consider pre-processing" warnings to root
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                quantize_static(
                    src,
                    dst,
                    _Reader(),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=True,
                )
        finally:
            root.setLevel(prev_level)
        with open(dst, "rb") as f:
            return f.read()


class OnnxModel(nn.Module):
    """Runs an ONNX model through ONNX Runtime behind a torch-style forward().

    `evaluate_edge` treats it like any other model: it times forward(), feeds
    it perturbed inputs and reads `onnx_size_mb` for the size check.
    """

    def __init__(self, onnx_bytes: bytes, providers: list[str] | None = None, threads: int = 0):
        super().__init__()
        ort = _require_ort()
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        opts.log_severity_level = 3
        self._bytes = onnx_bytes
        self._providers = providers or ["CPUExecutionProvider"]
        self._session = ort.InferenceSession(onnx_bytes, opts, providers=self._providers)
        self._input = self._session.get_inputs()[0].name
        self.onnx_size_mb = len(onnx_bytes) / 1e6

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        arr = x.detach().cpu().numpy().astype(np.float32)
        out = self._session.run(None, {self._input: arr})[0]
        return torch.from_numpy(out)

    def slowest_nodes(self, x: torch.Tensor, top_n: int = 8) -> list[dict]:
        """Per-operator timing from ONNX Runtime's built-in profiler."""
        ort = _require_ort()
        with tempfile.TemporaryDirectory() as d:
            opts = ort.SessionOptions()
            opts.enable_profiling = True
            opts.profile_file_prefix = os.path.join(d, "glasstrace")
            opts.log_severity_level = 3
            sess = ort.InferenceSession(self._bytes, opts, providers=self._providers)
            sess.run(None, {self._input: x.detach().cpu().numpy().astype(np.float32)})
            with open(sess.end_profiling()) as f:
                events = json.load(f)

        per_node: dict[str, dict] = defaultdict(lambda: {"us": 0.0, "op": ""})
        for e in events:
            if e.get("cat") != "Node" or not e.get("name", "").endswith("_kernel_time"):
                continue
            name = e["name"][: -len("_kernel_time")]
            per_node[name]["us"] += float(e.get("dur", 0))
            per_node[name]["op"] = e.get("args", {}).get("op_name", "")

        total = sum(v["us"] for v in per_node.values()) or 1.0
        rows = sorted(per_node.items(), key=lambda kv: kv[1]["us"], reverse=True)[:top_n]
        return [
            {
                "Layer": name,
                "Type": v["op"],
                "ms": round(v["us"] / 1000.0, 3),
                "% of hooked": round(v["us"] / total * 100, 1),
                "Output": "-",
            }
            for name, v in rows
        ]
