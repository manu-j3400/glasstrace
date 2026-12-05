"""Per-layer inference timing for PyTorch Lightning predict, validate and test runs.

Requires Lightning (``pip install 'glasstrace[lightning]'``; works with ``lightning``
or the older ``pytorch_lightning`` package). Add the callback to a Trainer and run
inference as usual::

    from glasstrace.lightning import GlasstraceCallback

    cb = GlasstraceCallback(stages=("predict",))
    trainer = Trainer(callbacks=[cb])
    trainer.predict(model, dataloaders=loader)

    print(cb.results["predict"].report())

Lightning's built-in profilers time trainer hooks and ops; this callback answers the
other question you have at inference time: which layers of the model are slow. Hooks
are attached to the LightningModule when the stage starts and removed when it ends.
The first ``skip_batches`` batches are run but not recorded, so one-time costs (CUDA
context, cuDNN autotuning, lazy init) don't dominate the table.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import torch
import torch.nn as nn
from tabulate import tabulate

from glasstrace.hooks import ModuleTracer
from glasstrace.profiler import ProfileResult
from glasstrace.report import _aggregate

try:  # Lightning 2.x
    from lightning.pytorch.callbacks import Callback
    from lightning.pytorch.utilities import rank_zero_info
except ImportError:  # pragma: no cover - older package name
    try:
        from pytorch_lightning.callbacks import Callback
        from pytorch_lightning.utilities import rank_zero_info
    except ImportError as e:
        raise ImportError(
            "glasstrace.lightning needs Lightning: pip install 'glasstrace[lightning]'"
        ) from e

DEFAULT_TARGET_TYPES: tuple[type[nn.Module], ...] = (
    nn.Linear,
    nn.LayerNorm,
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.Embedding,
)

_STAGES = ("predict", "validate", "test")


class GlasstraceCallback(Callback):
    """Record per-layer timing during Lightning inference stages.

    Args:
        stages: which stages to profile: any of ``"predict"``, ``"validate"``,
            ``"test"``. Training is not profiled; backward passes would mix into
            the forward timings.
        skip_batches: batches to run before recording starts, per stage run.
        top_n: rows per table in the printed report.
        target_types: module types to time. Defaults to Linear, LayerNorm,
            Conv1d/2d/3d and Embedding.
        print_report: print the report on rank 0 when a stage ends.
        html_path: if set, also write an HTML report per stage, with the stage
            name inserted before the extension (``report.html`` becomes
            ``report.predict.html``).
        split_phases: report prefill and decode separately, as
            ``glasstrace.profile`` does. Only meaningful for autoregressive
            text generation; the default is one table of the slowest layers,
            which fits classifiers, encoders, CNNs and the like.

    After a stage ends, ``results[stage]`` holds its ``ProfileResult`` and
    ``batches[stage]`` how many batches were recorded. Validation that runs
    during ``fit`` is profiled each epoch (the sanity check is skipped); the
    result keeps the most recent epoch.
    """

    def __init__(
        self,
        stages: Iterable[str] = ("predict",),
        skip_batches: int = 1,
        top_n: int = 15,
        target_types: tuple[type[nn.Module], ...] | None = None,
        print_report: bool = True,
        html_path: str | None = None,
        split_phases: bool = False,
    ) -> None:
        super().__init__()
        self.stages = tuple(stages)
        unknown = [s for s in self.stages if s not in _STAGES]
        if unknown:
            raise ValueError(f"unknown stage(s) {unknown}; choose from {_STAGES}")
        if skip_batches < 0:
            raise ValueError("skip_batches must be >= 0")
        self.skip_batches = skip_batches
        self.top_n = top_n
        self.target_types = target_types or DEFAULT_TARGET_TYPES
        self.print_report = print_report
        self.html_path = html_path
        self.split_phases = split_phases
        self.results: dict[str, ProfileResult] = {}
        self.batches: dict[str, int] = {}
        self._tracer: ModuleTracer | None = None
        self._seen: int = 0

    def report(self, stage: str = "predict") -> str:
        """Text report for a finished stage."""
        if stage not in self.results:
            return f"glasstrace: no {stage} results recorded."
        result = self.results[stage]
        if self.split_phases:
            return result.report(top_n=self.top_n)
        return layer_report(result, self.batches.get(stage, 0), top_n=self.top_n)

    # -- shared logic -------------------------------------------------------

    def _start(self, stage: str, trainer: Any, pl_module: nn.Module) -> None:
        if stage not in self.stages or getattr(trainer, "sanity_checking", False):
            return
        self._tracer = ModuleTracer(target_types=self.target_types)
        self._tracer.attach(pl_module)
        self._seen = 0

    def _batch_end(self, stage: str, trainer: Any) -> None:
        if self._tracer is None or stage not in self.stages:
            return
        if getattr(trainer, "sanity_checking", False):
            return
        self._seen += 1
        if self._seen == self.skip_batches:
            # Warmup done: drop what was recorded so far.
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._tracer.events.clear()
            self._tracer.memory_samples.clear()

    def _end(self, stage: str, trainer: Any) -> None:
        if self._tracer is None or stage not in self.stages:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        tracer, self._tracer = self._tracer, None
        tracer.detach()
        recorded = max(self._seen - self.skip_batches, 0)
        if recorded == 0:
            # Every batch was a warmup batch; keep none of their timings.
            tracer.events.clear()
            tracer.memory_samples.clear()
        result = ProfileResult(
            events=list(tracer.events), memory_samples=list(tracer.memory_samples)
        )
        self.results[stage] = result
        self.batches[stage] = recorded

        if getattr(trainer, "is_global_zero", True):
            if self.print_report:
                if recorded == 0:
                    rank_zero_info(
                        f"glasstrace: {stage} ran {self._seen} batch(es), all inside "
                        f"skip_batches={self.skip_batches}; nothing recorded."
                    )
                else:
                    rank_zero_info(
                        f"glasstrace: {stage}, {recorded} batch(es) recorded "
                        f"(skipped {self.skip_batches})\n{self.report(stage)}"
                    )
            if self.html_path and recorded:
                result.save_html(_stage_path(self.html_path, stage))

    # -- Lightning hooks ----------------------------------------------------

    def on_predict_start(self, trainer, pl_module):
        self._start("predict", trainer, pl_module)

    def on_predict_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        self._batch_end("predict", trainer)

    def on_predict_end(self, trainer, pl_module):
        self._end("predict", trainer)

    def on_validation_start(self, trainer, pl_module):
        self._start("validate", trainer, pl_module)

    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0
    ):
        self._batch_end("validate", trainer)

    def on_validation_end(self, trainer, pl_module):
        self._end("validate", trainer)

    def on_test_start(self, trainer, pl_module):
        self._start("test", trainer, pl_module)

    def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        self._batch_end("test", trainer)

    def on_test_end(self, trainer, pl_module):
        self._end("test", trainer)


def layer_report(result: ProfileResult, batches: int, top_n: int = 15) -> str:
    """One table of the slowest layers, plus time by layer type."""
    events = result.events
    if not events:
        return "glasstrace: no events recorded."
    total_ms = sum(e.duration_ms for e in events)
    rows = _aggregate(events)[:top_n]
    by_type: dict[str, float] = defaultdict(float)
    for e in events:
        by_type[e.module_type] += e.duration_ms

    header = [
        "glasstrace layer report",
        f"  device: {events[0].device}",
        f"  batches recorded: {batches}",
        f"  layers timed: {len({e.module_path for e in events})}",
        f"  time inside timed layers: {total_ms:.2f} ms"
        + (f" ({total_ms / batches:.2f} ms per batch)" if batches else ""),
    ]
    if result.memory_samples:
        peak = max(s["memory_bytes"] for s in result.memory_samples)
        header.append(f"  peak GPU memory allocated: {peak / 2**20:.1f} MiB")

    table = tabulate(
        [
            {
                "Module": r["path"],
                "Type": r["module_type"],
                "Calls": r["calls"],
                "Total ms": f"{r['total_ms']:.2f}",
                "Per-call ms": f"{r['total_ms'] / r['calls']:.3f}",
                "% of timed": f"{r['total_ms'] / total_ms * 100:.1f}" if total_ms else "-",
            }
            for r in rows
        ],
        headers="keys",
        tablefmt="simple",
    )
    types = tabulate(
        [
            {
                "Type": t,
                "Total ms": f"{ms:.2f}",
                "% of timed": f"{ms / total_ms * 100:.1f}" if total_ms else "-",
            }
            for t, ms in sorted(by_type.items(), key=lambda kv: kv[1], reverse=True)
        ],
        headers="keys",
        tablefmt="simple",
    )
    return (
        "\n".join(header) + f"\n\nSlowest {len(rows)} layers\n{table}\n\nBy layer type\n{types}\n"
    )


def _stage_path(path: str, stage: str) -> str:
    stem, dot, ext = path.rpartition(".")
    if not dot or "/" in ext:
        return f"{path}.{stage}"
    return f"{stem}.{stage}.{ext}"
