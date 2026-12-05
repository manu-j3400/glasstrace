"""Show a glasstrace profile in a Metaflow card.

Requires Metaflow (``pip install 'glasstrace[metaflow]'``). Inside a step decorated
with ``@card``, either wrap the inference in ``profile_to_card``::

    from glasstrace.metaflow_card import profile_to_card

    @card
    @step
    def infer(self):
        with profile_to_card(self.model, warmup=warmup):
            self.model.generate(**inputs, max_new_tokens=64)

or profile as usual and call ``add_to_card(p)`` afterwards. The card gets the phase
totals, a bar chart of the slowest modules per phase, and a table for each phase,
so a slow inference step shows which layers made it slow right in the run view.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable

import torch.nn as nn

from glasstrace.hooks import Phase
from glasstrace.profiler import ProfileResult, profile
from glasstrace.report import _aggregate

_PHASES = (Phase.PREFILL, Phase.DECODE, Phase.UNKNOWN)


def _summary(result: ProfileResult) -> str:
    events = result.events
    lines = ["## glasstrace: per-layer inference profile", ""]
    if not events:
        lines.append("No events recorded. Was the model run inside the profile block?")
        return "\n".join(lines)

    lines.append(f"Device: `{events[0].device}` · {len(events)} module calls recorded")
    lines.append("")
    for phase in _PHASES:
        phase_events = [e for e in events if e.phase == phase]
        if not phase_events:
            continue
        total = sum(e.duration_ms for e in phase_events)
        line = f"- **{phase.value}**: {total:.2f} ms"
        if phase == Phase.DECODE:
            # Every traced module runs once per generated token.
            first = phase_events[0].module_path
            tokens = sum(1 for e in phase_events if e.module_path == first)
            line += f" over {tokens} tokens ({total / tokens:.2f} ms/token)"
        lines.append(line)
    if result.memory_samples:
        peak = max(s["memory_bytes"] for s in result.memory_samples)
        lines.append(f"- **peak GPU memory allocated**: {peak / 2**20:.1f} MiB")
    return "\n".join(lines)


def _chart_spec(rows_by_phase: dict[Phase, list[dict]], top_n: int) -> dict:
    values = [
        {"phase": phase.value, "module": r["path"], "total_ms": round(r["total_ms"], 4)}
        for phase, rows in rows_by_phase.items()
        for r in rows[:top_n]
    ]
    return {
        "$schema": "https://vega.github.io/schema/vega-lite/v5.json",
        "data": {"values": values},
        "facet": {"row": {"field": "phase", "type": "nominal", "title": None}},
        "resolve": {"scale": {"y": "independent"}},
        "spec": {
            "width": 500,
            "mark": "bar",
            "encoding": {
                "y": {"field": "module", "type": "nominal", "sort": "-x", "title": None},
                "x": {"field": "total_ms", "type": "quantitative", "title": "total ms"},
                "tooltip": [
                    {"field": "module"},
                    {"field": "total_ms", "title": "total ms"},
                ],
            },
        },
    }


def card_components(result: ProfileResult, top_n: int = 10) -> list:
    """The Metaflow card components that describe ``result``."""
    from metaflow.cards import Markdown, Table, VegaChart

    components: list = [Markdown(_summary(result))]
    rows_by_phase = {}
    for phase in _PHASES:
        rows = _aggregate([e for e in result.events if e.phase == phase])
        if rows:
            rows_by_phase[phase] = rows
    if not rows_by_phase:
        return components

    components.append(VegaChart(_chart_spec(rows_by_phase, top_n)))
    for phase, rows in rows_by_phase.items():
        phase_ms = sum(r["total_ms"] for r in rows)
        components.append(Markdown(f"### {phase.value}: slowest {min(top_n, len(rows))} modules"))
        components.append(
            Table(
                [
                    [
                        r["path"],
                        r["module_type"],
                        r["calls"],
                        f"{r['total_ms']:.2f}",
                        f"{r['total_ms'] / r['calls']:.3f}",
                        f"{r['total_ms'] / phase_ms * 100:.1f}%" if phase_ms else "-",
                    ]
                    for r in rows[:top_n]
                ],
                headers=["Module", "Type", "Calls", "Total ms", "Per-call ms", "% of phase"],
            )
        )
    return components


def add_to_card(result: ProfileResult, top_n: int = 10, card_id: str | None = None) -> None:
    """Append the profile to the current step's card (``@card`` or ``@card(id=card_id)``)."""
    from metaflow import current

    target = current.card[card_id] if card_id else current.card
    for component in card_components(result, top_n=top_n):
        target.append(component)


@contextmanager
def profile_to_card(
    model: nn.Module,
    warmup: Callable[[], None] | None = None,
    top_n: int = 10,
    card_id: str | None = None,
):
    """Profile ``model`` inside the block and add the result to the step's card."""
    with profile(model, warmup=warmup) as result:
        yield result
    add_to_card(result, top_n=top_n, card_id=card_id)
