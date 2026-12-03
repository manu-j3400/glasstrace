"""Send a glasstrace profile to Sentry as a trace.

Requires the optional ``sentry-sdk`` dependency (``pip install 'glasstrace[sentry]'``)
and an initialized SDK with tracing on (``sentry_sdk.init(dsn=..., traces_sample_rate=1.0)``).
Works with sentry-sdk 2.x and 3.x.

The trace is a breakdown, not a timeline. glasstrace records how long each module's
forward passes took in total, not when each one ran, so every span starts at the same
moment and its length is the real summed time. In Sentry's waterfall that reads as a
bar chart: the longest bar under ``decode`` is the module that cost the most decode time.

Layout::

    glasstrace.profile                      (root; as long as the longest phase)
      prefill   op=glasstrace.phase         (sum of all module time in prefill)
        model.layers.0.mlp.down_proj        op=glasstrace.module, summed over calls
        ...
        other modules (N)                   everything past ``top_n``, summed
      decode    op=glasstrace.phase
        ...
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone

from glasstrace.hooks import ModuleEvent, Phase
from glasstrace.profiler import ProfileResult

_PHASE_ORDER = (Phase.PREFILL, Phase.DECODE, Phase.UNKNOWN)


def _aggregate(events: list[ModuleEvent]) -> dict[Phase, list[dict]]:
    """Group events by phase, then by module path, summing durations (slowest first)."""
    grouped: dict[Phase, dict[str, dict]] = defaultdict(dict)
    for e in events:
        row = grouped[e.phase].setdefault(
            e.module_path,
            {
                "module_path": e.module_path,
                "module_type": e.module_type,
                "device": e.device,
                "calls": 0,
                "total_ms": 0.0,
            },
        )
        row["calls"] += 1
        row["total_ms"] += e.duration_ms
    return {
        phase: sorted(rows.values(), key=lambda r: r["total_ms"], reverse=True)
        for phase, rows in grouped.items()
    }


class _SpanAPI:
    """The few span operations this module needs, for sentry-sdk 2.x and 3.x.

    2.x has transactions with ``op`` and ``set_data``. 3.x streams spans, takes
    ``sentry.op`` as an attribute, and has no public way to set a start time, which
    is why every span here starts "now" and only the end time is chosen.
    """

    def __init__(self):
        import sentry_sdk

        self.sdk = sentry_sdk
        self.legacy = hasattr(sentry_sdk, "start_transaction")
        # 2.x child spans take `description` before ~2.15 and `name` after (where
        # `description` is deprecated).
        self.name_kwarg = "description"
        if self.legacy:
            import inspect

            from sentry_sdk.tracing import Span

            if "name" in inspect.signature(Span.__init__).parameters:
                self.name_kwarg = "name"

    def root(self, name: str, op: str):
        if self.legacy:
            return self.sdk.start_transaction(op=op, name=name)
        return self.sdk.start_span(
            name=name, attributes={"sentry.op": op}, parent_span=None, active=False
        )

    def child(self, parent, name: str, op: str):
        if self.legacy:
            return parent.start_child(op=op, **{self.name_kwarg: name})
        return self.sdk.start_span(
            name=name, attributes={"sentry.op": op}, parent_span=parent, active=False
        )

    def set(self, span, key: str, value) -> None:
        if self.legacy:
            span.set_data(key, value)
        else:
            span.set_attribute(key, value)

    def tag(self, span, key: str, value: str) -> None:
        if self.legacy:
            span.set_tag(key, value)
        else:
            span.set_attribute(key, value)

    def end(self, span, at: datetime) -> None:
        if self.legacy:
            span.finish(end_timestamp=at)
        else:
            span.end(end_timestamp=at)

    @staticmethod
    def started(span) -> datetime:
        return span.start_timestamp


def send_to_sentry(
    result: ProfileResult,
    name: str = "glasstrace.profile",
    top_n: int = 20,
    tags: dict[str, str] | None = None,
):
    """Record ``result`` in Sentry and return the finished root span (or transaction).

    Args:
        result: the object yielded by ``glasstrace.profile``.
        name: name of the root span shown in Sentry.
        top_n: modules kept per phase, by total time. The rest are summed into one
            ``other modules`` span so the module spans still add up to the phase.
        tags: extra tags to set on the root, e.g. ``{"gpu": "A100"}``.
    """
    try:
        api = _SpanAPI()
    except ImportError as exc:  # pragma: no cover - only without the extra installed
        raise ImportError(
            "send_to_sentry needs sentry-sdk: pip install 'glasstrace[sentry]'"
        ) from exc

    by_phase = _aggregate(result.events)

    root = api.root(name, "glasstrace.profile")
    for key, value in (tags or {}).items():
        api.tag(root, key, value)
    api.set(root, "glasstrace.events", len(result.events))
    end_of_root = datetime.now(timezone.utc)

    for phase in _PHASE_ORDER:
        rows = by_phase.get(phase)
        if not rows:
            continue
        phase_span = api.child(root, phase.value, "glasstrace.phase")
        api.set(phase_span, "glasstrace.modules", len(rows))
        api.set(phase_span, "glasstrace.calls", sum(r["calls"] for r in rows))

        kept, rest = rows[:top_n], rows[top_n:]
        child_end = api.started(phase_span)
        for r in kept:
            span = api.child(phase_span, r["module_path"], "glasstrace.module")
            api.set(span, "glasstrace.module_type", r["module_type"])
            api.set(span, "glasstrace.device", r["device"])
            api.set(span, "glasstrace.calls", r["calls"])
            api.set(span, "glasstrace.total_ms", r["total_ms"])
            api.set(span, "glasstrace.avg_ms", r["total_ms"] / r["calls"])
            end = api.started(span) + timedelta(milliseconds=r["total_ms"])
            api.end(span, end)
            child_end = max(child_end, end)
        if rest:
            other_ms = sum(r["total_ms"] for r in rest)
            span = api.child(phase_span, f"other modules ({len(rest)})", "glasstrace.module")
            api.set(span, "glasstrace.calls", sum(r["calls"] for r in rest))
            api.set(span, "glasstrace.total_ms", other_ms)
            end = api.started(span) + timedelta(milliseconds=other_ms)
            api.end(span, end)
            child_end = max(child_end, end)

        phase_ms = sum(r["total_ms"] for r in rows)
        api.set(phase_span, "glasstrace.total_ms", phase_ms)
        # A phase lasts its summed time and never ends before its last child.
        phase_end = max(api.started(phase_span) + timedelta(milliseconds=phase_ms), child_end)
        api.end(phase_span, phase_end)
        end_of_root = max(end_of_root, phase_end)

    api.end(root, end_of_root)
    return root
