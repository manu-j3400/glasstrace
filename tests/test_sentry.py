"""send_to_sentry turns a profile into a root span with phase and module children."""

from datetime import datetime

import pytest
import torch
import torch.nn as nn

import glasstrace
from glasstrace.hooks import ModuleEvent, Phase
from glasstrace.profiler import ProfileResult

sentry_sdk = pytest.importorskip("sentry_sdk")
from glasstrace.sentry import send_to_sentry  # noqa: E402


@pytest.fixture
def sent(monkeypatch):
    """Initialize the SDK with an in-memory transport; return a function that
    flushes and gives back every sent span in one shape for sentry-sdk 2.x and 3.x."""
    monkeypatch.setenv("SENTRY_AGENT_HINTS", "0")
    envelopes = []

    class MemoryTransport(sentry_sdk.transport.Transport):
        def capture_envelope(self, envelope):
            envelopes.append(envelope)

    sentry_sdk.init(
        dsn="https://key@example.invalid/1", traces_sample_rate=1.0, transport=MemoryTransport()
    )

    def spans():
        sentry_sdk.flush()
        out = []
        for env in envelopes:
            for item in env.items:
                payload = item.payload.json
                if item.type == "transaction":  # sentry-sdk 2.x
                    trace = payload["contexts"]["trace"]
                    out.append(
                        {
                            "name": payload["transaction"],
                            "op": trace["op"],
                            "id": trace["span_id"],
                            "parent": None,
                            "start": _ts(payload["start_timestamp"]),
                            "end": _ts(payload["timestamp"]),
                            "data": {**trace.get("data", {}), **payload.get("tags", {})},
                        }
                    )
                    out += [
                        {
                            "name": s["description"],
                            "op": s["op"],
                            "id": s["span_id"],
                            "parent": s.get("parent_span_id"),
                            "start": _ts(s["start_timestamp"]),
                            "end": _ts(s["timestamp"]),
                            "data": s.get("data", {}),
                        }
                        for s in payload["spans"]
                    ]
                elif item.type == "span":  # sentry-sdk 3.x span streaming
                    for s in payload["items"]:
                        attrs = {k: v["value"] for k, v in s["attributes"].items()}
                        out.append(
                            {
                                "name": s["name"],
                                "op": attrs.get("sentry.op"),
                                "id": s["span_id"],
                                "parent": None if s["is_segment"] else s.get("parent_span_id"),
                                "start": s["start_timestamp"],
                                "end": s["end_timestamp"],
                                "data": attrs,
                            }
                        )
        return out

    yield spans
    sentry_sdk.get_client().close()


def _ts(value):
    """sentry-sdk 2.x sends ISO strings, 3.x sends epoch seconds."""
    if isinstance(value, str):
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    return value


def _event(path, phase, ms, typ="Linear"):
    return ModuleEvent(path, typ, (1, 4, 8), (1, 4, 8), ms, "cpu", phase)


def _ms(span):
    return (span["end"] - span["start"]) * 1000


def test_breakdown_spans_and_durations(sent):
    result = ProfileResult(
        events=[
            _event("a", Phase.PREFILL, 3.0),
            _event("b", Phase.PREFILL, 1.0),
            _event("a", Phase.DECODE, 0.5),
            _event("a", Phase.DECODE, 0.5),
            _event("c", Phase.DECODE, 2.0),
        ]
    )
    send_to_sentry(result, name="unit", tags={"gpu": "none"})
    spans = sent()

    [root] = [s for s in spans if s["parent"] is None]
    assert root["name"] == "unit"
    assert root["op"] == "glasstrace.profile"
    assert root["data"]["gpu"] == "none"

    phases = {s["name"]: s for s in spans if s["op"] == "glasstrace.phase"}
    assert set(phases) == {"prefill", "decode"}
    assert all(p["parent"] == root["id"] for p in phases.values())
    assert _ms(phases["prefill"]) == pytest.approx(4.0, abs=0.05)
    assert _ms(phases["decode"]) == pytest.approx(3.0, abs=0.05)

    decode = {s["name"]: s for s in spans if s["parent"] == phases["decode"]["id"]}
    assert set(decode) == {"a", "c"}
    assert _ms(decode["c"]) == pytest.approx(2.0, abs=0.01)
    assert _ms(decode["a"]) == pytest.approx(1.0, abs=0.01)
    assert decode["a"]["data"]["glasstrace.calls"] == 2

    # every span ends within its parent, and the root covers everything
    by_id = {s["id"]: s for s in spans}
    for s in spans:
        if s["parent"]:
            assert s["end"] <= by_id[s["parent"]]["end"] + 1e-6
    assert root["end"] >= max(s["end"] for s in spans) - 1e-6


def test_top_n_folds_the_rest_into_one_span(sent):
    result = ProfileResult(events=[_event(f"m{i}", Phase.PREFILL, float(i + 1)) for i in range(5)])
    send_to_sentry(result, top_n=2)
    modules = {s["name"]: s for s in sent() if s["op"] == "glasstrace.module"}

    assert set(modules) == {"m4", "m3", "other modules (3)"}
    assert _ms(modules["other modules (3)"]) == pytest.approx(1 + 2 + 3, abs=0.01)


def test_real_profile_round_trip(sent):
    model = nn.Sequential(nn.Linear(8, 16), nn.LayerNorm(16), nn.Linear(16, 4))
    with glasstrace.profile(model) as p:
        model(torch.randn(1, 3, 8))
    send_to_sentry(p)

    modules = {s["name"] for s in sent() if s["op"] == "glasstrace.module"}
    assert modules == {"0", "1", "2"}
