"""Split one RAG request into stages and see which one is slow.

A retrieval-augmented request usually has three parts: embed the query, run a
vector search, and generate an answer. When it's slow, the database often gets
the blame even when most of the time went into the embedding model. This module
times each stage of one request and, for stages that run a PyTorch model, adds
glasstrace's per-layer breakdown::

    from glasstrace.rag import trace_request, vector_search_stage

    with trace_request() as t:
        with t.stage("embed", model=encoder):
            query_vector = embed(question)
        with t.stage("vector_search"):
            docs = list(collection.aggregate([
                vector_search_stage("vector_index", "embedding", query_vector, limit=5),
                {"$project": {"text": 1, "_id": 0}},
            ]))
        with t.stage("generate", model=llm):
            answer = llm.generate(**prompt_inputs, max_new_tokens=128)

    print(t.report())

Stage times are wall-clock, with a CUDA synchronize at each boundary so GPU work
is charged to the stage that launched it. Per-layer times cover the modules
glasstrace hooks (Linear and LayerNorm); the rest of a model stage (attention
math, tokenization, pooling, Python overhead) is reported as untraced time.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator, Sequence

import torch
import torch.nn as nn
from tabulate import tabulate

from glasstrace.profiler import ProfileResult, profile
from glasstrace.report import _aggregate


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@dataclass
class Stage:
    """One timed stage of a request."""

    name: str
    duration_ms: float
    profile: ProfileResult | None = None

    @property
    def traced_ms(self) -> float:
        """Time spent inside the layers glasstrace hooked (0 for non-model stages)."""
        if self.profile is None:
            return 0.0
        return sum(e.duration_ms for e in self.profile.events)


@dataclass
class RequestTrace:
    """The stages of one request, in the order they ran."""

    stages: list[Stage] = field(default_factory=list)

    @contextmanager
    def stage(self, name: str, model: nn.Module | None = None) -> Iterator[None]:
        """Time the block as stage ``name``; pass ``model`` to also profile its layers."""
        _sync()
        start = time.perf_counter()
        result = None
        try:
            if model is not None:
                with profile(model) as result:
                    yield
                    _sync()
            else:
                yield
                _sync()
        finally:
            duration_ms = (time.perf_counter() - start) * 1000.0
            self.stages.append(Stage(name, duration_ms, result))

    @property
    def total_ms(self) -> float:
        return sum(s.duration_ms for s in self.stages)

    def breakdown(self) -> list[dict]:
        """One row per stage: name, ms, share of the request, and traced layer time."""
        total = self.total_ms
        return [
            {
                "stage": s.name,
                "ms": s.duration_ms,
                "share": s.duration_ms / total if total else 0.0,
                "traced_layer_ms": s.traced_ms if s.profile is not None else None,
            }
            for s in self.stages
        ]

    def slowest(self) -> Stage | None:
        return max(self.stages, key=lambda s: s.duration_ms, default=None)

    def report(self, top_n: int = 5) -> str:
        """Text report: the stage table, then the slowest layers of each model stage."""
        if not self.stages:
            return "glasstrace RAG trace: no stages recorded."

        rows = [
            {
                "Stage": r["stage"],
                "ms": f"{r['ms']:.2f}",
                "% of request": f"{r['share'] * 100:.1f}",
                "Traced layers ms": "-"
                if r["traced_layer_ms"] is None
                else f"{r['traced_layer_ms']:.2f}",
            }
            for r in self.breakdown()
        ]
        lines = [
            f"glasstrace RAG trace: {self.total_ms:.2f} ms total",
            "",
            tabulate(rows, headers="keys", tablefmt="simple"),
        ]
        slowest = self.slowest()
        if slowest is not None:
            lines += ["", f"Slowest stage: {slowest.name}"]

        for s in self.stages:
            if s.profile is None or not s.profile.events:
                continue
            layer_rows = _aggregate(s.profile.events)[:top_n]
            untraced = max(s.duration_ms - s.traced_ms, 0.0)
            lines += [
                "",
                f"{s.name}: slowest {len(layer_rows)} layers "
                f"(untraced time in stage: {untraced:.2f} ms)",
                tabulate(
                    [
                        {
                            "Module": r["path"],
                            "Type": r["module_type"],
                            "Calls": r["calls"],
                            "Total ms": f"{r['total_ms']:.2f}",
                            "% of stage": f"{r['total_ms'] / s.duration_ms * 100:.1f}"
                            if s.duration_ms
                            else "-",
                        }
                        for r in layer_rows
                    ],
                    headers="keys",
                    tablefmt="simple",
                ),
            ]
        return "\n".join(lines)


@contextmanager
def trace_request() -> Iterator[RequestTrace]:
    """Collect the stages of one request. See the module docstring for an example."""
    yield RequestTrace()


def vector_search_stage(
    index: str,
    path: str,
    query_vector: Sequence[float] | torch.Tensor,
    limit: int = 5,
    num_candidates: int | None = None,
    filter: dict | None = None,
) -> dict:
    """Build a MongoDB Atlas ``$vectorSearch`` aggregation stage.

    ``num_candidates`` defaults to 20x ``limit`` (MongoDB recommends 10-20x for
    approximate search). A tensor ``query_vector`` is flattened to a list of floats.
    """
    if isinstance(query_vector, torch.Tensor):
        query_vector = query_vector.detach().to("cpu", torch.float32).flatten().tolist()
    else:
        query_vector = [float(x) for x in query_vector]
    stage: dict = {
        "index": index,
        "path": path,
        "queryVector": query_vector,
        "numCandidates": num_candidates if num_candidates is not None else limit * 20,
        "limit": limit,
    }
    if filter is not None:
        stage["filter"] = filter
    return {"$vectorSearch": stage}
