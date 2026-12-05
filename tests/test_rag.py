"""RAG request tracing: stage timing, per-layer profiles, and the $vectorSearch helper."""

import time

import pytest
import torch
from transformers import BertConfig, BertModel, GPT2Config, GPT2LMHeadModel

from glasstrace.rag import trace_request, vector_search_stage


def _tiny_encoder():
    cfg = BertConfig(
        vocab_size=100,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    return BertModel(cfg).eval()


def _tiny_lm():
    cfg = GPT2Config(
        vocab_size=100,
        n_positions=64,
        n_embd=32,
        n_layer=2,
        n_head=2,
        bos_token_id=0,
        eos_token_id=0,
    )
    return GPT2LMHeadModel(cfg).eval()


class FakeCollection:
    """Stands in for a pymongo collection: records the pipeline, takes a fixed time."""

    def __init__(self, delay_s=0.02):
        self.delay_s = delay_s
        self.pipelines = []

    def aggregate(self, pipeline):
        self.pipelines.append(pipeline)
        time.sleep(self.delay_s)
        return iter([{"text": "doc one"}, {"text": "doc two"}])


def _run_request(encoder, lm, collection):
    ids = torch.randint(0, 100, (1, 12))
    with trace_request() as t:
        with torch.no_grad():
            with t.stage("embed", model=encoder):
                q = encoder(input_ids=ids).last_hidden_state.mean(dim=1)[0]
            with t.stage("vector_search"):
                docs = list(collection.aggregate([vector_search_stage("idx", "embedding", q)]))
            with t.stage("generate", model=lm):
                lm.generate(ids, max_new_tokens=4, do_sample=False, pad_token_id=0)
    return t, q, docs


def test_stages_are_timed_in_order():
    coll = FakeCollection(delay_s=0.02)
    t, _, docs = _run_request(_tiny_encoder(), _tiny_lm(), coll)

    assert [s.name for s in t.stages] == ["embed", "vector_search", "generate"]
    assert docs == [{"text": "doc one"}, {"text": "doc two"}]
    search = t.stages[1]
    assert search.duration_ms >= 20.0
    assert search.profile is None
    assert t.total_ms == pytest.approx(sum(s.duration_ms for s in t.stages))
    assert sum(r["share"] for r in t.breakdown()) == pytest.approx(1.0)


def test_model_stages_get_layer_profiles():
    t, _, _ = _run_request(_tiny_encoder(), _tiny_lm(), FakeCollection(delay_s=0.0))
    embed, _, gen = t.stages

    embed_paths = {e.module_path for e in embed.profile.events}
    assert "encoder.layer.0.attention.self.query" in embed_paths
    # Layer time is part of the stage, never more than it.
    assert 0 < embed.traced_ms <= embed.duration_ms
    assert 0 < gen.traced_ms <= gen.duration_ms
    # generate() ran a prefill pass and decode passes.
    phases = {e.phase.value for e in gen.profile.events}
    assert {"prefill", "decode"} <= phases


def test_slowest_stage_is_the_search_when_the_search_is_slow():
    t, _, _ = _run_request(_tiny_encoder(), _tiny_lm(), FakeCollection(delay_s=0.5))
    assert t.slowest().name == "vector_search"
    report = t.report()
    assert "Slowest stage: vector_search" in report
    assert "embed: slowest" in report
    assert "untraced time in stage" in report


def test_hooks_are_removed_after_a_stage():
    enc = _tiny_encoder()
    t, _, _ = _run_request(enc, _tiny_lm(), FakeCollection(delay_s=0.0))
    n = len(t.stages[0].profile.events)
    with torch.no_grad():
        enc(input_ids=torch.randint(0, 100, (1, 5)))
    assert len(t.stages[0].profile.events) == n


def test_stage_is_recorded_when_the_block_raises():
    with trace_request() as t:
        with pytest.raises(RuntimeError):
            with t.stage("vector_search"):
                raise RuntimeError("connection refused")
    assert [s.name for s in t.stages] == ["vector_search"]


def test_empty_report():
    with trace_request() as t:
        pass
    assert "no stages" in t.report()


def test_vector_search_stage_shape():
    q = torch.tensor([[0.5, -1.0, 2.0]], dtype=torch.float16)
    stage = vector_search_stage("vector_index", "embedding", q, limit=3)
    assert stage == {
        "$vectorSearch": {
            "index": "vector_index",
            "path": "embedding",
            "queryVector": [0.5, -1.0, 2.0],
            "numCandidates": 60,
            "limit": 3,
        }
    }
    with_filter = vector_search_stage(
        "i", "e", [1, 2], limit=2, num_candidates=10, filter={"lang": "en"}
    )
    assert with_filter["$vectorSearch"]["numCandidates"] == 10
    assert with_filter["$vectorSearch"]["filter"] == {"lang": "en"}
    assert with_filter["$vectorSearch"]["queryVector"] == [1.0, 2.0]
