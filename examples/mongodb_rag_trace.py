"""Trace one RAG request against MongoDB Atlas Vector Search.

Splits the request into embed -> vector_search -> generate and shows which stage
is slow, with per-layer detail for the two model stages.

Needs: pip install glasstrace pymongo
       an Atlas cluster (or Atlas local deployment) with a collection whose
       documents have a `text` field and an `embedding` field of
       all-MiniLM-L6-v2 vectors (384 dims), plus a vector index on `embedding`.

    MONGODB_URI="mongodb+srv://..." python examples/mongodb_rag_trace.py "your question"
"""

import os
import sys

import torch
from pymongo import MongoClient
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from glasstrace.rag import trace_request, vector_search_stage

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DB, COLLECTION, INDEX = "rag", "docs", "vector_index"


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    return summed / mask.sum(dim=1).clamp(min=1e-9)


def main() -> None:
    question = sys.argv[1] if len(sys.argv) > 1 else "How do I create a vector search index?"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    embed_tok = AutoTokenizer.from_pretrained(EMBED_MODEL)
    encoder = AutoModel.from_pretrained(EMBED_MODEL).to(device).eval()
    gen_tok = AutoTokenizer.from_pretrained(GEN_MODEL)
    llm = AutoModelForCausalLM.from_pretrained(GEN_MODEL).to(device).eval()
    collection = MongoClient(os.environ["MONGODB_URI"])[DB][COLLECTION]

    def run(trace):
        with torch.no_grad():
            with trace.stage("embed", model=encoder):
                enc = embed_tok(question, return_tensors="pt").to(device)
                out = encoder(**enc)
                query_vector = mean_pool(out.last_hidden_state, enc["attention_mask"])[0]
                query_vector = torch.nn.functional.normalize(query_vector, dim=0)

            with trace.stage("vector_search"):
                docs = list(
                    collection.aggregate(
                        [
                            vector_search_stage(INDEX, "embedding", query_vector, limit=4),
                            {"$project": {"_id": 0, "text": 1}},
                        ]
                    )
                )

            with trace.stage("generate", model=llm):
                context = "\n\n".join(d["text"] for d in docs)
                messages = [
                    {
                        "role": "user",
                        "content": f"Answer using this context:\n{context}\n\nQuestion: {question}",
                    }
                ]
                prompt = gen_tok.apply_chat_template(
                    messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
                ).to(device)
                answer_ids = llm.generate(**prompt, max_new_tokens=64, do_sample=False)
        prompt_len = prompt["input_ids"].shape[1]
        return gen_tok.decode(answer_ids[0, prompt_len:], skip_special_tokens=True)

    # Warm up once (CUDA init, first connection, index cache), then trace a fresh request.
    with trace_request() as warm:
        run(warm)
    with trace_request() as t:
        answer = run(t)

    print(t.report())
    print("\nAnswer:", answer)


if __name__ == "__main__":
    main()
