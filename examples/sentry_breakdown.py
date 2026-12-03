"""Profile a small model and send the per-layer breakdown to Sentry.

    pip install 'glasstrace[sentry]'
    SENTRY_DSN=https://...@....ingest.sentry.io/... python examples/sentry_breakdown.py

In Sentry, open Performance (or Traces) and find the "glasstrace.profile"
transaction: each phase is a span, and the slowest modules are its children.
"""

import os

import sentry_sdk
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import glasstrace
from glasstrace.sentry import send_to_sentry

sentry_sdk.init(dsn=os.environ["SENTRY_DSN"], traces_sample_rate=1.0)

model_name = "sshleifer/tiny-gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name).eval()
inputs = tokenizer("Where does the time go?", return_tensors="pt")


def warmup():
    model.generate(**inputs, max_new_tokens=2, do_sample=False)


with glasstrace.profile(model, warmup=warmup) as p, torch.no_grad():
    model.generate(**inputs, max_new_tokens=16, do_sample=False)

send_to_sentry(p, name=f"glasstrace {model_name}", tags={"device": "cpu"})
sentry_sdk.flush()
print(p.report(top_n=10))
