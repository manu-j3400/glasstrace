"""Profile an LLM step and see the per-layer breakdown in the step's Metaflow card.

pip install 'glasstrace[metaflow]'
python examples/metaflow_card_flow.py run
python examples/metaflow_card_flow.py card view generate
"""

from metaflow import FlowSpec, card, step


class GlasstraceCardFlow(FlowSpec):
    @step
    def start(self):
        self.next(self.generate)

    @card
    @step
    def generate(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from glasstrace.metaflow_card import profile_to_card

        name = "Qwen/Qwen2.5-0.5B"
        tokenizer = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name).eval()
        inputs = tokenizer("Explain a KV cache in one sentence.", return_tensors="pt")

        def warmup():
            model.generate(**inputs, max_new_tokens=2, do_sample=False)

        with profile_to_card(model, warmup=warmup), torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
        self.text = tokenizer.decode(out[0], skip_special_tokens=True)
        self.next(self.end)

    @step
    def end(self):
        print(self.text)


if __name__ == "__main__":
    GlasstraceCardFlow()
