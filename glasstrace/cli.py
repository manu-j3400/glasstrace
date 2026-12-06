"""Command-line interface for glasstrace."""

from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="glasstrace",
        description="Per-layer latency and memory profiler for transformer inference.",
    )
    subparsers = parser.add_subparsers(dest="command")

    profile_parser = subparsers.add_parser(
        "profile",
        help="Profile a HuggingFace model and print a per-layer timing report.",
    )
    profile_parser.add_argument(
        "--model",
        required=True,
        help="HuggingFace model name or local path (e.g. Qwen/Qwen2.5-0.5B)",
    )
    profile_parser.add_argument(
        "--prompt",
        default="The first ten prime numbers are:",
        help="Input prompt to run inference on.",
    )
    profile_parser.add_argument(
        "--max-tokens",
        type=int,
        default=20,
        help="Number of tokens to generate (default: 20).",
    )
    profile_parser.add_argument(
        "--device",
        default=None,
        help="Device to run on: cuda, cpu, mps. Auto-detected if not specified.",
    )
    profile_parser.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="Number of modules to show per section (default: 20).",
    )
    profile_parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip the warmup pass (not recommended on CUDA).",
    )

    edge_parser = subparsers.add_parser(
        "edge",
        help="Evaluate a model for edge deployment: latency, size, robustness, budget.",
    )
    edge_parser.add_argument(
        "--module",
        required=True,
        help="Python file defining load_model() and load_data() -> (inputs, labels).",
    )
    edge_parser.add_argument("--max-latency-ms", type=float, default=None,
                             help="Budget: p95 latency per batch, in ms.")
    edge_parser.add_argument("--max-memory-mb", type=float, default=None,
                             help="Budget: model size (and peak GPU memory), in MB.")
    edge_parser.add_argument("--max-accuracy-drop", type=float, default=None,
                             help="Budget: worst accuracy drop under perturbation (0-1).")
    edge_parser.add_argument("--no-quantize", action="store_true",
                             help="Skip the int8 dynamic-quantization variant.")
    edge_parser.add_argument("--onnx", action="store_true",
                             help="Also evaluate in ONNX Runtime (fp32 + int8 static).")
    edge_parser.add_argument("--runs", type=int, default=30,
                             help="Timed forward passes (default: 30).")
    edge_parser.add_argument("--device", default=None, help="cuda, cpu or mps.")
    edge_parser.add_argument("--html", default=None, help="Write an HTML report here.")
    edge_parser.add_argument("--json", default=None, help="Write a JSON report here.")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    if args.command == "profile":
        _run_profile(args)
    elif args.command == "edge":
        sys.exit(_run_edge(args))


def _load_user_module(path: str):
    import importlib.util
    from pathlib import Path

    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"--module: no such file: {path}")
    spec = importlib.util.spec_from_file_location(p.stem, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for fn in ("load_model", "load_data"):
        if not hasattr(mod, fn):
            raise SystemExit(f"--module: {path} must define {fn}()")
    return mod


def _run_edge(args: argparse.Namespace) -> int:
    from glasstrace.edge import EdgeBudget, evaluate_edge

    mod = _load_user_module(args.module)
    model = mod.load_model()
    inputs, labels = mod.load_data()
    budget = EdgeBudget(
        max_latency_ms=args.max_latency_ms,
        max_memory_mb=args.max_memory_mb,
        max_accuracy_drop=args.max_accuracy_drop,
    )
    report = evaluate_edge(
        model, inputs, labels, budget=budget,
        quantize=not args.no_quantize, runs=args.runs, device=args.device,
        onnx=args.onnx,
    )
    print(report.text())
    if args.html:
        print("HTML report:", report.save_html(args.html))
    if args.json:
        print("JSON report:", report.save_json(args.json))
    # Exit code 1 if any variant with budget checks failed, so CI can gate on it.
    checked = [v for v in report.variants if v.budget_checks]
    return 0 if all(v.passed for v in checked) else 1


def _run_profile(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import glasstrace

    # Resolve device
    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print(f"Loading {args.model} on {device}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    inputs = tokenizer(args.prompt, return_tensors="pt").to(device)

    warmup_fn = None
    if not args.no_warmup:
        def warmup_fn():
            with torch.no_grad():
                model.generate(**inputs, max_new_tokens=5, do_sample=False)

    print("Profiling...")
    with glasstrace.profile(model, warmup=warmup_fn) as p:
        with torch.no_grad():
            model.generate(
                **inputs,
                max_new_tokens=args.max_tokens,
                do_sample=False,
            )

    print(p.report(top_n=args.top_n))


if __name__ == "__main__":
    main()
