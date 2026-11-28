import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from . import __version__
from .gguf import inspect_gguf_file
from .hardware import detect_hardware
from .models import (
    audit_ollama_models,
    evaluate_custom_model,
    evaluate_gguf_model,
    fetch_hf_model_info,
    find_max_gpu_context,
    format_ollama_modelfile,
    recommend_models,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="llmfit",
        description="Inspect local hardware and recommend open-weight LLMs and quantizations that fit.",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--use-case",
        choices=["general", "coding", "reasoning", "chat", "fast"],
        help="Filter recommendations by workload type.",
    )
    parser.add_argument(
        "--fit",
        choices=["gpu", "hybrid", "cpu"],
        help="Only show models matching a specific fit tier (gpu, hybrid, or cpu).",
    )
    parser.add_argument(
        "--onnx",
        action="store_true",
        help="Recommend ONNX INT4 models instead of GGUF / Ollama models.",
    )
    parser.add_argument(
        "--gguf",
        type=Path,
        help="Inspect a local .gguf model file header and check fit/speed on your hardware.",
    )
    parser.add_argument(
        "--params",
        type=float,
        help="Evaluate a custom model size in billions of parameters (e.g. --params 22).",
    )
    parser.add_argument(
        "--active-params",
        type=float,
        help="Active parameters per token in billions for MoE models (e.g. --active-params 3.3).",
    )
    parser.add_argument(
        "--hf",
        type=str,
        help="Inspect a Hugging Face model repo ID (e.g. --hf Qwen/Qwen3-32B).",
    )
    parser.add_argument(
        "--context",
        type=int,
        default=8192,
        help="Target context window in tokens (default: 8192).",
    )
    parser.add_argument(
        "--max-context",
        action="store_true",
        help="Show the maximum context window that fits 100%% inside GPU VRAM.",
    )
    parser.add_argument(
        "--modelfile",
        action="store_true",
        help="Print a ready-to-use Ollama Modelfile configuring num_ctx for the top fitting model.",
    )
    parser.add_argument(
        "--check-ollama",
        action="store_true",
        help="Audit locally installed Ollama models against detected hardware.",
    )
    parser.add_argument(
        "--ram",
        type=float,
        help="Override detected system RAM in GB (e.g. --ram 32).",
    )
    parser.add_argument(
        "--vram",
        type=float,
        help="Override detected GPU VRAM in GB (e.g. --vram 16).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=8,
        help="Maximum number of model recommendations to display (default: 8).",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Output format (default: text).",
    )
    args = parser.parse_args()

    hw = detect_hardware(ram_override_gb=args.ram, vram_override_gb=args.vram)

    if args.check_ollama:
        audit = audit_ollama_models(hw)
        if audit is None:
            print("Error: 'ollama' CLI not found or not running.", file=sys.stderr)
            return 2
        if args.format == "json":
            print(json.dumps({"hardware": asdict(hw), "ollama_models": [asdict(a) for a in audit]}, indent=2))
            return 0
        if not audit:
            print("No local Ollama models found (run `ollama pull <model>` first).")
            return 0
        print(f"{'Installed Model':<28} {'Disk':<9} {'Fit':<10} {'Assessment'}")
        print("-" * 78)
        for item in audit:
            print(f"{item.name:<28} {item.size_gb:>5.1f} GB  {item.fit_tier:<10} {item.note}")
        return 0

    if args.gguf:
        try:
            meta = inspect_gguf_file(args.gguf)
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

        report = evaluate_gguf_model(meta, hw, context_tokens=args.context)
        if args.format == "json":
            print(json.dumps({"hardware": asdict(hw), "gguf": asdict(report)}, indent=2))
            return 0

        gpu_label = f"{hw.gpu_name} ({hw.vram_gb:.1f} GB VRAM)" if hw.gpu_name else "None detected (CPU mode)"
        max_ctx_label = f"{report.max_gpu_context:,} tokens" if report.max_gpu_context > 0 else "N/A (exceeds VRAM)"
        print(f"Hardware:       {hw.ram_gb:.1f} GB RAM | GPU: {gpu_label}")
        print(f"GGUF Model:     {report.model_name} ({report.architecture} | {report.quantization})")
        print(f"File Size:      {report.file_size_gb:.2f} GB | Native Context: {report.native_context:,} tokens")
        print(f"Target Context: {report.target_context:,} tokens | Est. Total Mem: {report.required_gb:.2f} GB")
        print(f"Fit Tier:       {report.fit_tier} | Est. Speed: {report.est_tok_per_sec}")
        print(f"Max GPU Ctx:    {max_ctx_label}")
        return 0

    if args.hf:
        hf_info = fetch_hf_model_info(args.hf)
        if hf_info is None:
            print(
                f"Error: Could not resolve parameter count for Hugging Face repo '{args.hf}'. "
                "Check the repo ID or pass --params <B> directly.",
                file=sys.stderr,
            )
            return 2
        custom_fits = evaluate_custom_model(
            hf_info.params_b,
            hw,
            context_tokens=args.context,
            active_params_b=args.active_params,
        )
        if args.format == "json":
            print(json.dumps({
                "hardware": asdict(hw),
                "huggingface_repo": hf_info.repo_id,
                "params_b": hf_info.params_b,
                "parameter_source": hf_info.source,
                "context_tokens": args.context,
                "quantizations": [asdict(c) for c in custom_fits],
            }, indent=2))
            return 0
        gpu_label = f"{hw.gpu_name} ({hw.vram_gb:.1f} GB VRAM)" if hw.gpu_name else "None detected (CPU mode)"
        print(f"Hardware:    {hw.ram_gb:.1f} GB RAM | GPU: {gpu_label}")
        print(f"HF Model:    {hf_info.repo_id} ({hf_info.params_b:g}B params via {hf_info.source})")
        print(f"Context:     {args.context:,} tokens")
        print("-" * 64)
        print(f"{'Quantization':<14} {'Est. Mem':<12} {'Fit':<12} {'Est. Speed'}")
        print("-" * 64)
        for c in custom_fits:
            print(f"{c.quantization:<14} {c.required_gb:>5.1f} GB     {c.fit_tier:<12} {c.est_tok_per_sec}")
        return 0

    if args.params is not None:
        custom_fits = evaluate_custom_model(
            args.params,
            hw,
            context_tokens=args.context,
            active_params_b=args.active_params,
        )
        if args.format == "json":
            print(json.dumps({
                "hardware": asdict(hw),
                "params_b": args.params,
                "active_params_b": args.active_params,
                "context_tokens": args.context,
                "quantizations": [asdict(c) for c in custom_fits],
            }, indent=2))
            return 0
        gpu_label = f"{hw.gpu_name} ({hw.vram_gb:.1f} GB VRAM)" if hw.gpu_name else "None detected (CPU mode)"
        active_note = f" ({args.active_params:g}B active MoE)" if args.active_params else ""
        print(f"Hardware:     {hw.ram_gb:.1f} GB RAM | GPU: {gpu_label}")
        print(f"Custom Model: {args.params:g}B parameters{active_note} @ {args.context:,} context tokens")
        print("-" * 64)
        print(f"{'Quantization':<14} {'Est. Mem':<12} {'Fit':<12} {'Est. Speed'}")
        print("-" * 64)
        for c in custom_fits:
            max_ctx = find_max_gpu_context(args.params, c.quantization, hw) if args.max_context else 0
            ctx_note = f" (max GPU ctx: {max_ctx:,})" if args.max_context and max_ctx > 0 else ""
            print(f"{c.quantization:<14} {c.required_gb:>5.1f} GB     {c.fit_tier:<12} {c.est_tok_per_sec}{ctx_note}")
        return 0

    recs = recommend_models(
        hw,
        use_case=args.use_case,
        onnx_mode=args.onnx,
        context_tokens=args.context,
        fit_filter=args.fit,
        limit=args.limit,
    )

    if args.modelfile:
        if not recs:
            print("No fitting catalog model found to generate a Modelfile.", file=sys.stderr)
            return 1
        print(format_ollama_modelfile(recs[0].ollama_tag, context_tokens=args.context))
        return 0

    if args.format == "json":
        payload = {
            "hardware": asdict(hw),
            "context_tokens": args.context,
            "recommendations": [asdict(r) for r in recs],
        }
        print(json.dumps(payload, indent=2))
        return 0

    gpu_label = f"{hw.gpu_name} ({hw.vram_gb:.1f} GB VRAM)" if hw.gpu_name else "None detected (CPU mode)"
    print(f"System:   {hw.os_name} ({hw.arch}) | {hw.cpu_cores} CPU cores")
    print(f"Memory:   {hw.ram_gb:.1f} GB RAM | Free Disk: {hw.free_disk_gb:.1f} GB")
    print(f"GPU:      {gpu_label}")
    print("-" * 92)

    if not recs:
        print("No catalog models fit within current memory limits. Try a smaller quantization or --ram/--vram override.")
        return 1

    print(f"{'Model':<23} {'Quant':<12} {'Est. Mem':<10} {'Fit':<10} {'Speed':<14} {'Run Command'}")
    print("-" * 92)
    for r in recs:
        warn = " [!disk]" if r.disk_warning else ""
        if args.max_context and r.fit_tier == "GPU_FULL":
            base_q = "Q4_K_M" if args.onnx else r.quantization
            max_ctx = find_max_gpu_context(r.params_b, base_q, hw)
            if max_ctx > 0:
                warn += f" [max {max_ctx // 1024}k ctx]"
        print(
            f"{r.model:<23} {r.quantization:<12} {r.required_gb:>5.1f} GB   "
            f"{r.fit_tier:<10} {r.est_tok_per_sec:<14} {r.runtime_cmd}{warn}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
