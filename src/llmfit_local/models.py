from dataclasses import dataclass
import json
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from .gguf import GGUFMetadata
from .hardware import HardwareProfile


QUANT_BITS = {
    "FP16": 16.0,
    "Q8_0": 8.5,
    "Q5_K_M": 5.7,
    "Q4_K_M": 4.8,
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float
    use_cases: tuple[str, ...]
    ollama_tag: str
    onnx_repo: str
    min_context: int = 8192
    active_params_b: float | None = None


@dataclass
class FitRecommendation:
    model: str
    params_b: float
    active_params_b: float | None
    use_cases: list[str]
    quantization: str
    required_gb: float
    fit_tier: str  # GPU_FULL | HYBRID | CPU_ONLY
    est_tok_per_sec: str
    runtime_cmd: str
    ollama_tag: str
    disk_warning: bool


@dataclass
class CustomQuantFit:
    quantization: str
    required_gb: float
    fit_tier: str  # GPU_FULL | HYBRID | CPU_ONLY | TOO_LARGE
    est_tok_per_sec: str


@dataclass
class OllamaAuditEntry:
    name: str
    size_gb: float
    fit_tier: str
    note: str


@dataclass
class HuggingFaceModelInfo:
    repo_id: str
    params_b: float
    source: str


@dataclass
class GGUFReport:
    model_name: str
    architecture: str
    quantization: str
    file_size_gb: float
    native_context: int
    target_context: int
    required_gb: float
    fit_tier: str
    est_tok_per_sec: str
    max_gpu_context: int


MODEL_CATALOG: list[ModelSpec] = [
    # Ultra-light & Edge (0.6B - 4B)
    ModelSpec("Qwen 3 0.6B", 0.6, ("fast", "general"), "qwen3:0.6b", "onnx-community/Qwen3-0.6B-ONNX"),
    ModelSpec("Gemma 3 1B", 1.0, ("fast", "general"), "gemma3:1b", "onnx-community/gemma-3-1b-it-ONNX"),
    ModelSpec("Qwen 3 1.7B", 1.7, ("fast", "general", "reasoning"), "qwen3:1.7b", "onnx-community/Qwen3-1.7B-ONNX"),
    ModelSpec("Llama 3.2 3B", 3.2, ("general", "fast"), "llama3.2:3b", "onnx-community/Llama-3.2-3B-Instruct-ONNX"),
    ModelSpec("Phi-4 Mini 3.8B", 3.8, ("general", "coding", "reasoning"), "phi4-mini:3.8b", "microsoft/Phi-4-mini-instruct-onnx"),
    ModelSpec("Qwen 3 4B", 4.0, ("general", "coding", "reasoning", "fast"), "qwen3:4b", "onnx-community/Qwen3-4B-ONNX"),
    ModelSpec("Gemma 3 4B", 4.3, ("general", "chat", "fast"), "gemma3:4b", "onnx-community/gemma-3-4b-it-ONNX"),

    # Mid-range Workhorses (7B - 12B)
    ModelSpec("Qwen 2.5 Coder 7B", 7.6, ("coding", "general"), "qwen2.5-coder:7b", "onnx-community/Qwen2.5-Coder-7B-Instruct-ONNX"),
    ModelSpec("Llama 3.1 8B", 8.0, ("general", "chat"), "llama3.1:8b", "onnx-community/Meta-Llama-3.1-8B-Instruct-ONNX"),
    ModelSpec("DeepSeek-R1 Distill 8B", 8.0, ("reasoning", "coding"), "deepseek-r1:8b", "onnx-community/DeepSeek-R1-Distill-Llama-8B-ONNX"),
    ModelSpec("Qwen 3 8B", 8.2, ("general", "coding", "reasoning"), "qwen3:8b", "onnx-community/Qwen3-8B-ONNX"),
    ModelSpec("Gemma 2 9B", 9.2, ("general", "chat"), "gemma2:9b", "onnx-community/gemma-2-9b-it-ONNX"),
    ModelSpec("Gemma 3 12B", 12.2, ("general", "chat", "reasoning"), "gemma3:12b", "onnx-community/gemma-3-12b-it-ONNX"),

    # High-Capability Dense & MoE Models (14B - 47B)
    ModelSpec("Phi-4 14B", 14.7, ("reasoning", "general", "coding"), "phi4:14b", "microsoft/phi-4-onnx"),
    ModelSpec("Qwen 2.5 Coder 14B", 14.8, ("coding", "reasoning"), "qwen2.5-coder:14b", "onnx-community/Qwen2.5-Coder-14B-Instruct-ONNX"),
    ModelSpec("Qwen 3 14B", 14.8, ("general", "coding", "reasoning"), "qwen3:14b", "onnx-community/Qwen3-14B-ONNX"),
    ModelSpec("DeepSeek-R1 Distill 14B", 14.8, ("reasoning", "coding"), "deepseek-r1:14b", "onnx-community/DeepSeek-R1-Distill-Qwen-14B-ONNX"),
    ModelSpec("Devstral Small 24B", 23.6, ("coding", "reasoning"), "devstral:24b", "onnx-community/Devstral-Small-2505-ONNX"),
    ModelSpec("Mistral Small 3.2 24B", 24.0, ("general", "chat", "coding"), "mistral-small3.2:24b", "onnx-community/Mistral-Small-3.2-24B-Instruct-2506-ONNX"),
    ModelSpec("Gemma 3 27B", 27.4, ("general", "reasoning", "chat"), "gemma3:27b", "onnx-community/gemma-3-27b-it-ONNX"),
    ModelSpec("Qwen 3 30B-A3B (MoE)", 30.5, ("general", "coding", "reasoning", "fast"), "qwen3:30b-a3b", "onnx-community/Qwen3-30B-A3B-ONNX", active_params_b=3.3),
    ModelSpec("Qwen 3 32B", 32.8, ("general", "coding", "reasoning"), "qwen3:32b", "onnx-community/Qwen3-32B-ONNX"),
    ModelSpec("Qwen 2.5 Coder 32B", 32.8, ("coding", "reasoning"), "qwen2.5-coder:32b", "onnx-community/Qwen2.5-Coder-32B-Instruct-ONNX"),
    ModelSpec("DeepSeek-R1 Distill 32B", 32.8, ("reasoning", "coding"), "deepseek-r1:32b", "onnx-community/DeepSeek-R1-Distill-Qwen-32B-ONNX"),
    ModelSpec("Mixtral 8x7B (MoE)", 46.7, ("general", "coding", "chat"), "mixtral:8x7b", "onnx-community/Mixtral-8x7B-Instruct-v0.1-ONNX", active_params_b=12.9),

    # Flagship Large Models (70B+)
    ModelSpec("Llama 3.3 70B", 70.6, ("general", "reasoning", "coding"), "llama3.3:70b", "onnx-community/Llama-3.3-70B-Instruct-ONNX"),
]


def estimate_memory_gb(params_b: float, quant: str, context_tokens: int = 8192) -> float:
    bits = QUANT_BITS.get(quant, 4.8)
    weights_gb = (params_b * bits) / 8.0
    kv_cache_gb = max(0.4, (params_b / 8.0) * (context_tokens / 8192.0) * 0.75)
    runtime_overhead_gb = 0.6
    return round(weights_gb + kv_cache_gb + runtime_overhead_gb, 2)


def estimate_tokens_per_sec(
    params_b: float,
    fit_tier: str,
    cpu_cores: int = 8,
    active_params_b: float | None = None,
) -> str:
    if fit_tier == "TOO_LARGE":
        return "N/A"
    effective_b = active_params_b if active_params_b is not None else params_b
    scale = max(0.25, 8.0 / max(effective_b, 1.0))
    if fit_tier == "GPU_FULL":
        low = max(8, int(round(38 * scale)))
        high = max(low + 5, int(round(65 * scale)))
    elif fit_tier == "HYBRID":
        low = max(4, int(round(14 * scale)))
        high = max(low + 3, int(round(26 * scale)))
    else:
        core_factor = min(1.5, max(0.6, cpu_cores / 8.0))
        low = max(2, int(round(6 * scale * core_factor)))
        high = max(low + 2, int(round(12 * scale * core_factor)))
    return f"{low}-{high} tok/s"


def _classify_fit(req_gb: float, hw: HardwareProfile) -> str:
    usable_vram = max(0.0, hw.vram_gb - 0.8) if hw.vram_gb > 0 else 0.0
    usable_ram = max(1.0, hw.ram_gb * 0.82)
    if usable_vram >= req_gb:
        return "GPU_FULL"
    if usable_vram >= 2.0 and (usable_vram + usable_ram * 0.65) >= req_gb:
        return "HYBRID"
    if usable_ram >= req_gb:
        return "CPU_ONLY"
    return "TOO_LARGE"


def recommend_models(
    hw: HardwareProfile,
    use_case: str | None = None,
    onnx_mode: bool = False,
    context_tokens: int = 8192,
    fit_filter: str | None = None,
    limit: int = 8,
) -> list[FitRecommendation]:
    tier_map = {"gpu": "GPU_FULL", "hybrid": "HYBRID", "cpu": "CPU_ONLY"}
    required_tier = tier_map.get(fit_filter.lower()) if fit_filter else None

    recommendations: list[FitRecommendation] = []
    quants_to_try = ["Q4_K_M"] if onnx_mode else ["Q8_0", "Q5_K_M", "Q4_K_M"]

    for spec in MODEL_CATALOG:
        if use_case and use_case.lower() not in spec.use_cases:
            continue

        chosen: tuple[str, float, str] | None = None
        for quant in quants_to_try:
            req_gb = estimate_memory_gb(spec.params_b, quant, context_tokens)
            fit_tier = _classify_fit(req_gb, hw)
            if fit_tier == "TOO_LARGE":
                continue
            if required_tier and fit_tier != required_tier:
                continue
            chosen = (quant, req_gb, fit_tier)
            break

        if chosen is None:
            continue

        quant, req_gb, fit_tier = chosen
        display_quant = "INT4 (ONNX)" if onnx_mode else quant
        cmd = (
            f"olive run --model {spec.onnx_repo}"
            if onnx_mode
            else f"ollama run {spec.ollama_tag}"
        )

        recommendations.append(
            FitRecommendation(
                model=spec.name,
                params_b=spec.params_b,
                active_params_b=spec.active_params_b,
                use_cases=list(spec.use_cases),
                quantization=display_quant,
                required_gb=req_gb,
                fit_tier=fit_tier,
                est_tok_per_sec=estimate_tokens_per_sec(
                    spec.params_b,
                    fit_tier,
                    hw.cpu_cores,
                    active_params_b=spec.active_params_b,
                ),
                runtime_cmd=cmd,
                ollama_tag=spec.ollama_tag,
                disk_warning=hw.free_disk_gb < (req_gb + 2.0),
            )
        )

    tier_priority = {"GPU_FULL": 0, "HYBRID": 1, "CPU_ONLY": 2}
    recommendations.sort(key=lambda r: (tier_priority[r.fit_tier], -r.params_b))
    return recommendations[:limit]


def evaluate_custom_model(
    params_b: float,
    hw: HardwareProfile,
    context_tokens: int = 8192,
    active_params_b: float | None = None,
) -> list[CustomQuantFit]:
    results: list[CustomQuantFit] = []
    for quant in ("FP16", "Q8_0", "Q5_K_M", "Q4_K_M"):
        req_gb = estimate_memory_gb(params_b, quant, context_tokens)
        fit_tier = _classify_fit(req_gb, hw)
        results.append(
            CustomQuantFit(
                quantization=quant,
                required_gb=req_gb,
                fit_tier=fit_tier,
                est_tok_per_sec=estimate_tokens_per_sec(
                    params_b,
                    fit_tier,
                    hw.cpu_cores,
                    active_params_b=active_params_b,
                ),
            )
        )
    return results


def parse_hf_metadata(repo_id: str, payload: dict) -> HuggingFaceModelInfo | None:
    safetensors = payload.get("safetensors")
    if isinstance(safetensors, dict):
        total = safetensors.get("total")
        if isinstance(total, (int, float)) and total > 0:
            return HuggingFaceModelInfo(
                repo_id=repo_id,
                params_b=round(float(total) / 1e9, 2),
                source="safetensors metadata",
            )
        params_map = safetensors.get("parameters")
        if isinstance(params_map, dict):
            numeric_vals = [float(v) for v in params_map.values() if isinstance(v, (int, float))]
            if numeric_vals:
                return HuggingFaceModelInfo(
                    repo_id=repo_id,
                    params_b=round(sum(numeric_vals) / 1e9, 2),
                    source="safetensors parameters",
                )

    moe_match = re.search(r"(\d+)\s*[xX]\s*(\d+(?:\.\d+)?)\s*[bB]\b", repo_id)
    if moe_match:
        experts = float(moe_match.group(1))
        per_expert = float(moe_match.group(2))
        return HuggingFaceModelInfo(
            repo_id=repo_id,
            params_b=round(experts * per_expert, 2),
            source="repo name MoE pattern",
        )

    size_match = re.search(r"[-_](\d+(?:\.\d+)?)\s*[bB](?:[-_.]|$)", repo_id)
    if size_match:
        return HuggingFaceModelInfo(
            repo_id=repo_id,
            params_b=round(float(size_match.group(1)), 2),
            source="repo name parameter tag",
        )

    return None


def fetch_hf_model_info(repo_id: str) -> HuggingFaceModelInfo | None:
    cleaned = repo_id.strip().strip("/")
    if not cleaned:
        return None
    encoded = urllib.parse.quote(cleaned, safe="/")
    url = f"https://huggingface.co{encoded}"
    req = urllib.request.Request(url, headers={"User-Agent": "llmfit-local/0.1.0"})
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError):
        return None
    return parse_hf_metadata(cleaned, payload)


def format_ollama_modelfile(base_model: str, context_tokens: int = 8192) -> str:
    return (
        f"# Save as Modelfile and run: ollama create {base_model.replace(':', '-')}-ctx -f Modelfile\n"
        f"FROM {base_model}\n"
        f"PARAMETER num_ctx {context_tokens}\n"
    )


def parse_ollama_list(output: str, hw: HardwareProfile) -> list[OllamaAuditEntry]:
    entries: list[OllamaAuditEntry] = []
    for line in output.splitlines()[1:]:
        match = re.match(r"^(\S+)\s+[a-f0-9]+\s+([\d.]+)\s+(GB|MB)\b", line.strip(), re.IGNORECASE)
        if not match:
            continue
        name = match.group(1)
        val = float(match.group(2))
        unit = match.group(3).upper()
        size_gb = round(val if unit == "GB" else val / 1024.0, 2)
        est_runtime_gb = round(size_gb + 1.2, 2)
        fit_tier = _classify_fit(est_runtime_gb, hw)
        if fit_tier == "GPU_FULL":
            note = "Fits completely in VRAM"
        elif fit_tier == "HYBRID":
            note = "Partial GPU/RAM offload required"
        elif fit_tier == "CPU_ONLY":
            note = "Exceeds VRAM; runs on system RAM"
        else:
            note = "Exceeds available memory; consider smaller quant"
        entries.append(OllamaAuditEntry(name=name, size_gb=size_gb, fit_tier=fit_tier, note=note))
    return entries


def audit_ollama_models(hw: HardwareProfile) -> list[OllamaAuditEntry] | None:
    try:
        output = subprocess.check_output(
            ["ollama", "list"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return None
    return parse_ollama_list(output, hw)

def find_max_gpu_context(
    params_b: float,
    quant: str,
    hw: HardwareProfile,
    max_cap: int = 131072,
) -> int:
    usable_vram = max(0.0, hw.vram_gb - 0.8) if hw.vram_gb > 0 else 0.0
    if usable_vram <= 0:
        return 0
    best = 0
    for ctx in (2048, 4096, 8192, 16384, 32768, 65536, 131072):
        if ctx > max_cap:
            break
        if estimate_memory_gb(params_b, quant, ctx) <= usable_vram:
            best = ctx
    return best


def evaluate_gguf_model(
    meta: GGUFMetadata,
    hw: HardwareProfile,
    context_tokens: int | None = None,
) -> GGUFReport:
    target_ctx = context_tokens if context_tokens is not None else min(meta.native_context, 32768)
    kv_cache_gb = max(0.4, (meta.estimated_params_b / 8.0) * (target_ctx / 8192.0) * 0.75)
    required_gb = round(meta.file_size_gb + kv_cache_gb + 0.6, 2)
    fit_tier = _classify_fit(required_gb, hw)
    speed = estimate_tokens_per_sec(meta.estimated_params_b, fit_tier, hw.cpu_cores)
    max_gpu_ctx = find_max_gpu_context(
        meta.estimated_params_b,
        meta.quantization,
        hw,
        max_cap=max(meta.native_context, 32768),
    )
    return GGUFReport(
        model_name=meta.model_name,
        architecture=meta.architecture,
        quantization=meta.quantization,
        file_size_gb=meta.file_size_gb,
        native_context=meta.native_context,
        target_context=target_ctx,
        required_gb=required_gb,
        fit_tier=fit_tier,
        est_tok_per_sec=speed,
        max_gpu_context=max_gpu_ctx,
    )
