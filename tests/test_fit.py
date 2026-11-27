from llmfit_local.hardware import HardwareProfile
from llmfit_local.models import (
    estimate_memory_gb,
    estimate_tokens_per_sec,
    evaluate_custom_model,
    format_ollama_modelfile,
    parse_hf_metadata,
    parse_ollama_list,
    recommend_models,
)


def test_high_vram_gpu_fits_large_models():
    hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        cpu_cores=16,
        ram_gb=64.0,
        gpu_name="NVIDIA RTX 4090",
        vram_gb=24.0,
        unified_memory=False,
        free_disk_gb=200.0,
    )
    recs = recommend_models(hw, use_case="coding")
    assert recs
    assert recs[0].fit_tier == "GPU_FULL"
    assert "tok/s" in recs[0].est_tok_per_sec
    assert any("Qwen 2.5 Coder" in r.model for r in recs)


def test_cpu_only_laptop_recommends_fitting_models():
    hw = HardwareProfile(
        os_name="Windows",
        arch="AMD64",
        cpu_cores=8,
        ram_gb=14.0,
        gpu_name=None,
        vram_gb=0.0,
        unified_memory=False,
        free_disk_gb=80.0,
    )
    recs = recommend_models(hw)
    assert recs
    assert all(r.fit_tier == "CPU_ONLY" for r in recs)
    assert all(r.required_gb <= hw.ram_gb * 0.82 for r in recs)
    assert any(r.quantization == "Q4_K_M" for r in recs)


def test_onnx_mode_outputs_onnx_commands():
    hw = HardwareProfile(
        os_name="Windows",
        arch="AMD64",
        cpu_cores=12,
        ram_gb=32.0,
        gpu_name="NVIDIA RTX 4070",
        vram_gb=12.0,
        unified_memory=False,
        free_disk_gb=100.0,
    )
    recs = recommend_models(hw, onnx_mode=True)
    assert recs
    assert all(r.quantization == "INT4 (ONNX)" for r in recs)
    assert all(r.runtime_cmd.startswith("olive run --model ") for r in recs)


def test_memory_estimation_scales_with_quant_bits():
    q4 = estimate_memory_gb(8.0, "Q4_K_M")
    q8 = estimate_memory_gb(8.0, "Q8_0")
    fp16 = estimate_memory_gb(8.0, "FP16")
    assert q4 < q8 < fp16


def test_custom_model_evaluation_across_quants():
    hw = HardwareProfile(
        os_name="Windows",
        arch="AMD64",
        cpu_cores=16,
        ram_gb=32.0,
        gpu_name="NVIDIA RTX 4080",
        vram_gb=16.0,
        unified_memory=False,
        free_disk_gb=120.0,
    )
    fits = evaluate_custom_model(22.0, hw, context_tokens=16384)
    by_quant = {f.quantization: f for f in fits}
    assert by_quant["FP16"].fit_tier == "TOO_LARGE"
    assert by_quant["Q4_K_M"].fit_tier in {"GPU_FULL", "HYBRID"}


def test_parse_ollama_list_audits_installed_models():
    hw = HardwareProfile(
        os_name="Linux",
        arch="x86_64",
        cpu_cores=8,
        ram_gb=16.0,
        gpu_name="NVIDIA RTX 3060",
        vram_gb=12.0,
        unified_memory=False,
        free_disk_gb=100.0,
    )
    sample_output = (
        "NAME                    ID              SIZE      MODIFIED\n"
        "qwen2.5-coder:7b        2b0496514337    4.7 GB    2 days ago\n"
        "llama3.3:70b            a6ff4748b39a    42.0 GB   5 days ago\n"
    )
    audit = parse_ollama_list(sample_output, hw)
    assert len(audit) == 2
    assert audit[0].fit_tier == "GPU_FULL"
    assert audit[1].fit_tier == "TOO_LARGE"


def test_moe_active_params_boosts_speed_estimate():
    dense_speed = estimate_tokens_per_sec(30.5, "GPU_FULL")
    moe_speed = estimate_tokens_per_sec(30.5, "GPU_FULL", active_params_b=3.3)
    dense_low = int(dense_speed.split("-")[0])
    moe_low = int(moe_speed.split("-")[0])
    assert moe_low > dense_low


def test_parse_hf_metadata_safetensors_and_fallback():
    sf_info = parse_hf_metadata("Qwen/Qwen3-32B", {"safetensors": {"total": 32760000000}})
    assert sf_info is not None
    assert sf_info.params_b == 32.76

    name_info = parse_hf_metadata("mistralai/Mixtral-8x7B-Instruct-v0.1", {})
    assert name_info is not None
    assert name_info.params_b == 56.0


def test_fit_filter_restricts_to_gpu_full():
    hw = HardwareProfile(
        os_name="Windows",
        arch="AMD64",
        cpu_cores=16,
        ram_gb=64.0,
        gpu_name="NVIDIA RTX 4060",
        vram_gb=8.0,
        unified_memory=False,
        free_disk_gb=100.0,
    )
    recs = recommend_models(hw, fit_filter="gpu")
    assert recs
    assert all(r.fit_tier == "GPU_FULL" for r in recs)


def test_format_ollama_modelfile():
    mf = format_ollama_modelfile("qwen3:14b", context_tokens=32768)
    assert "FROM qwen3:14b" in mf
    assert "PARAMETER num_ctx 32768" in mf
