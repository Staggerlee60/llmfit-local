from dataclasses import dataclass
from pathlib import Path
import re
import struct

GGUF_MAGIC = b"GGUF"

GGUF_FILE_TYPES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    28: "IQ4_NL",
    29: "IQ3_S",
    30: "IQ2_S",
    31: "IQ4_XS",
}

_SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}


@dataclass
class GGUFMetadata:
    path: str
    architecture: str
    model_name: str
    quantization: str
    file_size_gb: float
    native_context: int
    estimated_params_b: float


def _read_exact(f, size: int) -> bytes:
    buf = f.read(size)
    if len(buf) != size:
        raise ValueError("Unexpected EOF while parsing GGUF header.")
    return buf


def _read_string(f) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    if length > 1_000_000:
        raise ValueError("Invalid GGUF string length.")
    return _read_exact(f, length).decode("utf-8", errors="replace")


def _read_value(f, vtype: int):
    if vtype in _SCALAR_FORMATS:
        fmt, size = _SCALAR_FORMATS[vtype]
        return struct.unpack(fmt, _read_exact(f, size))[0]
    if vtype == 8:  # STRING
        return _read_string(f)
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if count > 500_000:
            raise ValueError("Invalid GGUF array length.")
        return [_read_value(f, elem_type) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def inspect_gguf_file(gguf_path: Path, max_kv_entries: int = 256) -> GGUFMetadata:
    if not gguf_path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {gguf_path}")

    file_size_gb = round(gguf_path.stat().st_size / (1024**3), 2)
    kv: dict[str, object] = {}

    with gguf_path.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a valid GGUF file (bad magic bytes: {magic!r}).")

        version, _tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
        if version < 2 or version > 3:
            raise ValueError(f"Unsupported GGUF version: {version}")

        for _ in range(min(kv_count, max_kv_entries)):
            key = _read_string(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            kv[key] = _read_value(f, vtype)

    arch = str(kv.get("general.architecture", "llama"))
    model_name = str(kv.get("general.name", gguf_path.stem))

    raw_ftype = kv.get("general.file_type")
    if isinstance(raw_ftype, int) and raw_ftype in GGUF_FILE_TYPES:
        quant = GGUF_FILE_TYPES[raw_ftype]
    else:
        q_match = re.search(r"(F32|F16|Q[2-8]_[0-9K_SML]+|IQ[1-4]_[A-Z]+)", gguf_path.name, re.IGNORECASE)
        quant = q_match.group(1).upper() if q_match else "Q4_K_M"

    ctx_val = kv.get(f"{arch}.context_length")
    native_ctx = int(ctx_val) if isinstance(ctx_val, int) and ctx_val > 0 else 8192

    param_match = re.search(r"(\d+(?:\.\d+)?)\s*[bB]\b", f"{model_name} {gguf_path.stem}")
    if param_match:
        est_params_b = float(param_match.group(1))
    else:
        bits_guess = 16.0 if quant in {"F16", "FP16"} else (8.5 if quant == "Q8_0" else 4.8)
        est_params_b = round(max(0.5, (file_size_gb * 8.0) / bits_guess), 2)

    return GGUFMetadata(
        path=str(gguf_path),
        architecture=arch,
        model_name=model_name,
        quantization=quant,
        file_size_gb=file_size_gb,
        native_context=native_ctx,
        estimated_params_b=est_params_b,
    )
