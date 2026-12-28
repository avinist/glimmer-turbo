#!/usr/bin/env python3
"""
Convert OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored abliteration_edit.safetensors
into a rank-1 GGUF LoRA adapter matched to a Meta Muse-Glimmer-1.5-30B INT4 Q4_K GGUF.

Math (per edited tensor W with shape [out_features, in_features]):
    W' = (I - s * v * v^T) @ W = W + (-s * v) @ (v^T @ W)
    B  = -s * v        (GGML ne = [1, out_features], F32)
    A  = v^T @ W       (GGML ne = [in_features, 1], F32)

Using F32 rank-1 tensors hits glimmer-turbo's fused Q4_U + LoRA CUDA kernel directly
while keeping Meta's uniform Q4_U weights completely unmodified.

Usage:
    python3 make_abliteration_lora.py \
        --gguf /path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
        --edit /path/to/abliteration_edit.safetensors \
        --out  /path/to/abliteration-r1.gguf
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from typing import Dict, List, Tuple

try:
    import numpy as np
except ImportError:
    sys.exit("error: numpy is required (pip install numpy)")

# GGML tensor type IDs
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_K = 12
GGML_TYPE_BF16 = 30

# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_FMT = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}

GGUF_DEFAULT_ALIGNMENT = 32
Q4K_BLOCK_SIZE = 144
QK_K = 256


def _read_gguf_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _skip_gguf_val(f, vtype: int):
    if vtype == GGUF_TYPE_STRING:
        return _read_gguf_str(f)
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if elem_type in _SCALAR_FMT:
            _, sz = _SCALAR_FMT[elem_type]
            f.seek(count * sz, os.SEEK_CUR)
            return None
        for _ in range(count):
            _skip_gguf_val(f, elem_type)
        return None
    fmt, sz = _SCALAR_FMT[vtype]
    return struct.unpack(fmt, f.read(sz))[0]


def read_gguf_index(path: str) -> Tuple[dict, Dict[str, dict], int]:
    """Return (metadata_subset, tensors_by_name, data_start_offset)."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file (magic={magic!r})")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {version}")

        meta: dict = {}
        keep_keys = {"general.architecture", "general.alignment", "general.name"}
        for _ in range(n_kv):
            key = _read_gguf_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            val = _skip_gguf_val(f, vtype)
            if key in keep_keys:
                meta[key] = val

        tensors: Dict[str, dict] = {}
        for _ in range(n_tensors):
            name = _read_gguf_str(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tensors[name] = {"dims": dims, "type": ttype, "offset": offset}

        alignment = int(meta.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        pos = f.tell()
        data_start = (pos + alignment - 1) // alignment * alignment
        return meta, tensors, data_start


def read_safetensors(path: str) -> Tuple[dict, Dict[str, np.ndarray]]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        meta = hdr.pop("__metadata__", {})
        blob = f.read()

    out: Dict[str, np.ndarray] = {}
    for k, info in hdr.items():
        if info["dtype"] != "F32":
            continue
        start, end = info["data_offsets"]
        arr = np.frombuffer(blob, dtype="<f4", count=(end - start) // 4, offset=start)
        out[k] = arr.reshape(info["shape"]).astype(np.float32, copy=False)
    return meta, out


def vt_matmul_q4k(v: np.ndarray, raw: np.ndarray, out_dim: int, in_dim: int) -> np.ndarray:
    """Compute v^T @ W for a Q4_K tensor W of shape [out_dim, in_dim] without full expansion."""
    if in_dim % QK_K != 0:
        raise ValueError(f"Q4_K in_dim={in_dim} not divisible by {QK_K}")
    n_blocks = in_dim // QK_K
    blocks = raw.reshape(out_dim, n_blocks, Q4K_BLOCK_SIZE)
    acc = np.zeros(in_dim, dtype=np.float64)

    # Process rows in chunks to keep peak RAM tiny (< ~50 MB)
    row_chunk = 256
    for r0 in range(0, out_dim, row_chunk):
        r1 = min(out_dim, r0 + row_chunk)
        b = blocks[r0:r1]  # [R, B, 144]
        vr = v[r0:r1].astype(np.float32)[:, None, None]  # [R, 1, 1]

        d = b[:, :, 0:2].copy().view("<f2").reshape(r1 - r0, n_blocks, 1).astype(np.float32)
        dmin = b[:, :, 2:4].copy().view("<f2").reshape(r1 - r0, n_blocks, 1).astype(np.float32)
        sc_raw = b[:, :, 4:16]  # [R, B, 12]
        qs = b[:, :, 16:144].reshape(r1 - r0, n_blocks, 4, 32)  # [R, B, 4, 32]

        # Decode all 8 sub-block scales and mins per get_scale_min_k4()
        sc = np.empty((r1 - r0, n_blocks, 8), dtype=np.float32)
        mn = np.empty((r1 - r0, n_blocks, 8), dtype=np.float32)
        sc[:, :, 0:4] = sc_raw[:, :, 0:4] & 63
        mn[:, :, 0:4] = sc_raw[:, :, 4:8] & 63
        sc[:, :, 4:8] = (sc_raw[:, :, 8:12] & 0x0F) | ((sc_raw[:, :, 0:4] >> 6) << 4)
        mn[:, :, 4:8] = (sc_raw[:, :, 8:12] >> 4) | ((sc_raw[:, :, 4:8] >> 6) << 4)

        w = np.empty((r1 - r0, n_blocks, 8, 32), dtype=np.float32)
        for g in range(4):
            q_lo = (qs[:, :, g, :] & 0x0F).astype(np.float32)
            q_hi = (qs[:, :, g, :] >> 4).astype(np.float32)
            d1 = d * sc[:, :, 2 * g : 2 * g + 1]
            m1 = dmin * mn[:, :, 2 * g : 2 * g + 1]
            d2 = d * sc[:, :, 2 * g + 1 : 2 * g + 2]
            m2 = dmin * mn[:, :, 2 * g + 1 : 2 * g + 2]
            w[:, :, 2 * g, :] = d1 * q_lo - m1
            w[:, :, 2 * g + 1, :] = d2 * q_hi - m2

        # Accumulate v^T @ W in FP64 for numerical accuracy
        acc += np.sum(vr.astype(np.float64)[:, :, :, None] * w.astype(np.float64), axis=0).reshape(in_dim)

    return acc.astype(np.float32)


def vt_matmul_tensor(f, data_start: int, info: dict, v: np.ndarray) -> np.ndarray:
    dims = info["dims"]
    if len(dims) != 2:
        raise ValueError(f"Expected 2D tensor, got dims={dims}")
    in_dim, out_dim = int(dims[0]), int(dims[1])
    if v.shape[0] != out_dim:
        raise ValueError(f"v length {v.shape[0]} != out_dim {out_dim}")

    ttype = info["type"]
    f.seek(data_start + int(info["offset"]))

    if ttype == GGML_TYPE_Q4_K:
        nbytes = out_dim * (in_dim // QK_K) * Q4K_BLOCK_SIZE
        raw = np.fromfile(f, dtype=np.uint8, count=nbytes)
        if raw.size != nbytes:
            raise IOError(f"Short read for Q4_K tensor: got {raw.size} of {nbytes}")
        return vt_matmul_q4k(v, raw, out_dim, in_dim)
    if ttype == GGML_TYPE_F16:
        w = np.fromfile(f, dtype="<f2", count=out_dim * in_dim).reshape(out_dim, in_dim)
        return (v.astype(np.float64) @ w.astype(np.float64)).astype(np.float32)
    if ttype == GGML_TYPE_F32:
        w = np.fromfile(f, dtype="<f4", count=out_dim * in_dim).reshape(out_dim, in_dim)
        return (v.astype(np.float64) @ w.astype(np.float64)).astype(np.float32)
    if ttype == GGML_TYPE_BF16:
        raw_u16 = np.fromfile(f, dtype="<u2", count=out_dim * in_dim).reshape(out_dim, in_dim)
        w = (raw_u16.astype(np.uint32) << 16).view(np.float32)
        return (v.astype(np.float64) @ w.astype(np.float64)).astype(np.float32)

    raise NotImplementedError(f"Unsupported GGML tensor type id={ttype}")


def _write_gguf_str(f, s: str):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def write_gguf_lora(
    path: str,
    arch: str,
    alpha: float,
    name: str,
    description: str,
    tensors: List[Tuple[str, np.ndarray, List[int]]],
):
    kvs = [
        ("general.architecture", GGUF_TYPE_STRING, arch),
        ("general.type", GGUF_TYPE_STRING, "adapter"),
        ("general.name", GGUF_TYPE_STRING, name),
        ("general.description", GGUF_TYPE_STRING, description),
        ("adapter.type", GGUF_TYPE_STRING, "lora"),
        ("adapter.lora.alpha", GGUF_TYPE_FLOAT32, float(alpha)),
    ]

    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensors), len(kvs)))

        for k, vtype, v in kvs:
            _write_gguf_str(f, k)
            f.write(struct.pack("<I", vtype))
            if vtype == GGUF_TYPE_STRING:
                _write_gguf_str(f, v)
            elif vtype == GGUF_TYPE_FLOAT32:
                f.write(struct.pack("<f", v))

        offset = 0
        for tname, arr, dims in tensors:
            if arr.dtype != np.float32:
                raise ValueError(f"{tname}: expected float32, got {arr.dtype}")
            _write_gguf_str(f, tname)
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", int(d)))
            f.write(struct.pack("<IQ", GGML_TYPE_F32, offset))
            nbytes = arr.nbytes
            offset += (nbytes + GGUF_DEFAULT_ALIGNMENT - 1) // GGUF_DEFAULT_ALIGNMENT * GGUF_DEFAULT_ALIGNMENT

        pos = f.tell()
        pad = (GGUF_DEFAULT_ALIGNMENT - (pos % GGUF_DEFAULT_ALIGNMENT)) % GGUF_DEFAULT_ALIGNMENT
        if pad:
            f.write(b"\x00" * pad)

        for tname, arr, _ in tensors:
            c = np.ascontiguousarray(arr, dtype="<f4")
            f.write(c.tobytes())
            pad = (GGUF_DEFAULT_ALIGNMENT - (c.nbytes % GGUF_DEFAULT_ALIGNMENT)) % GGUF_DEFAULT_ALIGNMENT
            if pad:
                f.write(b"\x00" * pad)


def main():
    ap = argparse.ArgumentParser(description="Build rank-1 GGUF LoRA from OpenUncensored abliteration_edit.safetensors")
    ap.add_argument("--gguf", required=True, help="Path to Meta Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
    ap.add_argument("--edit", required=True, help="Path to abliteration_edit.safetensors")
    ap.add_argument("--out", required=True, help="Output LoRA .gguf path")
    ap.add_argument("--strength", type=float, default=1.0, help="Multiplier on the edit strength s (default: 1.0)")
    args = ap.parse_args()

    print(f"Reading GGUF index: {args.gguf}")
    gmeta, g_tensors, data_start = read_gguf_index(args.gguf)
    arch = gmeta.get("general.architecture")
    if not arch:
        sys.exit("error: base GGUF missing general.architecture")
    print(f"  general.architecture = {arch!r}, tensors = {len(g_tensors)}")

    print(f"Reading edit file: {args.edit}")
    emeta, e_tensors = read_safetensors(args.edit)
    print(f"  recipe = {emeta.get('recipe')!r}, tensors = {len(e_tensors)}")

    v_keys = sorted(k for k in e_tensors if k.startswith("V.layers.") and k.endswith(".V"))
    if not v_keys:
        sys.exit("error: no V.layers.*.*.V tensors found in edit file")

    kind_map = {
        "attn": "attn_output.weight",
        "mlp": "ffn_down.weight",
    }

    lora_tensors: List[Tuple[str, np.ndarray, List[int]]] = []
    with open(args.gguf, "rb") as f:
        for vk in v_keys:
            parts = vk.split(".")
            layer_idx = int(parts[2])
            kind = parts[3]
            if kind not in kind_map:
                raise ValueError(f"Unexpected kind in {vk}")

            base_name = f"blk.{layer_idx}.{kind_map[kind]}"
            if base_name not in g_tensors:
                raise KeyError(f"Base tensor {base_name!r} not found in GGUF")

            sk = vk[:-1] + "s"
            s = float(e_tensors[sk].reshape(-1)[0]) * args.strength
            v = e_tensors[vk].reshape(-1).astype(np.float32)

            info = g_tensors[base_name]
            in_dim, out_dim = int(info["dims"][0]), int(info["dims"][1])

            a = vt_matmul_tensor(f, data_start, info, v)   # [in_dim]  -> ne = [in_dim, 1]
            b = (-s * v).astype(np.float32)                # [out_dim] -> ne = [1, out_dim]

            lora_tensors.append((f"{base_name}.lora_a", a, [in_dim, 1]))
            lora_tensors.append((f"{base_name}.lora_b", b, [1, out_dim]))

            if (len(lora_tensors) // 2) % 16 == 0 or len(lora_tensors) == 2 * len(v_keys):
                print(
                    f"  [{len(lora_tensors)//2:3d}/{len(v_keys)}] {base_name} "
                    f"in={in_dim} out={out_dim} ||a||={float(np.linalg.norm(a)):.4f} s={s:.3f}"
                )

    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    write_gguf_lora(
        path=args.out,
        arch=arch,
        alpha=1.0,
        name="muse-glimmer-1.5-30b-abliteration-r1",
        description=f"Rank-1 directional ablation from OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored ({emeta.get('recipe', '')}, scale={args.strength})",
        tensors=lora_tensors,
    )
    size_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"Wrote {args.out} ({size_mb:.2f} MiB, {len(lora_tensors)} tensors, arch={arch!r})")


if __name__ == "__main__":
    main()
