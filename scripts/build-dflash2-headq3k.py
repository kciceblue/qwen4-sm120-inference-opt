#!/usr/bin/env python3
"""
Reproducible builder for a decoupled DFlash2 draft model with an independent Q3_K LM head.

Steps:
  1. Requantize the DFlash2 Q8_0 draft so 5-layer linears (including attn_v) use IQ4_NL
     (D4 layout) while selector_* stay Q8_0 (D4 layout).
  2. Extract the target model's Q8_0 output.weight and quantize it to Q3_K (208.4 MiB,
     D4 layout; mmq_few min_ncols=3 so draft ncols=5 hits Tensor Core mmq_few cleanly).
  3. Merge the standalone Q3_K output.weight into the draft GGUF so dflash.cpp reads the
     draft's 208 MiB head instead of the target's 398 MiB Q6_K head each speculative step
     (-190 MiB/step HBM traffic, zero change to target rejection sampling).
"""

import argparse
import os
import subprocess
import sys
import tempfile


def copy_kv(reader, writer):
    for key, field in reader.fields.items():
        if key.startswith("GGUF."):
            continue
        val_type = field.types[0]
        if val_type.name == "ARRAY":
            sub_type = field.types[1]
            arr = []
            for idx in field.data:
                raw = field.parts[idx]
                if sub_type.name == "STRING":
                    arr.append(bytes(raw).decode("utf-8"))
                else:
                    arr.append(raw.tolist()[0] if hasattr(raw, "tolist") else raw)
            writer.add_array(key, arr)
        elif val_type.name == "STRING":
            raw = field.parts[field.data[0]]
            writer.add_string(key, bytes(raw).decode("utf-8"))
        else:
            raw = field.parts[field.data[0]]
            val = raw.tolist()[0] if hasattr(raw, "tolist") else raw
            add_fn = {
                "UINT8": writer.add_uint8,
                "INT8": writer.add_int8,
                "UINT16": writer.add_uint16,
                "INT16": writer.add_int16,
                "UINT32": writer.add_uint32,
                "INT32": writer.add_int32,
                "FLOAT32": writer.add_float32,
                "BOOL": writer.add_bool,
                "UINT64": writer.add_uint64,
                "INT64": writer.add_int64,
                "FLOAT64": writer.add_float64,
            }[val_type.name]
            add_fn(key, val)


def main():
    ap = argparse.ArgumentParser(description="Build decoupled Q3_K-head DFlash2 draft GGUF.")
    ap.add_argument("--llama-repo", required=True, help="Path to llama.cpp checkout (for gguf-py)")
    ap.add_argument("--bin-dir", required=True, help="Directory containing patched llama-quantize")
    ap.add_argument("--draft-q8", required=True, help="Path to source dflash2-Q8_0 GGUF")
    ap.add_argument("--src-q8-shard", required=True, help="Target Q8_0 GGUF shard containing output.weight")
    ap.add_argument("--out", required=True, help="Output path for decoupled draft GGUF")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 16)
    args = ap.parse_args()

    sys.path.insert(0, os.path.join(args.llama_repo, "gguf-py"))
    from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType  # noqa: E402
    import gguf.quants as gq  # noqa: E402
    import numpy as np  # noqa: E402

    with tempfile.TemporaryDirectory(prefix="dflash2_headq3k_") as td:
        draft_iq4nl = os.path.join(td, "draft_iq4nl.gguf")
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = args.bin_dir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

        subprocess.run(
            [
                os.path.join(args.bin_dir, "llama-quantize"),
                "--allow-requantize",
                "--tensor-type", r"selector_.*\.weight=q8_0",
                "--tensor-type", r"blk\..*\.attn_v\.weight=iq4_nl",
                args.draft_q8,
                draft_iq4nl,
                "IQ4_NL",
                str(args.threads),
            ],
            env=env,
            check=True,
        )

        r_src = GGUFReader(args.src_q8_shard)
        out_t = next(t for t in r_src.tensors if t.name == "output.weight")
        w_f32 = gq.dequantize(out_t.data, out_t.tensor_type)
        w_q3k = gq.quantize(w_f32.astype(np.float32, copy=False), GGMLQuantizationType.Q3_K)

        r_dft = GGUFReader(draft_iq4nl)
        arch = bytes(
            r_dft.fields["general.architecture"].parts[r_dft.fields["general.architecture"].data[0]]
        ).decode("utf-8")
        writer = GGUFWriter(args.out, arch)
        copy_kv(r_dft, writer)
        for t in r_dft.tensors:
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
        writer.add_tensor("output.weight", w_q3k, raw_dtype=GGMLQuantizationType.Q3_K)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        print(f"Wrote {args.out} ({os.path.getsize(args.out) / (1024**2):.1f} MiB)")


if __name__ == "__main__":
    main()
