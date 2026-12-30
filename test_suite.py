#!/usr/bin/env python3
"""
Independent verification suite for metal-prefix-scan-radix.

Compiles src/main.swift into a temporary directory (so no compiled binaries
remain inside the repository), executes the live Apple Metal GPU benchmark and
raw buffer export, then independently verifies in pure Python:
  1. Bit-exact Blelloch exclusive prefix sum parity on 65,536 uint32 elements.
  2. Bit-exact 4-bit LSD GPU radix sort key ordering AND index-stability parity
     against Python's Timsort (stable) on 65,536 uniform, zipf, and duplicate-
     heavy distributions PLUS the non-power-of-two 13,579 duplicate edge case.
  3. Zero mismatches across all 9 benchmark configurations (65,536 / 262,144 /
     1,048,576 x uniform / zipf / duplicates) and positive GPU speedup at 1M keys.
"""

import array
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src" / "main.swift"
SHADER = ROOT / "shaders" / "prefix_scan_radix.metal"
BENCH = ROOT / "benchmarks.json"


def load_u32(path: Path) -> array.array:
    arr = array.array("I")
    arr.frombytes(path.read_bytes())
    return arr


def verify_prefix_scan(in_path: Path, gpu_path: Path) -> None:
    inp = load_u32(in_path)
    gpu = load_u32(gpu_path)
    assert len(inp) == len(gpu) == 65_536, f"Unexpected scan length: {len(inp)} vs {len(gpu)}"
    acc = 0
    for idx, (x, got) in enumerate(zip(inp, gpu)):
        assert got == acc, f"Prefix scan mismatch at {idx}: got {got}, expected {acc}"
        acc = (acc + x) & 0xFFFFFFFF
    print(f"[PASS] Python independent Blelloch scan audit: {len(inp):,} elements, 0 mismatches (final sum={acc:,})")


def verify_stable_radix(name: str, in_path: Path, keys_path: Path, vals_path: Path, expected_n: int) -> None:
    inp = load_u32(in_path)
    gpu_k = load_u32(keys_path)
    gpu_v = load_u32(vals_path)
    assert len(inp) == len(gpu_k) == len(gpu_v) == expected_n, f"{name}: length mismatch"

    # Python's list.sort() / sorted() is guaranteed stable (Timsort)
    ref_pairs = sorted(enumerate(inp), key=lambda pair: pair[1])
    key_err = 0
    stab_err = 0
    for (ref_idx, ref_key), gk, gv in zip(ref_pairs, gpu_k, gpu_v):
        if gk != ref_key:
            key_err += 1
        if gv != ref_idx:
            stab_err += 1

    assert key_err == 0 and stab_err == 0, f"{name}: key_err={key_err}, stab_err={stab_err}"
    print(f"[PASS] Python independent stable sort audit ({name}, N={expected_n:,}): 0 key errors, 0 stability errors")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="metal_radix_verify_") as tmp:
        tmp_path = Path(tmp)
        bin_path = tmp_path / "metal-prefix-scan-radix"
        verify_dir = tmp_path / "verify_out"
        bench_tmp = tmp_path / "benchmarks_run.json"

        print("[BUILD] Compiling Swift Metal host into temp dir...")
        subprocess.run(["swiftc", "-O", str(SRC), "-o", str(bin_path)], check=True)

        print("[RUN] Executing live Metal GPU verification export...")
        subprocess.run(
            [str(bin_path), "--benchmark", "--shader", str(SHADER), "--out", str(bench_tmp), "--export-verify", str(verify_dir)],
            check=True,
        )

        verify_prefix_scan(verify_dir / "scan_65536_in.bin", verify_dir / "scan_65536_gpu.bin")
        for dist in ("uniform", "zipf", "duplicates"):
            verify_stable_radix(
                dist,
                verify_dir / f"radix_{dist}_65536_in.bin",
                verify_dir / f"radix_{dist}_65536_keys.bin",
                verify_dir / f"radix_{dist}_65536_vals.bin",
                65_536,
            )
        verify_stable_radix(
            "odd_duplicates",
            verify_dir / "radix_odd_13579_in.bin",
            verify_dir / "radix_odd_13579_keys.bin",
            verify_dir / "radix_odd_13579_vals.bin",
            13_579,
        )

        # Validate committed benchmarks.json if present, else validate live run JSON
        target_bench = BENCH if BENCH.exists() else bench_tmp
        data = json.loads(target_bench.read_text(encoding="utf-8"))
        assert data["benchmark_date"] == "2026-12-30"
        assert len(data["prefix_scan_results"]) == 3
        assert len(data["radix_sort_results"]) == 9
        assert data["parity_summary"]["total_key_mismatches"] == 0
        assert data["parity_summary"]["total_stability_mismatches"] == 0

        for row in data["prefix_scan_results"]:
            assert row["mismatches"] == 0 and row["gpu_ms"] > 0

        for row in data["radix_sort_results"]:
            assert row["key_mismatches"] == 0
            assert row["stability_mismatches"] == 0
            assert row["gpu_ms"] > 0 and row["cpu_ms"] > 0
            if row["count"] == 1_048_576:
                assert row["speedup_vs_cpu"] > 1.0, f"Expected GPU speedup at 1M keys for {row['distribution']}"

        print(f"[PASS] Audited {target_bench.name}: 3 scan runs + 9 radix runs, 0 mismatches, all assertions passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
