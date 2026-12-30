# metal-prefix-scan-radix

Self-contained Apple Metal GPU compute implementation and live hardware benchmark of a **work-efficient Blelloch exclusive prefix sum** and a **stable 4-bit (16-bin) 8-pass LSD GPU radix sort** for `uint32` key-value pairs (`shaders/prefix_scan_radix.metal` + `src/main.swift`), verified bit-for-bit against **Swift CPU `Array.sort()`** (Timsort) across `65,536`, `262,144`, and `1,048,576` keys on uniform, skewed Zipfian, and duplicate-heavy distributions.

All measurements below were recorded live on **2026-12-30** (`2026-12-30T14:31:07Z`) on an **Intel(R) Iris(TM) Graphics 6000** (`max_threads_per_threadgroup: 1024`, unified memory, macOS 12.7.6 Metal, `Intel(R) Core(TM) i5-5350U CPU @ 1.80GHz`) and written directly into [`benchmarks.json`](benchmarks.json).

---

## Build, Run & Verify

Requires macOS with a Metal GPU, Swift (`swiftc`), and Python 3 (standard library only). Run from the repository root:

```sh
swiftc -O src/main.swift -o metal-prefix-scan-radix
./metal-prefix-scan-radix --benchmark --out benchmarks.json
python3 test_suite.py
```

`test_suite.py` compiles `src/main.swift` into a temporary directory (leaving zero binaries in the repository), executes the live Metal GPU benchmark with raw buffer exports, and independently audits in pure Python:
- **Blelloch exclusive prefix sum parity:** verifies `65,536` `uint32` elements bit-for-bit against sequential Python prefix sums (`0` mismatches).
- **Stable key-value radix sort parity:** verifies both sorted keys AND original index values against Python's guaranteed-stable Timsort across `65,536` `uniform`, `zipf`, and `duplicates` inputs plus a non-power-of-two `13,579`-key duplicate edge case (`0` key mismatches, `0` stability mismatches).
- **Benchmark integrity:** audits all `3` Blelloch scan runs and `9` radix sort runs in `benchmarks.json`.

---

## Kernel Architecture (Zero Atomics, 16,576 B SLM Tile)

1. **Multi-Level Blelloch Exclusive Prefix Sum (`blelloch_scan_block` + `blelloch_add_block_offsets`):**
   - Processes `512` `uint32` elements per threadgroup (`256` threads × `2` elements) with bank-conflict-free shared-memory indexing (`idx + (idx >> 4)`, `544` `uint`s = `2,176 B` SLM).
   - Encodes up to `3` hierarchy levels (`1,048,576 → 2,048 → 4 → 1`) inside a single `MTLCommandBuffer` with zero CPU synchronization stalls.
2. **Zero-Atomic 4-Bit (16-Bin) Stable LSD GPU Radix Sort (`radix_histogram_kernel` + Blelloch Scan + `radix_scatter_kernel`):**
   - Each threadgroup processes `1,024` key-value pairs (`256` threads × `4` consecutive items per thread) across `8` passes (`shift = 0, 4, ..., 28`).
   - Packs two 16-bit bin counters per `uint32` inside two `uint4` vectors (`lo` for digits `0..7`, `hi` for digits `8..15`). Because each 16-bit lane holds at most `1,024 << 65,535`, a single 256-thread Blelloch scan over `(sLo[256], sHi[256])` computes exact intra-block stable ranks across all `16` bins simultaneously with **zero atomics** and zero inter-lane carries.
   - Stages sorted block tiles into `sKeys[1024]` + `sVals[1024]` (`16,576 B` total threadgroup memory, well under the `32 KB` SLM budget) before writing coalesced bursts to global memory, completely eliminating atomic contention on skewed Zipf and duplicate-heavy distributions.

---

## Verified Live GPU Benchmarks (2026-12-30 · `Intel(R) Iris(TM) Graphics 6000`)

### 1. 4-Bit Stable LSD GPU Radix Sort vs. Swift CPU `Array.sort()` (Key-Value `uint32` Pairs)

Steady-state median timings (`4` warmups + `15–25` timed GPU runs; `2` warmups + `5–9` timed CPU runs). Every distribution tests full 32-bit sort stability (matching Swift Timsort `(key, originalIndex)` bit-for-bit).

| Distribution | Keys (`N`) | GPU Steady-State | GPU Wall | GPU Throughput | CPU `Array.sort()` | CPU Throughput | Speedup vs CPU | Key Mismatches | Stability Mismatches |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`uniform`** | `65,536` | **2.907 ms** | `3.801 ms` | `22.54 Mkeys/s` | `5.221 ms` | `12.55 Mkeys/s` | **1.80×** | `0` | `0` |
| **`uniform`** | `262,144` | **6.462 ms** | `7.213 ms` | `40.57 Mkeys/s` | `22.777 ms` | `11.51 Mkeys/s` | **3.52×** | `0` | `0` |
| **`uniform`** | `1,048,576` | **22.096 ms** | `22.955 ms` | **47.46 Mkeys/s** | `102.625 ms` | `10.22 Mkeys/s` | **4.64×** | `0` | `0` |
| **`zipf`** (`s=1.2`, `4,096` vocab) | `65,536` | **2.633 ms** | `3.175 ms` | `24.89 Mkeys/s` | `3.157 ms` | `20.76 Mkeys/s` | **1.20×** | `0` | `0` |
| **`zipf`** (`s=1.2`, `4,096` vocab) | `262,144` | **6.403 ms** | `7.065 ms` | `40.94 Mkeys/s` | `14.517 ms` | `18.06 Mkeys/s` | **2.27×** | `0` | `0` |
| **`zipf`** (`s=1.2`, `4,096` vocab) | `1,048,576` | **21.013 ms** | `21.709 ms` | **49.90 Mkeys/s** | `61.846 ms` | `16.95 Mkeys/s` | **2.94×** | `0` | `0` |
| **`duplicates`** (`16` keys, `50%` hot) | `65,536` | **2.566 ms** | `3.340 ms` | `25.54 Mkeys/s` | `2.233 ms` | `29.35 Mkeys/s` | **0.87×** | `0` | `0` |
| **`duplicates`** (`16` keys, `50%` hot) | `262,144` | **6.162 ms** | `6.834 ms` | `42.54 Mkeys/s` | `10.031 ms` | `26.13 Mkeys/s` | **1.63×** | `0` | `0` |
| **`duplicates`** (`16` keys, `50%` hot) | `1,048,576` | **20.384 ms** | `21.206 ms` | **51.44 Mkeys/s** | `46.385 ms` | `22.61 Mkeys/s` | **2.28×** | `0` | `0` |

### 2. Standalone Blelloch Exclusive Prefix Sum (`uint32` Elements, Median of `25` Runs)

| Elements (`N`) | GPU Steady-State | GPU Wall | GPU Throughput | Effective Bandwidth | CPU Sequential Scan | GPU vs CPU | Mismatches |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `65,536` | **0.354 ms** | `0.502 ms` | `184.95 Melems/s` | `1.48 GB/s` | `0.050 ms` | `0.14×` | `0` |
| `262,144` | **0.691 ms** | `0.852 ms` | `379.55 Melems/s` | `3.04 GB/s` | `0.161 ms` | `0.23×` | `0` |
| `1,048,576` | **1.827 ms** | `2.221 ms` | `573.98 Melems/s` | `4.59 GB/s` | `0.932 ms` | `0.51×` | `0` |

---

## Key Findings & Hardware Crossover Rules

1. **Zero-atomic SLM-staged radix sort accelerates on skewed & duplicate keys (`47.46 → 51.44 Mkeys/s`):** At `1,048,576` keys, GPU throughput climbs from `47.46 Mkeys/s` (`22.096 ms`) on `uniform` keys to `49.90 Mkeys/s` (`21.013 ms`) on `zipf` and **`51.44 Mkeys/s` (`20.384 ms`)** on `duplicates` — because eliminating global/SLM atomics removes heavy-hitter stalls while longer duplicate runs improve coalesced global burst writes.
2. **Authentic Timsort crossover at `65,536` duplicate-heavy keys (`0.87×`):** Swift's `Array.sort()` (Timsort) exploits duplicate runs to accelerate `2.21×` from `102.625 ms` (`uniform`) to `46.385 ms` (`duplicates`) at `1M` keys, and beats GPU dispatch overhead at `65,536` duplicate keys (`2.233 ms` CPU vs `2.566 ms` GPU, `0.87×`). At **`>= 262,144` keys**, Metal GPU radix sort wins decisively across every distribution (**`1.63×–3.52×`** at `262,144`; **`2.28×–4.64×`** at `1,048,576`).
3. **Why standalone Blelloch scan loses to CPU on unified memory (`0.14×–0.51×`) yet powers a `4.64×` GPU radix sort:** A standalone `uint32` exclusive scan is purely memory-bound (`4 MB` fits in the Broadwell CPU's L3 cache, running in `0.932 ms` vs `1.827 ms` GPU). Its real architectural payoff is keeping histogram prefix sums (`16,384` bins at `1M` keys) GPU-resident inside multi-pass compute pipelines with zero host-GPU round trips.
4. **Bit-exact stability verified across all `9` benchmark configs (`4,128,768` pairs) + `13,579`-key odd-size edge case:** `0` key mismatches and `0` index-stability mismatches.

---

## Repository Contents

- [`shaders/prefix_scan_radix.metal`](shaders/prefix_scan_radix.metal) — Bank-conflict-free Blelloch exclusive scan kernels and zero-atomic packed-`uint4` 4-bit LSD radix histogram & coalesced scatter kernels.
- [`src/main.swift`](src/main.swift) — Swift Metal host harness, deterministic `uniform`/`zipf`/`duplicates` generators, CPU `Array.sort()` comparator, and JSON benchmark emitter.
- [`test_suite.py`](test_suite.py) — Independent pure-Python verification suite auditing raw GPU buffers (`0` binaries left behind).
- [`benchmarks.json`](benchmarks.json) — Live 2026-12-30 benchmark telemetry.
- [`LICENSE`](LICENSE) — MIT License.
