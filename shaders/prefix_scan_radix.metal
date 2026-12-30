#include <metal_stdlib>
using namespace metal;

// ============================================================================
// metal-prefix-scan-radix
// 1. Work-Efficient Blelloch Exclusive Prefix Sum (512 elements / threadgroup,
//    256 threads, bank-conflict-free SLM padding, arbitrary multi-level hierarchy)
// 2. Stable 4-Bit (16-bin) LSD GPU Radix Sort for uint32 key-value pairs
//    (1,024 items / threadgroup, 256 threads x 4 items, zero-atomic packed
//    16-bit-lane uint4 Blelloch rank scan + coalesced SLM-staged global scatter)
// ============================================================================

#define SCAN_THREADS 256u
#define SCAN_ELEMS   512u
#define BCF(idx)     ((idx) + ((idx) >> 4u))

struct ScanParams {
    uint count;
    uint hasBlockSums;
};

struct RadixParams {
    uint count;
    uint shift;
    uint numBlocks;
    uint pad;
};

// ----------------------------------------------------------------------------
// 1. Blelloch Work-Efficient Exclusive Prefix Sum (per 512-element block)
// ----------------------------------------------------------------------------
kernel void blelloch_scan_block(
    device const uint* input     [[buffer(0)]],
    device uint*       output    [[buffer(1)]],
    device uint*       blockSums [[buffer(2)]],
    constant ScanParams& params  [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup uint temp[544]; // 512 + (511 >> 4) + 1 = 544 uints (2,176 B)

    uint blockStart = gid * SCAN_ELEMS;
    uint ai = tid;
    uint bi = tid + SCAN_THREADS;
    uint g_ai = blockStart + ai;
    uint g_bi = blockStart + bi;

    temp[BCF(ai)] = (g_ai < params.count) ? input[g_ai] : 0u;
    temp[BCF(bi)] = (g_bi < params.count) ? input[g_bi] : 0u;

    // Up-sweep (reduction) phase
    uint offset = 1u;
    for (uint d = SCAN_THREADS; d > 0u; d >>= 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < d) {
            uint i_a = offset * (2u * tid + 1u) - 1u;
            uint i_b = offset * (2u * tid + 2u) - 1u;
            temp[BCF(i_b)] += temp[BCF(i_a)];
        }
        offset <<= 1u;
    }

    // Save block total & clear last element for exclusive scan
    if (tid == 0u) {
        if (params.hasBlockSums != 0u) {
            blockSums[gid] = temp[BCF(SCAN_ELEMS - 1u)];
        }
        temp[BCF(SCAN_ELEMS - 1u)] = 0u;
    }

    // Down-sweep phase
    for (uint d = 1u; d < SCAN_ELEMS; d <<= 1u) {
        offset >>= 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < d) {
            uint i_a = offset * (2u * tid + 1u) - 1u;
            uint i_b = offset * (2u * tid + 2u) - 1u;
            uint t = temp[BCF(i_a)];
            temp[BCF(i_a)] = temp[BCF(i_b)];
            temp[BCF(i_b)] += t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (g_ai < params.count) output[g_ai] = temp[BCF(ai)];
    if (g_bi < params.count) output[g_bi] = temp[BCF(bi)];
}

// Add scanned block sums back into each 512-element block
kernel void blelloch_add_block_offsets(
    device uint*       data             [[buffer(0)]],
    device const uint* scannedBlockSums [[buffer(1)]],
    constant ScanParams& params         [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint addVal = scannedBlockSums[gid];
    if (addVal == 0u) return;

    uint blockStart = gid * SCAN_ELEMS;
    uint g_ai = blockStart + tid;
    uint g_bi = blockStart + tid + SCAN_THREADS;

    if (g_ai < params.count) data[g_ai] += addVal;
    if (g_bi < params.count) data[g_bi] += addVal;
}

// ----------------------------------------------------------------------------
// 2. 4-Bit (16-bin) Packed-Lane Helpers for Zero-Atomic Block Histogram & Rank
//    Each uint packs two 16-bit bin counters (max per tile = 1,024 << 65,535).
// ----------------------------------------------------------------------------
inline void incBin(thread uint4& lo, thread uint4& hi, uint d) {
    uint inc = (d & 1u) ? 0x00010000u : 0x00000001u;
    switch (d >> 1u) {
        case 0u: lo.x += inc; break;
        case 1u: lo.y += inc; break;
        case 2u: lo.z += inc; break;
        case 3u: lo.w += inc; break;
        case 4u: hi.x += inc; break;
        case 5u: hi.y += inc; break;
        case 6u: hi.z += inc; break;
        default: hi.w += inc; break;
    }
}

inline uint getBin(uint4 lo, uint4 hi, uint d) {
    uint w;
    switch (d >> 1u) {
        case 0u: w = lo.x; break;
        case 1u: w = lo.y; break;
        case 2u: w = lo.z; break;
        case 3u: w = lo.w; break;
        case 4u: w = hi.x; break;
        case 5u: w = hi.y; break;
        case 6u: w = hi.z; break;
        default: w = hi.w; break;
    }
    return (d & 1u) ? (w >> 16u) : (w & 0xFFFFu);
}

// ----------------------------------------------------------------------------
// 3. Per-Block 16-Bin Histogram Kernel (digit-major, block-minor layout)
//    256 threads x 4 items = 1,024 keys per block, zero atomics.
// ----------------------------------------------------------------------------
kernel void radix_histogram_kernel(
    device const uint* keys     [[buffer(0)]],
    device uint*       hist     [[buffer(1)]],
    constant RadixParams& p     [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup uint4 sLo[256];
    threadgroup uint4 sHi[256];

    uint base = gid * 1024u + tid * 4u;
    uint4 lo = uint4(0u);
    uint4 hi = uint4(0u);

    for (uint j = 0u; j < 4u; ++j) {
        uint idx = base + j;
        if (idx < p.count) {
            uint d = (keys[idx] >> p.shift) & 0xFu;
            incBin(lo, hi, d);
        }
    }

    sLo[tid] = lo;
    sHi[tid] = hi;

    for (uint s = 128u; s > 0u; s >>= 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < s) {
            sLo[tid] += sLo[tid + s];
            sHi[tid] += sHi[tid + s];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        hist[tid * p.numBlocks + gid] = getBin(sLo[0], sHi[0], tid);
    }
}

// ----------------------------------------------------------------------------
// 4. Stable Block-Local Sort + Coalesced Global Scatter Kernel
//    Uses 256-thread packed-lane Blelloch scan for exact intra-block stable
//    ranks, stages into 8 KB SLM tile, then emits coalesced writes to global.
// ----------------------------------------------------------------------------
kernel void radix_scatter_kernel(
    device const uint* inKeys      [[buffer(0)]],
    device const uint* inVals      [[buffer(1)]],
    device const uint* scannedHist [[buffer(2)]],
    device uint*       outKeys     [[buffer(3)]],
    device uint*       outVals     [[buffer(4)]],
    constant RadixParams& p        [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup uint4 sLo[256];        // 4,096 B
    threadgroup uint4 sHi[256];        // 4,096 B
    threadgroup uint  sKeys[1024];     // 4,096 B
    threadgroup uint  sVals[1024];     // 4,096 B
    threadgroup uint  sBinCount[16];   //    64 B
    threadgroup uint  sLocalBase[16];  //    64 B
    threadgroup uint  sGlobalBase[16]; //    64 B  (Total: 16,576 B)

    uint blockOrigin = gid * 1024u;
    uint base = blockOrigin + tid * 4u;

    uint k[4];
    uint v[4];
    uint d[4];
    bool valid[4];

    uint4 myLo = uint4(0u);
    uint4 myHi = uint4(0u);

    for (uint j = 0u; j < 4u; ++j) {
        uint idx = base + j;
        if (idx < p.count) {
            uint key = inKeys[idx];
            uint dig = (key >> p.shift) & 0xFu;
            k[j] = key;
            v[j] = inVals[idx];
            d[j] = dig;
            valid[j] = true;
            incBin(myLo, myHi, dig);
        } else {
            k[j] = 0u;
            v[j] = 0u;
            d[j] = 0u;
            valid[j] = false;
        }
    }

    sLo[tid] = myLo;
    sHi[tid] = myHi;

    // 256-thread packed-lane Blelloch Up-Sweep
    uint offset = 1u;
    for (uint m = 128u; m > 0u; m >>= 1u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < m) {
            uint i_a = offset * (2u * tid + 1u) - 1u;
            uint i_b = offset * (2u * tid + 2u) - 1u;
            sLo[i_b] += sLo[i_a];
            sHi[i_b] += sHi[i_a];
        }
        offset <<= 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        sBinCount[tid] = getBin(sLo[255], sHi[255], tid);
        sGlobalBase[tid] = scannedHist[tid * p.numBlocks + gid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        sLo[255] = uint4(0u);
        sHi[255] = uint4(0u);
        uint acc = 0u;
        for (uint b = 0u; b < 16u; ++b) {
            sLocalBase[b] = acc;
            acc += sBinCount[b];
        }
    }

    // 256-thread packed-lane Blelloch Down-Sweep
    for (uint m = 1u; m < 256u; m <<= 1u) {
        offset >>= 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < m) {
            uint i_a = offset * (2u * tid + 1u) - 1u;
            uint i_b = offset * (2u * tid + 2u) - 1u;
            uint4 tLo = sLo[i_a];
            uint4 tHi = sHi[i_a];
            sLo[i_a] = sLo[i_b];
            sHi[i_a] = sHi[i_b];
            sLo[i_b] += tLo;
            sHi[i_b] += tHi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 1: stable scatter into SLM sorted by 4-bit digit
    uint4 exclLo = sLo[tid];
    uint4 exclHi = sHi[tid];
    for (uint j = 0u; j < 4u; ++j) {
        if (valid[j]) {
            uint dig = d[j];
            uint rank = getBin(exclLo, exclHi, dig);
            incBin(exclLo, exclHi, dig);
            uint localPos = sLocalBase[dig] + rank;
            sKeys[localPos] = k[j];
            sVals[localPos] = v[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: coalesced write-out from SLM to global memory
    uint blockValid = (blockOrigin < p.count) ? min(1024u, p.count - blockOrigin) : 0u;
    for (uint pos = tid; pos < blockValid; pos += 256u) {
        uint key = sKeys[pos];
        uint val = sVals[pos];
        uint dig = (key >> p.shift) & 0xFu;
        uint localRank = pos - sLocalBase[dig];
        uint dst = sGlobalBase[dig] + localRank;
        outKeys[dst] = key;
        outVals[dst] = val;
    }
}
