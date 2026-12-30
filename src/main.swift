import Foundation
import Metal

// ============================================================================
// metal-prefix-scan-radix
// Real Apple Metal GPU Work-Efficient Blelloch Exclusive Prefix Sum +
// Stable 4-Bit LSD GPU Radix Sort (uint32 key-value pairs) benchmarked live
// across 65,536, 262,144, and 1,048,576 keys (uniform, zipf, duplicates)
// vs Swift CPU Array.sort() with bit-exact key and index-stability parity.
// ============================================================================

struct ScanParams {
    var count: UInt32
    var hasBlockSums: UInt32
}

struct RadixParams {
    var count: UInt32
    var shift: UInt32
    var numBlocks: UInt32
    var pad: UInt32
}

struct KV {
    var key: UInt32
    var val: UInt32
}

struct SplitMix64 {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
    mutating func nextUInt32() -> UInt32 {
        UInt32(truncatingIfNeeded: next() >> 32)
    }
    mutating func nextUnitDouble() -> Double {
        Double(next() >> 11) * (1.0 / Double(UInt64(1) << 53))
    }
}

func round2(_ x: Double) -> Double { (x * 100.0).rounded() / 100.0 }
func round3(_ x: Double) -> Double { (x * 1000.0).rounded() / 1000.0 }
func round4(_ x: Double) -> Double { (x * 10000.0).rounded() / 10000.0 }

// Deterministic key distributions exercising distinct GPU memory/radix regimes
func generateKeys(count: Int, distribution: String, seed: UInt64) -> [UInt32] {
    var rng = SplitMix64(state: seed)
    var keys = [UInt32](repeating: 0, count: count)

    if distribution == "uniform" {
        for i in 0..<count {
            keys[i] = rng.nextUInt32()
        }
    } else if distribution == "zipf" {
        // Zipfian (s = 1.2) over 4,096 distinct keys hashed into full 32-bit range
        let vocab = 4096
        var cdf = [Double](repeating: 0.0, count: vocab)
        var acc = 0.0
        for r in 1...vocab {
            acc += 1.0 / pow(Double(r), 1.2)
            cdf[r - 1] = acc
        }
        var palette = [UInt32](repeating: 0, count: vocab)
        for r in 0..<vocab {
            cdf[r] /= acc
            palette[r] = rng.nextUInt32()
        }
        for i in 0..<count {
            let u = rng.nextUnitDouble()
            var lo = 0
            var hi = vocab - 1
            while lo < hi {
                let mid = (lo + hi) >> 1
                if cdf[mid] < u { lo = mid + 1 } else { hi = mid }
            }
            keys[i] = palette[lo]
        }
    } else if distribution == "duplicates" {
        // Extreme duplicate skew: 16 distinct sparse 32-bit keys (tests full stability + bin contention)
        let palette: [UInt32] = [
            0x00000000, 0x0000000F, 0x00000F00, 0x000F0000,
            0x0F000000, 0x12345678, 0x33333333, 0x55555555,
            0x7FFFFFFF, 0x80000000, 0x9ABCDEF0, 0xAAAAAAAA,
            0xCCCCCCCC, 0xF0F0F0F0, 0xFFFFFF00, 0xFFFFFFFF
        ]
        for i in 0..<count {
            // 50% hit top 2 hot keys, 50% spread across all 16
            let r = rng.nextUInt32()
            if (r & 1) == 0 {
                keys[i] = palette[Int((r >> 1) & 1)]
            } else {
                keys[i] = palette[Int((r >> 1) & 15)]
            }
        }
    } else {
        fatalError("Unknown distribution: \(distribution)")
    }
    return keys
}

final class MetalScanRadixEngine {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let scanBlockPipe: MTLComputePipelineState
    let addOffsetsPipe: MTLComputePipelineState
    let histPipe: MTLComputePipelineState
    let scatterPipe: MTLComputePipelineState

    // Reusable hierarchical scratch buffers for Blelloch scan
    var scanLevelBufs: [MTLBuffer] = []

    init(device: MTLDevice, queue: MTLCommandQueue, shaderPath: String) throws {
        self.device = device
        self.queue = queue
        let src = try String(contentsOfFile: shaderPath, encoding: .utf8)
        let lib = try device.makeLibrary(source: src, options: nil)
        guard let fScan = lib.makeFunction(name: "blelloch_scan_block"),
              let fAdd = lib.makeFunction(name: "blelloch_add_block_offsets"),
              let fHist = lib.makeFunction(name: "radix_histogram_kernel"),
              let fScat = lib.makeFunction(name: "radix_scatter_kernel") else {
            throw NSError(domain: "MetalRadix", code: 1, userInfo: [NSLocalizedDescriptionKey: "Missing Metal kernels"])
        }
        self.scanBlockPipe = try device.makeComputePipelineState(function: fScan)
        self.addOffsetsPipe = try device.makeComputePipelineState(function: fAdd)
        self.histPipe = try device.makeComputePipelineState(function: fHist)
        self.scatterPipe = try device.makeComputePipelineState(function: fScat)

        // Pre-allocate up to 3 hierarchy levels (supports up to 512^3 = 134,217,728 elements)
        for cap in [262_144, 512, 16] {
            let buf = device.makeBuffer(length: cap * MemoryLayout<UInt32>.stride, options: .storageModeShared)!
            scanLevelBufs.append(buf)
        }
    }

    // Recursive work-efficient Blelloch exclusive prefix sum encoded into one command encoder
    func encodeBlellochScan(
        encoder: MTLComputeCommandEncoder,
        inBuf: MTLBuffer,
        outBuf: MTLBuffer,
        count: Int,
        level: Int = 0
    ) {
        if count <= 0 { return }
        let elemsPerBlock = 512
        let numBlocks = (count + elemsPerBlock - 1) / elemsPerBlock
        let needSubScan = numBlocks > 1
        let sumBuf = scanLevelBufs[level]

        var p = ScanParams(count: UInt32(count), hasBlockSums: needSubScan ? 1 : 0)
        encoder.setComputePipelineState(scanBlockPipe)
        encoder.setBuffer(inBuf, offset: 0, index: 0)
        encoder.setBuffer(outBuf, offset: 0, index: 1)
        encoder.setBuffer(sumBuf, offset: 0, index: 2)
        encoder.setBytes(&p, length: MemoryLayout<ScanParams>.stride, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: numBlocks, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )

        if needSubScan {
            encodeBlellochScan(encoder: encoder, inBuf: sumBuf, outBuf: sumBuf, count: numBlocks, level: level + 1)

            encoder.setComputePipelineState(addOffsetsPipe)
            encoder.setBuffer(outBuf, offset: 0, index: 0)
            encoder.setBuffer(sumBuf, offset: 0, index: 1)
            encoder.setBytes(&p, length: MemoryLayout<ScanParams>.stride, index: 2)
            encoder.dispatchThreadgroups(
                MTLSize(width: numBlocks, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
        }
    }

    // Benchmark standalone Blelloch exclusive prefix sum vs CPU sequential scan
    func benchmarkPrefixScan(count: Int, warmupRuns: Int, timedRuns: Int) -> (
        gpuMs: Double,
        wallMs: Double,
        cpuMs: Double,
        mElemsPerSec: Double,
        gbPerSec: Double,
        speedupVsCpu: Double,
        mismatches: Int,
        inputSample: [UInt32],
        gpuOutput: [UInt32],
        cpuOutput: [UInt32]
    ) {
        var rng = SplitMix64(state: 0x20261230 ^ UInt64(count))
        var input = [UInt32](repeating: 0, count: count)
        for i in 0..<count {
            // Bounded values [0..1023] so 32-bit prefix sum never wraps while testing full carry chains
            input[i] = rng.nextUInt32() & 0x3FF
        }

        let bytes = count * MemoryLayout<UInt32>.stride
        let inBuf = device.makeBuffer(bytes: input, length: bytes, options: .storageModeShared)!
        let outBuf = device.makeBuffer(length: bytes, options: .storageModeShared)!

        var gpuTimes: [Double] = []
        var wallTimes: [Double] = []
        for r in 0..<(warmupRuns + timedRuns) {
            let t0 = CFAbsoluteTimeGetCurrent()
            let cmd = queue.makeCommandBuffer()!
            if let enc = cmd.makeComputeCommandEncoder() {
                encodeBlellochScan(encoder: enc, inBuf: inBuf, outBuf: outBuf, count: count)
                enc.endEncoding()
            }
            cmd.commit()
            cmd.waitUntilCompleted()
            let wallMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let gpuMs = (cmd.gpuEndTime > cmd.gpuStartTime) ? (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0 : wallMs
            if r >= warmupRuns {
                gpuTimes.append(gpuMs)
                wallTimes.append(wallMs)
            }
        }
        gpuTimes.sort()
        wallTimes.sort()

        let outPtr = outBuf.contents().bindMemory(to: UInt32.self, capacity: count)
        let gpuOut = Array(UnsafeBufferPointer(start: outPtr, count: count))

        // CPU exclusive scan reference timing
        var cpuTimes: [Double] = []
        var cpuOut = [UInt32](repeating: 0, count: count)
        for r in 0..<(warmupRuns + timedRuns) {
            let t0 = CFAbsoluteTimeGetCurrent()
            var acc: UInt32 = 0
            for i in 0..<count {
                cpuOut[i] = acc
                acc &+= input[i]
            }
            let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            if r >= warmupRuns { cpuTimes.append(ms) }
        }
        cpuTimes.sort()

        var mismatches = 0
        for i in 0..<count {
            if gpuOut[i] != cpuOut[i] { mismatches += 1 }
        }

        let medGpu = gpuTimes[gpuTimes.count / 2]
        let medWall = wallTimes[wallTimes.count / 2]
        let medCpu = cpuTimes[cpuTimes.count / 2]
        let mElems = (Double(count) / (medGpu / 1000.0)) / 1e6
        let gbPerSec = (Double(bytes * 2) / (medGpu / 1000.0)) / 1e9
        return (medGpu, medWall, medCpu, mElems, gbPerSec, medCpu / medGpu, mismatches, input, gpuOut, cpuOut)
    }

    // Benchmark 8-pass 4-bit LSD GPU Radix Sort vs Swift CPU Array.sort()
    func benchmarkRadixSort(
        keys: [UInt32],
        warmupRuns: Int,
        timedRuns: Int,
        cpuRuns: Int
    ) -> (
        gpuMs: Double,
        wallMs: Double,
        cpuMs: Double,
        gpuMkeysPerSec: Double,
        cpuMkeysPerSec: Double,
        speedupVsCpu: Double,
        keyMismatches: Int,
        stabilityMismatches: Int,
        sortedKeys: [UInt32],
        sortedVals: [UInt32]
    ) {
        let count = keys.count
        let numBlocks = (count + 1023) / 1024
        let histLen = 16 * numBlocks
        let kvBytes = max(count, 1) * MemoryLayout<UInt32>.stride
        let histBytes = max(histLen, 1) * MemoryLayout<UInt32>.stride

        var initVals = [UInt32](repeating: 0, count: count)
        for i in 0..<count { initVals[i] = UInt32(i) }

        let srcKeysBuf = device.makeBuffer(bytes: keys, length: kvBytes, options: .storageModeShared)!
        let srcValsBuf = device.makeBuffer(bytes: initVals, length: kvBytes, options: .storageModeShared)!
        let keysA = device.makeBuffer(length: kvBytes, options: .storageModeShared)!
        let valsA = device.makeBuffer(length: kvBytes, options: .storageModeShared)!
        let keysB = device.makeBuffer(length: kvBytes, options: .storageModeShared)!
        let valsB = device.makeBuffer(length: kvBytes, options: .storageModeShared)!
        let histBuf = device.makeBuffer(length: histBytes, options: .storageModeShared)!
        let scannedHistBuf = device.makeBuffer(length: histBytes, options: .storageModeShared)!

        var gpuTimes: [Double] = []
        var wallTimes: [Double] = []

        for r in 0..<(warmupRuns + timedRuns) {
            // Reset input working buffers before each sort (outside GPU sort timing)
            memcpy(keysA.contents(), srcKeysBuf.contents(), kvBytes)
            memcpy(valsA.contents(), srcValsBuf.contents(), kvBytes)

            let t0 = CFAbsoluteTimeGetCurrent()
            let cmd = queue.makeCommandBuffer()!
            if let enc = cmd.makeComputeCommandEncoder() {
                var curInK = keysA
                var curInV = valsA
                var curOutK = keysB
                var curOutV = valsB

                for pass in 0..<8 {
                    var rp = RadixParams(
                        count: UInt32(count),
                        shift: UInt32(pass * 4),
                        numBlocks: UInt32(numBlocks),
                        pad: 0
                    )

                    // 1. Per-block 16-bin histogram
                    enc.setComputePipelineState(histPipe)
                    enc.setBuffer(curInK, offset: 0, index: 0)
                    enc.setBuffer(histBuf, offset: 0, index: 1)
                    enc.setBytes(&rp, length: MemoryLayout<RadixParams>.stride, index: 2)
                    enc.dispatchThreadgroups(
                        MTLSize(width: numBlocks, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                    )

                    // 2. Work-efficient Blelloch exclusive prefix sum on 16 * numBlocks histogram
                    encodeBlellochScan(encoder: enc, inBuf: histBuf, outBuf: scannedHistBuf, count: histLen)

                    // 3. Stable block-local sort + coalesced global scatter
                    enc.setComputePipelineState(scatterPipe)
                    enc.setBuffer(curInK, offset: 0, index: 0)
                    enc.setBuffer(curInV, offset: 0, index: 1)
                    enc.setBuffer(scannedHistBuf, offset: 0, index: 2)
                    enc.setBuffer(curOutK, offset: 0, index: 3)
                    enc.setBuffer(curOutV, offset: 0, index: 4)
                    enc.setBytes(&rp, length: MemoryLayout<RadixParams>.stride, index: 5)
                    enc.dispatchThreadgroups(
                        MTLSize(width: numBlocks, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                    )

                    swap(&curInK, &curOutK)
                    swap(&curInV, &curOutV)
                }
                enc.endEncoding()
            }
            cmd.commit()
            cmd.waitUntilCompleted()
            let wallMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            let gpuMs = (cmd.gpuEndTime > cmd.gpuStartTime) ? (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0 : wallMs
            if r >= warmupRuns {
                gpuTimes.append(gpuMs)
                wallTimes.append(wallMs)
            }
        }
        gpuTimes.sort()
        wallTimes.sort()

        // After 8 passes (even), sorted result resides in keysA / valsA
        let gpuKeys = Array(UnsafeBufferPointer(start: keysA.contents().bindMemory(to: UInt32.self, capacity: count), count: count))
        let gpuVals = Array(UnsafeBufferPointer(start: valsA.contents().bindMemory(to: UInt32.self, capacity: count), count: count))

        // Swift CPU Array.sort() baseline (Timsort is guaranteed stable in Swift >= 5.0)
        var basePairs = [KV](repeating: KV(key: 0, val: 0), count: count)
        for i in 0..<count {
            basePairs[i] = KV(key: keys[i], val: UInt32(i))
        }

        var cpuTimes: [Double] = []
        var cpuSorted = basePairs
        for r in 0..<(2 + cpuRuns) {
            var work = basePairs
            let t0 = CFAbsoluteTimeGetCurrent()
            work.sort { $0.key < $1.key }
            let ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            if r >= 2 { cpuTimes.append(ms) }
            if r == 0 { cpuSorted = work }
        }
        cpuTimes.sort()

        var keyMismatches = 0
        var stabilityMismatches = 0
        for i in 0..<count {
            if gpuKeys[i] != cpuSorted[i].key { keyMismatches += 1 }
            if gpuVals[i] != cpuSorted[i].val { stabilityMismatches += 1 }
        }

        let medGpu = gpuTimes[gpuTimes.count / 2]
        let medWall = wallTimes[wallTimes.count / 2]
        let medCpu = cpuTimes[cpuTimes.count / 2]
        let gpuMkeys = (Double(count) / (medGpu / 1000.0)) / 1e6
        let cpuMkeys = (Double(count) / (medCpu / 1000.0)) / 1e6

        return (
            medGpu,
            medWall,
            medCpu,
            gpuMkeys,
            cpuMkeys,
            medCpu / medGpu,
            keyMismatches,
            stabilityMismatches,
            gpuKeys,
            gpuVals
        )
    }
}

func writeUInt32File(_ arr: [UInt32], to path: String) throws {
    let data = arr.withUnsafeBufferPointer { Data(buffer: $0) }
    try data.write(to: URL(fileURLWithPath: path))
}

// ============================================================================
// MAIN CLI ENTRYPOINT
// ============================================================================

let args = CommandLine.arguments
let cwd = FileManager.default.currentDirectoryPath
var shaderPath = "\(cwd)/shaders/prefix_scan_radix.metal"
var outBenchPath = "\(cwd)/benchmarks.json"
var exportVerifyDir: String? = nil

var i = 1
while i < args.count {
    if args[i] == "--out", i + 1 < args.count {
        outBenchPath = args[i + 1]; i += 2
    } else if args[i] == "--shader", i + 1 < args.count {
        shaderPath = args[i + 1]; i += 2
    } else if args[i] == "--export-verify", i + 1 < args.count {
        exportVerifyDir = args[i + 1]; i += 2
    } else if args[i] == "--benchmark" {
        i += 1
    } else if args[i] == "--help" || args[i] == "-h" {
        print("Usage: ./metal-prefix-scan-radix [--benchmark] [--out benchmarks.json] [--export-verify <dir>]")
        exit(0)
    } else {
        fputs("Unknown argument: \(args[i])\n", stderr)
        exit(2)
    }
}

do {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        fputs("ERROR: No Metal GPU device available.\n", stderr)
        exit(1)
    }

    let engine = try MetalScanRadixEngine(device: device, queue: queue, shaderPath: shaderPath)
    let sizes = [65_536, 262_144, 1_048_576]
    let distributions = ["uniform", "zipf", "duplicates"]

    if let vdir = exportVerifyDir {
        try FileManager.default.createDirectory(atPath: vdir, withIntermediateDirectories: true)
    }

    let isoFmt = ISO8601DateFormatter()
    isoFmt.formatOptions = [.withInternetDateTime]
    let nowIso = isoFmt.string(from: Date())

    print("=== metal-prefix-scan-radix ===")
    print("GPU: \(device.name) | MaxTG: \(device.maxThreadsPerThreadgroup.width) | Timestamp: \(nowIso)")

    var scanRecords: [[String: Any]] = []
    for n in sizes {
        let res = engine.benchmarkPrefixScan(count: n, warmupRuns: 5, timedRuns: 25)
        print(String(format: "[BLELLOCH SCAN] N=%7d | GPU=%.3f ms (%.2f Melems/s, %.2f GB/s) | CPU=%.3f ms | Speedup=%.2fx | Mismatches=%d",
                     n, res.gpuMs, res.mElemsPerSec, res.gbPerSec, res.cpuMs, res.speedupVsCpu, res.mismatches))
        scanRecords.append([
            "count": n,
            "gpu_ms": round3(res.gpuMs),
            "wall_ms": round3(res.wallMs),
            "cpu_ms": round3(res.cpuMs),
            "gpu_melems_per_sec": round2(res.mElemsPerSec),
            "gpu_bandwidth_gb_s": round2(res.gbPerSec),
            "speedup_vs_cpu": round2(res.speedupVsCpu),
            "mismatches": res.mismatches
        ])
        if let vdir = exportVerifyDir, n == 65_536 {
            try writeUInt32File(res.inputSample, to: "\(vdir)/scan_65536_in.bin")
            try writeUInt32File(res.gpuOutput, to: "\(vdir)/scan_65536_gpu.bin")
        }
    }

    var sortRecords: [[String: Any]] = []
    var totalKeyMismatches = 0
    var totalStabilityMismatches = 0

    for (dIdx, dist) in distributions.enumerated() {
        for n in sizes {
            let seed: UInt64 = 0x20261230 ^ (UInt64(dIdx + 1) << 32) ^ UInt64(n)
            let keys = generateKeys(count: n, distribution: dist, seed: seed)
            let gpuTimed = (n == 1_048_576) ? 15 : 25
            let cpuTimed = (n == 1_048_576) ? 5 : 9
            let res = engine.benchmarkRadixSort(keys: keys, warmupRuns: 4, timedRuns: gpuTimed, cpuRuns: cpuTimed)
            totalKeyMismatches += res.keyMismatches
            totalStabilityMismatches += res.stabilityMismatches

            let distLabel = dist.padding(toLength: 10, withPad: " ", startingAt: 0)
            print("[RADIX SORT \(distLabel)] " + String(format: "N=%7d | GPU=%.3f ms (%.2f Mkeys/s) | CPU=%.3f ms (%.2f Mkeys/s) | Speedup=%.2fx | KeyErr=%d | StabErr=%d",
                         n, res.gpuMs, res.gpuMkeysPerSec, res.cpuMs, res.cpuMkeysPerSec, res.speedupVsCpu, res.keyMismatches, res.stabilityMismatches))

            sortRecords.append([
                "distribution": dist,
                "count": n,
                "gpu_ms": round3(res.gpuMs),
                "wall_ms": round3(res.wallMs),
                "cpu_ms": round3(res.cpuMs),
                "gpu_mkeys_per_sec": round2(res.gpuMkeysPerSec),
                "cpu_mkeys_per_sec": round2(res.cpuMkeysPerSec),
                "speedup_vs_cpu": round2(res.speedupVsCpu),
                "key_mismatches": res.keyMismatches,
                "stability_mismatches": res.stabilityMismatches
            ])

            if let vdir = exportVerifyDir, n == 65_536 {
                try writeUInt32File(keys, to: "\(vdir)/radix_\(dist)_65536_in.bin")
                try writeUInt32File(res.sortedKeys, to: "\(vdir)/radix_\(dist)_65536_keys.bin")
                try writeUInt32File(res.sortedVals, to: "\(vdir)/radix_\(dist)_65536_vals.bin")
            }
        }
    }

    // Non-power-of-two edge-case verification (13,579 keys) when exporting verification buffers
    if let vdir = exportVerifyDir {
        let oddN = 13_579
        let oddKeys = generateKeys(count: oddN, distribution: "duplicates", seed: 0xDEAD2026)
        let oddRes = engine.benchmarkRadixSort(keys: oddKeys, warmupRuns: 1, timedRuns: 1, cpuRuns: 1)
        totalKeyMismatches += oddRes.keyMismatches
        totalStabilityMismatches += oddRes.stabilityMismatches
        try writeUInt32File(oddKeys, to: "\(vdir)/radix_odd_13579_in.bin")
        try writeUInt32File(oddRes.sortedKeys, to: "\(vdir)/radix_odd_13579_keys.bin")
        try writeUInt32File(oddRes.sortedVals, to: "\(vdir)/radix_odd_13579_vals.bin")
        print("[EDGE CASE] N=\(oddN) duplicates | KeyErr=\(oddRes.keyMismatches) | StabErr=\(oddRes.stabilityMismatches)")
    }

    let report: [String: Any] = [
        "benchmark_date": "2026-12-30",
        "timestamp_utc": nowIso,
        "gpu_device": device.name,
        "algorithm": [
            "prefix_scan": "Blelloch work-efficient exclusive prefix sum (512 elems/TG, 256 threads, bank-conflict-free SLM)",
            "radix_sort": "4-bit (16-bin) 8-pass stable LSD GPU radix sort (1,024 keys/TG, zero-atomic uint4 packed 16-bit Blelloch rank scan, coalesced SLM scatter)",
            "cpu_baseline": "Swift Array.sort() (Timsort, stable key-value sort)"
        ],
        "prefix_scan_results": scanRecords,
        "radix_sort_results": sortRecords,
        "parity_summary": [
            "total_key_mismatches": totalKeyMismatches,
            "total_stability_mismatches": totalStabilityMismatches
        ]
    ]

    let jsonData = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
    try jsonData.write(to: URL(fileURLWithPath: outBenchPath))
    print("Wrote benchmarks to \(outBenchPath)")

    if totalKeyMismatches != 0 || totalStabilityMismatches != 0 {
        fputs("FAIL: Parity mismatches detected!\n", stderr)
        exit(1)
    }
} catch {
    fputs("ERROR: \(error)\n", stderr)
    exit(1)
}
