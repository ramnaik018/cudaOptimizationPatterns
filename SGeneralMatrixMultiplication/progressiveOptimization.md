# CUDA SGEMM — Optimization Journey

GPU used: **NVIDIA A30** (24 GB HBM2, driver 580.126.20, CUDA 13.0)

This document tracks each optimization stage of a CUDA **SGEMM** (Single-precision General Matrix Multiplication) kernel, from a naive baseline up to a shared-memory tiled implementation. The kernels compute `C = A × B`, with `A` of size `M×K`, `B` of size `K×N` and `C` of size `M×N`, all stored row-major. In every benchmark here the matrices are square (`M = N = K`).

Unlike transpose, SGEMM is **compute-heavy**: it performs `2·N³` floating-point operations (one multiply and one add per step of every dot product) on only `3·N²` elements of data. That makes the question for each version different from the transpose case. It is not "how close are we to memory bandwidth?" but "how well do we keep the FP32 units fed?". Performance is reported as **GFLOP/s**, computed as `2·N³ / time`.

<details>
<summary>Underlying GPU details (<code>nvidia-smi</code>)</summary>

```
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.126.20             Driver Version: 580.126.20     CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA A30                     On  |   00000000:01:00.0 Off |                    0 |
| N/A   27C    P0             27W /  165W |       0MiB /  24576MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+
```

</details>

**Reference ceilings (NVIDIA A30 datasheet, not measured here):** ~10.3 TFLOP/s peak FP32 and ~933 GB/s HBM2 bandwidth. The "% of peak" figures in the summary are taken against the 10.3 TFLOP/s number.

---

## Version 1 — Naive SGEMM

The most direct translation of the maths: **one thread computes one cell of `C`**. Each thread walks along its row of `A` and its column of `B`, accumulating the dot product in a register, then writes a single result.

**The problem is the thread-to-cell mapping.** In this version the matrix *row* follows the fast-changing thread index (`threadIdx.x`) and the *column* follows the slow-changing one (`threadIdx.y`). Threads in a warp are numbered along `threadIdx.x`, so the 32 threads of a warp are 32 consecutive **rows** of the same column. In row-major storage, consecutive rows are `N` elements apart, so the warp's accesses are strided by `N`:

| Access | Address pattern across a warp | Result |
|---|---|---|
| `A[row * K + k]` (read) | 32 different rows → stride `K` | **Uncoalesced** — 32 separate sectors per request |
| `B[k * N + col]` (read) | all 32 threads share the same `col` | Broadcast — a single sector, no waste |
| `C[row * N + col]` (write) | 32 different rows → stride `N` | **Uncoalesced** — 32 separate sectors per request |

- For the strided accesses, each thread touches its own 32-byte sector but uses only 4 bytes of it, so roughly **12.5%** of the fetched bytes are useful (the same effect that hurt the naive transpose).
- Across the `k` loop, L1 can catch some of the repeated sectors, which is why this is slow rather than catastrophic. But the access pattern is still hostile to the memory system, and the FP32 units sit idle waiting on loads.
- There is also no data reuse by design: every thread independently reads `2N` values from global memory, so the kernel as a whole issues `2N³` global loads.

```
$ nvcc 01_naive_SGEMM.cu -O3 -o 01_naive_SGEMM
$ ./01_naive_SGEMM
performanc : 122.672 GFlopPerSec
Verification PASSED!
```

That is only about **1.2%** of the A30's peak FP32 throughput. Everything below is measured against this baseline.

---

## Version 2 — Coalesced Global Memory Access

**The only change is the thread-to-cell mapping.** The column index now follows the fast-changing thread index (`threadIdx.x`) and the row follows the slow one (`threadIdx.y`). The arithmetic and the number of loads are identical to Version 1. Only *which element each lane in a warp touches* has changed.

Now the 32 threads of a warp are 32 consecutive **columns** of the same row, which are adjacent in memory:

| Access | Address pattern across a warp | Result |
|---|---|---|
| `A[row * K + k]` (read) | all 32 threads share the same `row` | Broadcast — a single sector |
| `B[k * N + col]` (read) | 32 consecutive columns → 32 consecutive floats | **Coalesced** — 128 contiguous bytes, 100% used |
| `C[row * N + col]` (write) | 32 consecutive columns | **Coalesced** — 128 contiguous bytes, 100% used |

- Every warp-level request now maps to the minimum number of sectors: 1 sector for `A`, 4 for `B`, 4 for the write of `C`.
- This is a free win. Only the thread-to-cell mapping changes, yet it is roughly a **10× speedup** over the naive kernel.
- What it does *not* fix is data reuse. Each element of `A` is still fetched from global memory by all `N` threads in its row, and each element of `B` by all `N` threads in its column. The L1/L2 caches soak up a lot of this repeated traffic, but the kernel is still limited by how fast it can pull operands through the cache hierarchy.

```
$ nvcc 02_coalescedGlobal_SGEMM.cu -O3 -o 02_coalescedGlobal_SGEMM
$ ./02_coalescedGlobal_SGEMM
performanc : 1242.61 GFlopPerSec
Verification PASSED!

$ ./02_coalescedGlobal_SGEMM        (N = 2048)
performanc : 1329.85 GFlopsPerSec - for N 2048
Verification PASSED!
```

---

## Version 3 — Tiled SGEMM (shared memory)

Version 2 fixed *how* we read from global memory. Version 3 fixes *how often*. The idea is to stage a small patch of `A` and a small patch of `B` in **shared memory**, an on-chip scratchpad that is far faster than global memory, and let every thread in the block reuse it.

**Mental model of the flow:**

1. Each block owns one `TILE_SIZE × TILE_SIZE` tile of `C`. Each thread owns one cell within it and keeps its running sum in a register (`partialSum`).
2. The block slides a window across the shared `K` dimension in steps of `TILE_SIZE`. That is `numTiles = ceil(K / TILE_SIZE)` iterations.
3. **Delivery:** in each iteration, every thread loads exactly one element of `A` and one element of `B` into the shared tiles `tileA` and `tileB`. `__syncthreads()` makes sure the whole tile has landed before anyone reads it.
4. **Multiply:** each thread runs `TILE_SIZE` fused multiply-adds, reading *only* from shared memory.
5. A second `__syncthreads()` ensures nobody is still reading the current tile before the next iteration overwrites it.
6. After the loop, each thread writes its single result to `C`.

**Why this helps:** a value loaded into shared memory is used by `TILE_SIZE` threads instead of being fetched separately by each of them. Global loads of `A` and `B` drop by a factor of `TILE_SIZE` (from `2N³` to `2N³ / TILE_SIZE`), and the inner loop now runs at shared-memory speed.

### Which index loads what

The shared tiles are exact copies of a patch of the global matrices. The tile *slot* is addressed with local coordinates, and the *global read* uses the global coordinates of the same cell:

| | Fixed during the loop | Slides along `K` | Shared slot |
|---|---|---|---|
| **A** | row = `outRow` | column = `tileStartK + localCol` | `tileA[localRow][localCol]` |
| **B** | column = `outCol` | row = `tileStartK + localRow` | `tileB[localRow][localCol]` |

- `A`'s `K` axis is its columns and `B`'s `K` axis is its rows, which is why `A`'s slide uses `localCol` and `B`'s slide uses `localRow`.
- A thread does not load the data it will use itself. Thread `(r, c)` fetches `A`'s `k = c` and `B`'s `k = r`, which is one cell of a cooperative tile. The multiply loop later reads all `TILE_SIZE` values from shared memory.
- **Row strides:** `A[outRow * K + globalColA]` uses `A`'s column count `K`, and `B[globalRowB * N + outCol]` uses `B`'s column count `N`.
- **Coalescing is preserved:** `threadIdx.x` (`localCol`) varies fastest, and in both `A` and `B` it maps to adjacent addresses, so both tile loads are coalesced.

### Boundary checks

Each load checks its **own matrix's** two axes, against its own dimensions:

- `A`: `outRow < M` (row axis) **and** `globalColA < K` (the `K` axis)
- `B`: `globalRowB < K` (the `K` axis) **and** `outCol < N` (column axis)

Out-of-range cells are filled with `0.0f`. This lets the multiply loop run all `TILE_SIZE` steps with no branch, since zeros contribute nothing to the sum. Both tiles must be padded, because shared memory is uninitialized and `0 × garbage` can be NaN or Inf. Two things to avoid:

- **No early `return` for out-of-range threads.** Every thread has to reach `__syncthreads()`, and edge threads also load cells that other threads need.
- **Don't guard both loads with `outRow < M && outCol < N`.** That would zero cells that valid threads still need. The combined guard belongs only on the final write to `C`.

```
$ nvcc 03_tiled_SGEMM.cu -O3 -o 03_tiled_SGEMM
$ ./03_tiled_SGEMM        (N = 1024)
performanc : 1789.46 GFlopsPerSec for n value 1024
Verification PASSED!

$ ./03_tiled_SGEMM        (N = 2048)
performanc : 2097.35 GFlopsPerSec -> for N value 2048
Verification PASSED!
```

At `N = 2048`, that is about **1.58×** the coalesced kernel (2097 vs 1330 GFLOP/s).

At roughly **20%** of peak, this kernel is still far from the hardware limit. Each fused multiply-add still needs two shared-memory loads (`tileA[...]` and `tileB[...]`), so the inner loop is now bound by shared-memory and load/store throughput rather than by global bandwidth. That is the motivation for the next stage, where each thread computes several outputs and reuses operands from registers.

---

## Summary

| Version | Technique | GFLOP/s | N | % of FP32 peak¹ |
|---|---|---|---|---|
| 1 | Naive (uncoalesced `A` reads and `C` writes) | 122.7 | not recorded | ~1.2% |
| 2 | Coalesced global memory access | 1242.6 | not recorded | ~12.1% |
| 2 | Coalesced global memory access | 1329.9 | 2048 | ~12.9% |
| 3 | Tiled, shared memory | 1789.5 | 1024 | ~17.4% |
| 3 | Tiled, shared memory | 2097.4 | 2048 | ~20.4% |

¹ Against the A30 datasheet peak of ~10.3 TFLOP/s FP32. Rows with different `N` are not directly comparable, and the `N` used for the first two measurements was not recorded.

### CUDA Matrix Multiplication Optimization Progression

Approximate performance progression on an **RTX A6000** (from a widely read SGEMM optimization write-up, recalled from memory—the shape of the curve is the main takeaway):

| Optimization Step | Approx. % of cuBLAS |
| :--- | :--- |
| Naive | ~1% |
| Global Memory Coalescing | ~8% |
| Shared Memory Tiling | ~13% |
| 1D Register Tiling | ~37% |
| 2D Register Tiling | ~69% |
| Vectorized Memory Access | ~78% |
| Warp Tiling | ~94% |
