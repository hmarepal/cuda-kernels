# FP32 matrix multiplication on the RTX 5080 Laptop GPU

2026-12-28. Baseline 1f93061. The original kernel moved unchanged to naive.cuh.
CUDA 13.5.79, cuBLAS version integer 131100, driver 620.85.02, AC power,
80 W reported cap, active display, unlocked clocks. Run from this directory.

```sh
nvcc -O3 -arch=native bench.cu -lcublas -o /tmp/hemal-gemm
/tmp/hemal-gemm pilot > /tmp/hemal-pilot.csv
/tmp/hemal-gemm > gemm.csv
/tmp/hemal-gemm > repeat.csv
python3 summarize.py gemm.csv repeat.csv
```

Prediction: block shape or unrolling will cut median device time relative to
the original 16×16 launch. Select the lowest median custom time per size
in gemm.csv and check that same configuration in repeat.csv. A slower
repeat than the baseline would undermine the recommendation for that size.
The summary also ranks each run independently.

Each thread computes one output with no explicit shared memory. Eight block
shapes test launch geometry alone on the original. The u variants combine
compile-time square dimensions, aligned launches without edge checks,
restricted pointers and the indicated unroll factor. c4 uses four partial
sums, which changes floating-point order. Only compare unroll factors within
the same shape and accumulator count to isolate that change. cuBLAS uses
pedantic FP32 GemmEx. All methods compute one row-major C = AB.

Seed 42, signed multiples of 1/64. Absolute partial sums in units of 1/4096
are bounded by 2048 × 63² < 2²⁴, so exact agreement is expected. Check
64 CPU double dot products against cuBLAS and every custom output against
cuBLAS before timing. This avoids tolerance ambiguity but does not measure
rounding error on arbitrary floats.

CUDA events around repeated launches on the default stream, reused buffers,
no transfers or allocation timed. One discarded round and one untimed launch
before each batch. Nine shuffled rounds. Custom batches contain 16, 6, 2
launches in ascending size order, cuBLAS batches ten times as many.
CSV times are per call in ms. Summary reports median, middle 50% and
conventional 2N³ FLOP throughput. Cache reuse, clock changes and display
activity affect results. No counters were collected to diagnose bottlenecks.

## Results

Median ms, first / repeat. The tuned column holds the first winner fixed.

| N | Configuration | Original | Tuned | cuBLAS |
|---|---|---|---|---|
| 512 | u16c4 32×4 | 0.16390 / 0.17369 | 0.14509 / 0.15354 | 0.03997 / 0.04064 |
| 1024 | u32 64×4 | 1.28034 / 1.36909 | 1.20252 / 1.29379 | 0.16549 / 0.17531 |
| 2048 | u32 32×16 | 11.06741 / 11.03770 | 10.09666 / 10.18011 | 1.09804 / 1.08816 |

All checks passed. Only the 2048 winner ranked first twice. At 1024 the
original 64×2 launch beat the selected rewrite on repeat. Timing ranges
overlap, so avoid treating small differences as definitive. The library
advantage was much larger than any tuning gain. This search does not
establish an absolute maximum or isolate the reason for the library gap.
