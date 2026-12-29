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

## Nsight Compute 2026.4.1, 2026-12-28

Run `bash profile.sh` for three fresh 2048 captures, details and assembly.
See profile.txt for selected counters. Same correctness checks as above,
five warmups per variant then one profiled call each in fixed order.
Clocks and caches uncontrolled, multiple replay passes. Use the event
benchmark above for speed comparisons. An initial pilot also requested
DRAM byte counters that returned unavailable. DRAM throughput is available.

The original reached 95.84–95.92% L1/TEX throughput with only 1.19–1.28%
DRAM throughput. Nsight identified the load/store unit at about 95.5%.
This supports pressure on the on-chip load path, despite high cache hit
rates. The tuned variant still approaches peak L1/TEX throughput.
Occupancy measures resident warps relative to capacity, not SM coverage.

The cuBLAS CUTLASS SIMT path uses 210 registers/thread and 48 KiB dynamic
shared memory/block. Global-load sectors at L1 fell by a factor of 75.85
versus original. This ratio does not measure DRAM bytes or predict speedup.
Tensor pipe activity was zero. In the first capture, LDGSTS and LDS.128
show shared staging and these consecutive FFMA operands show register reuse
(destination, multiplicands, accumulator), with independent partial sums.

    R127, R132, R136, R127
    R128, R133, R136, R128
    R126, R133, R137, R126
    R125, R132, R137, R125

The counters cannot isolate the gain from each optimization. A controlled
next test would add only shared tiles to the original and compare sector
counts, load/store pressure and event times on the same inputs.

## FP32 retest at c10f865, 2026-12-28

Repeated the full event sweep above, redirecting to retest.csv and running
`python3 summarize.py gemm.csv retest.csv`. All checks passed. Original,
previously selected tuned and cuBLAS median ms respectively were
0.16915 / 0.15251 / 0.04043 (512), 1.36312 / 1.28051 / 0.17510 (1024)
and 10.92709 / 10.39002 / 1.11391 (2048). No custom median beat the
first cuBLAS median at its size. Same scalar kernels, no Tensor Core rewrite.

## Naive TF32 WMMA vs cuBLAS, 2026-12-28

Starting from 00f6c0b, test whether one 16×16 tile per warp without shared
staging beats the historical 1.09804 ms pedantic FP32 result at 2048.
Same inputs and checks, four warps/block, K steps of eight. Conversion is
timed inside the kernel. Equal batch lengths of 80, 30 and 10 respectively
per size, nine shuffled rounds per run. All elements matched pedantic FP32
on these binary fractions. Arbitrary FP32 inputs can lose precision.

```sh
nvcc -O3 -arch=native bench.cu -lcublas -o /tmp/hemal-tc
TENSOR_GEMM=1 /tmp/hemal-tc > tensor1.csv
TENSOR_GEMM=1 /tmp/hemal-tc > tensor2.csv
TENSOR_GEMM=1 PROFILE_GEMM=1 ncu --profile-from-start off --clock-control none --cache-control none --metrics sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum /tmp/hemal-tc
```

Median milliseconds, first / second run.

| N | WMMA TF32 | cuBLAS FP32 | cuBLAS fast TF32 |
|---|---|---|---|
| 512 | .04044 / .05296 | .03917 / .03398 | .01332 / .01193 |
| 1024 | .40438 / .46141 | .16442 / .15964 | .09129 / .08946 |
| 2048 | 2.23314 / 2.20446 | 1.03157 / 1.01990 | .71383 / .70871 |

At 2048 the WMMA middle 50% spans 2.204–2.281 and 2.172–2.226 ms.
Both miss the target. In the separate Nsight capture (tensor-profile.txt)
WMMA requested six times as many L1 global-load sectors as fast TF32
cuBLAS. Tensor pipe activity was 65.79% vs 93.87%. This suggests testing
reuse across warps, without isolating the cost of redundant loads.

## CUDA core tiling vs pedantic FP32 cuBLAS, 2026-12-28

Starting at 35b794b. Test whether shared staging, vector loads and register
tiles together reduce warm median device time below cuBLAS. Same machine,
input seed, correctness checks and event method as above. Each side gets
80/30/10 calls per batch at 512/1024/2048. All checks passed.

tiled1.csv records the initial 12 candidates. tiled-search.csv adds taller
register tiles and warp mappings. CSV x/y are output tile width/height.
tileKdD uses K steps of K and D=1 enables two shared buffers. hHkKwR
changes register height H and warp mapping R. Final picks use 64 rows ×
128 columns per block, 8×8 per thread and double buffering, K=8 for 512
and 16 otherwise. tile-final1–3 tested those picks. tile-group.csv tested
reordering blocks in groups of G rows (kKgG). The small 2048 search wins
did not hold up in either series of follow-ups. The final build explicitly
aligns shared B to 16 bytes and uses group 8 at 2048 in runs 4–6.

Pooled median ms across 27 rounds from tile-final4–6, with paired wins.
See rank_tiles.py for individual run medians and interquartile ranges.

| N | Custom | cuBLAS | Custom wins |
|---|---|---|---|
| 512 | 0.030374 | 0.036176 | 27/27 |
| 1024 | 0.180156 | 0.170257 | 5/27 |
| 2048 | 1.132643 | 1.102746 | 11/27 |

Nsight at 2048 showed zero Tensor activity on both sides (tile-profile.txt
and tile-group-profile.txt). Grouping did not reduce global-load sectors.
The 512 win applies to these aligned, repeatedly reused buffers, clock
conditions and library mode. No claim about general shapes or cold inputs.

```sh
nvcc -O3 -arch=native bench.cu -lcublas -o /tmp/tiles
TILED_GEMM=1 /tmp/tiles > /tmp/search.csv
for i in 4 5 6; do
  TILED_GEMM=1 GROUP_TILES=1 TILE_FINAL=1 ORDER_SEED=$i /tmp/tiles > /tmp/final$i.csv
done
python3 rank_tiles.py /tmp/final[456].csv
TILED_GEMM=1 GROUP_TILES=1 TILE_FINAL=1 PROFILE_GEMM=1 ncu --profile-from-start off --clock-control none --cache-control none --metrics sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum /tmp/tiles
```

## FP32 assembly and asynchronous copies, 2026-12-28

Baseline f74eff1. Nsight Compute SourceCounters at 2048 showed cuBLAS
cutlass_80_simt_sgemm_256x128_8x4_nn_align1 using LDGSTS for direct copies.
See sass-results.txt lines 1–10 (before) and 11–20 (after). These are
executed warp instruction counts grouped by opcode, including predicated
instructions, not bytes. cuBLAS executed 3,293,184 LDGSTS. Our tiled kernel
went from zero to 3,145,728, eliminating separate LDG and STS. Shared store
bank conflicts went from 6,713,272 to zero. Both tensor counters were zero.
SourceCounters uses multiple passes and unlocked clocks. Event timing is separate.

Hypothesis: staging both inputs directly will beat pedantic cuBLAS at 2048.
copies.csv and fixed.csv explore K, padding P in floats, async mode A
(0 synchronous, 1 B only, 2 both), group G and compile-time N (fixed).
Early unbraced constexpr branches around unroll pragmas produced incorrect
outputs and missing FFMA. Braces restored both K=8 and K=16 validation.
No failed timings included. The selected kernel changes A load width and
padding as well as copying, so attribution to any single change is uncertain.

Frozen validation uses the same 64×128 tile, 8×8/thread, K16 P4 A2 G8 at
1024 and 2048, earlier synchronous K8 at 512. Same event protocol and
exact checks as the tiling experiment, nine paired rounds per run. Seeds
11–16 change order, 21–26 also change the inputs. All passed. Pooled
median ms, wins by paired round and by run median against same-run cuBLAS.

| N | Custom | cuBLAS | Round wins | Run wins |
|---|---|---|---|---|
| 512 | .028813 | .035750 | 108/108 | 12/12 |
| 1024 | .174046 | .172021 | 33/108 | 0/12 |
| 2048 | 1.075917 | 1.125835 | 78/108 | 11/12 |

At 2048 per-run speedups range from 0.987 to 1.080. Earlier and later
six-run pools yielded 1.045× and 1.050×. These are short repeated warm
runs on one laptop, with correlated clocks and exactly representable data.
The secondary 1024 search (small.csv) tested tile shape and group changes.
Its G16 winner lost on repeat (small-31 through 36, 2/6 run wins, .172203
vs .170299 ms). No reliable 1024 win.

Run in a clean shell. Use fresh output paths to preserve original records.

```sh
nvcc -O3 -arch=native bench.cu -lcublas -o /tmp/sgemm
bash inspect-sass.sh /tmp/sgemm
export TILED_GEMM=1 COPY_TEST=1
/tmp/sgemm > /tmp/copies.csv
FIXED_TEST=1 /tmp/sgemm > /tmp/fixed.csv
SMALL_TEST=1 /tmp/sgemm > /tmp/small.csv
export COPY_FINAL=1
bash inspect-sass.sh /tmp/sgemm
# Run python3 sass_counts.py on the sass file in each printed directory.
for i in {11..16}; do ORDER_SEED=$i /tmp/sgemm > /tmp/copy-$i.csv; done
for i in {21..26}; do INPUT_SEED=$i ORDER_SEED=$i /tmp/sgemm > /tmp/copy-$i.csv; done
for i in {31..36}; do SMALL_TEST=1 INPUT_SEED=$i ORDER_SEED=$i /tmp/sgemm > /tmp/small-$i.csv; done
python3 paired.py /tmp/copy-*.csv
python3 paired.py /tmp/small-*.csv
```

## 1024 scheduling, shared loads and registers, 2026-12-28

Baseline 166f247. Same hardware, pedantic FP32 reference, exact input family
and warm event protocol. Tested whether remapping lanes or increasing work
per thread closes the 1024 gap. banks.csv is the initial sweep. bank-all.csv
adds a third warp mapping and a split-K candidate. At 1024 with K8 and
64×128 blocks, H8 to H16 increased the register tile from 8×8 to 16×8
and halved threads per block. Median time rose from 0.179 to 0.214 ms.
The H16 pilot profile reached 255 registers and 8.86% occupancy. The usual
K16 H8 baseline used 149. This changes more than the register count.

Nsight at 1024 shows a different cuBLAS launch from 2048. Its grid has 256
blocks versus our original 128. Giving each output tile two independent
K partitions improved the main kernel's eligible warps per scheduler from
1.33 to 1.62 and waves per SM from 0.71 to 1.42. This supports a scheduling
explanation without proving it is the only factor. Both use 149 registers.
A second kernel sums the partial results inside the timer, using an extra
4 MiB at 1024. Split-K changes summation order for arbitrary floats.
compare-53 through 55 directly compare both strategies and lane mappings.
At 1024 split medians were 158–159 us vs 175–183 us unsplit. At 2048
splitting was slower in two of three runs, so retain the original there.

bank-profile.txt contains selected counters and summed LDS source statistics
at 1024, 2048 and the earlier 1024 H16 pilot. The instruction view shows
zero excessive shared-load wavefronts in all three mappings. Aggregate
conflicts persist (902 unsplit vs 16074 split at 1024, 32299 unsplit at
2048). These counters do not establish a cycle penalty or identify its
source. The faster split variant had more reported conflicts.

Frozen bank-41 through 52 runs with independent input and order seeds,
nine paired rounds per run. All exact checks passed. Pooled medians in ms.

| N | Selected | Custom | cuBLAS | Round wins | Run wins |
|---|---|---|---|---|---|
|1024|split|0.158781|0.173943|101/108|12/12|
|2048|unsplit|1.076941|1.109454|69/108|11/12|

bank-check.csv is a separate seed 56 regression after CLI cleanup.
Use BANK_TEST=final for the selected 1024 and 2048 paths. No change to
COPY_FINAL. BANK_TEST=all runs the sweep and compare runs the ablation.

```sh
nvcc -O3 -arch=native bench.cu -lcublas -o /tmp/bank
for i in {41..52}; do BANK_TEST=final INPUT_SEED=$i ORDER_SEED=$i /tmp/bank > /tmp/bank-$i.csv; done
python3 paired.py /tmp/bank-??.csv
PROFILE_1024=1 BANK_TEST=compare bash inspect-sass.sh /tmp/bank
BANK_TEST=compare bash inspect-sass.sh /tmp/bank
PROFILE_1024=1 BANK_TEST=64x128k8h16w0p4 bash inspect-sass.sh /tmp/bank
# Pass the three printed directories to python3 bank-report.py in order.
```

## TF32 warp reuse and shared staging, 2026-12-28

Starting at 2089641. Test whether reusing WMMA fragments across several
outputs and staging inputs once per block closes the gap to fast TF32.
Same laptop, inputs, exact checks, CUDA events and batch sizes as the
naive TF32 study. tf-search.csv covers six staged kernels. tf-direct.csv
adds four direct-load controls. wmRSkK means R by S accumulator fragments
per warp, depth K per stage. directRS bypasses staging. CSV x,y represent
output tile width and height for these variants, block dimensions for wmma.
The old scalar FP32 implementation remains separate.

Pooled median milliseconds in tf-61 through tf-63 (27 rounds, varied data
and order). Report the same wm22k8 tile across sizes for comparison.

| N | Naive | wm22k8 | cuBLAS pedantic | cuBLAS fast TF32 |
|---|---|---|---|---|
|512|.03267|.03100|.03344|.01050|
|1024|.37220|.21773|.17919|.09618|
|2048|2.28367|1.60945|1.05537|.73848|

2048 middle 50% was 1.503–1.790 ms staged and .681–.813 ms fast cuBLAS.
All checks passed on the exactly representable inputs. This does not
establish accuracy for arbitrary floats. The 512 gain is small relative
to timing variation. In tf-profile.txt the staged and library TF32 paths
have identical global-load sector counts at L1. Active tensor cycles alone
do not measure FLOPs per cycle. No single cause of the gap was isolated.

Run from a shell with other benchmark modes unset.

```sh
nvcc -O3 -arch=native bench.cu -lcublas -o /tmp/tfopt2
export TENSOR_GEMM=1 STAGED_TF32=1
for i in 61 62 63; do INPUT_SEED=$i ORDER_SEED=$i /tmp/tfopt2 > /tmp/tf-$i.csv; done
python3 rank_tiles.py /tmp/tf-6?.csv
PROFILE_GEMM=1 ncu --profile-from-start off --cache-control none --clock-control none --metrics sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum /tmp/tfopt2
```
