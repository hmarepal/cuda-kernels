#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
out=$(mktemp -d)
echo "Reports in $out"
nvcc -O3 -arch=native -lineinfo bench.cu -lcublas -o "$out/bench"
for run in 1 2 3; do
    PROFILE_GEMM=1 ncu --profile-from-start off --cache-control none --clock-control none \
        --set detailed --metrics lts__t_sectors_op_read.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed \
        -o "$out/run$run" "$out/bench"
    ncu -i "$out/run$run.ncu-repz" --page details > "$out/run$run.txt"
done
ncu -i "$out/run1.ncu-repz" --page source --print-source sass > "$out/sass.txt"
