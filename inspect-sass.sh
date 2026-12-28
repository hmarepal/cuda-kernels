#!/usr/bin/env bash
set -eu
dir=$(mktemp -d)
echo "$dir"
TILED_GEMM=1 GROUP_TILES=1 TILE_FINAL=1 PROFILE_GEMM=1 ncu --profile-from-start off --clock-control none --cache-control none --section SourceCounters --section LaunchStats --section Occupancy --section SchedulerStats --metrics l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum -o "$dir/report" "$1"
ncu -i "$dir/report.ncu-repz" --page source --print-source sass > "$dir/sass"
ncu -i "$dir/report.ncu-repz" --page details > "$dir/details"
