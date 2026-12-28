"""Extract LDS source totals and hardware counters from Nsight 2026.4.1."""
from pathlib import Path
import sys

for arg in sys.argv[1:]:
    directory = Path(arg)
    for line in (directory/'details').read_text().splitlines():
        if any(k in line for k in ('void tiled','cutlass::Kernel','merge_partials(',
                'bank_conflicts_pipe_lsu_mem_shared_op_ld.sum','wavefronts_mem_shared_op_ld.sum',
                'Registers Per Thread','Waves Per SM','Eligible Warps Per Scheduler',
                'sm__pipe_tensor_cycles','Achieved Occupancy')):
            if 'merge_partials(' in line:
                break
            print(' '.join(line.split()))
    for kernel in (directory/'sass').read_text().split('Kernel Name')[1:]:
        totals = [0,0,0]
        for line in kernel.splitlines():
            if line.startswith('0x') and 'LDS' in line[19:79].split()[0].split('.'):
                fields=line[80:].split()
                for i in range(3):
                    totals[i]+=int(fields[15+i])
        print(''.join(s.strip() for s in kernel.split('----')[0].splitlines()),
              'LDS excessive, actual, ideal', *totals)
