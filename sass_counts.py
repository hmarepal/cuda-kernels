"""Count executed warp instructions by opcode in Nsight 2026.4 source output."""
import collections
import sys

for kernel in open(sys.argv[1]).read().split("Kernel Name")[1:]:
    counts = collections.Counter()
    for line in kernel.splitlines():
        if not line.startswith("0x"):
            continue
        op = line[19:79].split()
        fields = line[80:].split()
        if len(fields)>=4 and fields[3].isdigit():
            counts[op[int(op[0].startswith('@'))].split('.')[0]] += int(fields[3])
    name = "".join(line.strip() for line in kernel.split("----")[0].splitlines())
    print(name, {op: counts[op] for op in ("FFMA","LDGSTS","LDG","LDS","STS","BAR","DEPBAR")})
