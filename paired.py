"""Summarize paired two-kernel runs, preserving the run and round as a pair."""
import csv
import statistics as st
import sys
from collections import defaultdict

runs = defaultdict(list)
for name in sys.argv[1:]:
    pairs = defaultdict(dict)
    with open(name) as f:
        for row in csv.DictReader(f):
            key = int(row['n']), int(row['round'])
            lib = row['variant'] == 'cublas'
            assert lib not in pairs[key]
            pairs[key][lib] = float(row['ms'])
    for n in {n for n, r in pairs}:
        runs[n].append([(pairs[n,r][False],pairs[n,r][True]) for r in range(9)])
for n, batches in sorted(runs.items()):
    data = sum(batches, [])
    a,b = map(st.median,zip(*data))
    ratios = [st.median(y)/st.median(x) for x,y in map(lambda batch:zip(*batch), batches)]
    print(n, 'custom, cuBLAS ms', a,b, 'speedup', round(b/a,4),
          'round wins',sum(x<y for x,y in data),len(data),
          'run ratios',*[round(r,4) for r in ratios])
