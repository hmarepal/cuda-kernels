"""Print median and interquartile range in ms for each selected configuration."""
import csv
import statistics as stats
import sys
from collections import defaultdict

winners = {}
for path in sys.argv[1:]:
    groups = defaultdict(list)
    with open(path) as f:
        for n, variant, x, y, trial, ms in list(csv.reader(f))[1:]:
            groups[int(n), variant, int(x), int(y)].append(float(ms))
    for n in sorted({k[0] for k in groups}):
        keys = sorted((k for k in groups if k[0] == n), key=lambda k: stats.median(groups[k]))
        assert len(keys) == 57 and all(len(groups[k]) == 9 for k in keys)
        base = n, "original", 16, 16
        selected = [base, next(k for k in keys if k[1] == "original")]
        selected.append(winners.setdefault(n, next(k for k in keys if k[1] != "cublas")))
        selected += [k for k in keys if k[1] != "cublas"][:3]
        selected += [(n, "cublas", 0, 0)]
        print(path, n, "median [Q1,Q3] ms, TFLOP/s, speedup")
        for k in dict.fromkeys(selected):
            q1, m, q3 = stats.quantiles(groups[k], method="inclusive")
            print(*k[1:], f"{m:.5f} [{q1:.5f},{q3:.5f}] {2*n**3/m/1e9:.3f} {stats.median(groups[base])/m:.2f}x")
