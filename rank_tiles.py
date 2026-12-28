import csv
import statistics as stats
import sys
from collections import defaultdict

for path in sys.argv[1:]:
    times = defaultdict(list)
    with open(path) as data:
        for row in csv.DictReader(data):
            key = int(row['n']), row['variant'], int(row['x']), int(row['y'])
            times[key].append(float(row['ms']))
    for n in sorted({k[0] for k in times}):
        base = stats.median(times[n,'cublas',0,0])
        print(path, n, 'variant width height median_ms [Q1,Q3] TFLOP/s speedup')
        for k in sorted((k for k in times if k[0]==n),key=lambda k:stats.median(times[k])):
            assert len(times[k]) == 9
            a,m,b = stats.quantiles(times[k],method='inclusive')
            print(*k[1:], f'{m:.5f} [{a:.5f},{b:.5f}] {2*n**3/m/1e9:.2f} {base/m:.3f}x')
