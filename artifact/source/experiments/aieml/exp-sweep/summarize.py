import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

root = Path(__file__).resolve().parent
os.chdir(root)
parser = root.parent / 'parse_trace.py'
rows = []
for op in [2]:
    for impl in range(4):
        if (op, impl) == (1, 2):
            continue
        for rep in range(10):
            name = f'{op}_{impl}_{rep}'
            result = subprocess.run([sys.executable, str(parser), '--filename', f'trace_{name}.txt', '--mlir', 'aie.mlir', '--colshift', '1'], capture_output=True, text=True, check=True)
            events = json.loads(result.stdout)
            Path(f'trace_{name}.json').write_text(result.stdout)
            pairs = []
            start = None
            for e in events:
                if e.get('ph') != 'B':
                    continue
                if e.get('name') == 'INSTR_EVENT_0':
                    if start is not None:
                        raise RuntimeError(f'Duplicate start in {name}')
                    start = e['ts']
                elif e.get('name') == 'INSTR_EVENT_1':
                    if start is None:
                        raise RuntimeError(f'Stop without start in {name}')
                    pairs.append((start, e['ts']))
                    start = None
                    if len(pairs) == 48:
                        break
            if len(pairs) != 48:
                raise RuntimeError(f'{name}: only {len(pairs)} complete invocations')
            for sample, (start, stop) in enumerate(pairs):
                rows.append(dict(op=op, impl=impl, repeat=rep, sample=sample, start=start, stop=stop, raw_cycles=stop-start))
baseline = statistics.median(r['raw_cycles'] for r in rows if r['impl'] == 0)
for r in rows:
    r['baseline_cycles'] = baseline
    r['adjusted_cycles'] = r['raw_cycles'] - baseline
with open('cycles.csv', 'w') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
numeric = []
for p in sorted(root.glob('numeric_[012]_[0123]_*.csv')):
    numeric.extend(r for r in csv.DictReader(p.open()) if int(r['sample']) < 48)
with open('numeric_outputs.csv', 'w') as f:
    writer = csv.DictWriter(f, fieldnames=list(numeric[0]))
    writer.writeheader()
    writer.writerows(numeric)
summary = []
for op, impl in sorted(set((r['op'], r['impl']) for r in rows)):
    cs = [r['raw_cycles'] for r in rows if (r['op'], r['impl']) == (op, impl)]
    ulps = [int(r['bf16_ulp']) for r in numeric if (int(r['op']), int(r['impl'])) == (op, impl)]
    item = dict(op=op, impl=impl, count=len(cs), min=min(cs), median=statistics.median(cs), max=max(cs), baseline=baseline, adjusted_median=statistics.median(cs)-baseline, max_bf16_ulp=max(ulps))
    summary.append(item)
    print(item)
with open('summary.csv', 'w') as f:
    writer=csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
