import csv
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
sizes = [int(n) for n in sys.argv[1:]] or [16,32,64,128,256,512,1024,2048]
labels = {1:'Safe DAIE',2:'MLIR-AIE LUT',3:'Unsafe DAIE'}
styles = {
    'Safe DAIE': dict(color='#0072B2', marker='o'),
    'MLIR-AIE LUT': dict(color='#D55E00', marker='s'),
    'Unsafe DAIE': dict(color='#009E73', marker='^'),
}
rows = []
for n in sizes:
    for r in csv.DictReader((root/f'n{n}'/'summary.csv').open()):
        impl = int(r['impl'])
        if impl == 0: continue
        if int(r['max_bf16_ulp']) > 1:
            raise RuntimeError(f'Accuracy failure: n={n}, impl={impl}, {r}')
        cc = float(r['adjusted_median'])
        rows.append(dict(elements=n,implementation=labels[impl],samples=r['count'],adjusted_median_cc=cc,cc_per_element=cc/n,raw_min=r['min'],raw_max=r['max'],max_bf16_ulp=r['max_bf16_ulp']))
with (root/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
for label in labels.values():
    rs=[r for r in rows if r['implementation']==label]
    for ax,key in zip(axes,['adjusted_median_cc','cc_per_element']):
        ax.plot(sizes,[r[key] for r in rs],label=label,
                **styles[label], markersize=9, markeredgecolor='black',
                markeredgewidth=0.7)
for ax in axes:
    ax.set_xscale('log',base=2); ax.set_xticks(sizes,labels=[str(n) for n in sizes]); ax.grid(True,alpha=.25); ax.set_xlabel('BF16 elements per block')
axes[0].set_yscale('log',base=2)
axes[0].set_ylabel('Adjusted median hardware cycles')
axes[1].set_ylabel('Adjusted cycles / element')
axes[1].legend()
fig.savefig(root/'performance.png',dpi=180)
fig.savefig(root/'performance.svg')
fig.savefig(root/'performance.pdf')
print('Saved summary.csv, performance.png, performance.svg and performance.pdf')
