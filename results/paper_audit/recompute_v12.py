"""Audit version 12 using existing raw-data aggregators; preserve version 9 outputs."""
from pathlib import Path
import csv
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'v12'
OUT.mkdir(exist_ok=True)
source = (HERE / 'recompute.py').read_text()
source = source.replace('OUT=Path(__file__).resolve().parent', 'OUT=Path(__file__).resolve().parent / "v12"')
source = source.replace("(OUT/'DAIE_HPCA_9.txt')", "(OUT.parent/'DAIE_HPCA_12.txt')")
source = source.replace("page=text.split('===== PAGE 7 =====')[1].split('===== PAGE 8 =====')[0]", 'page=text')
exec(compile(source, str(HERE / 'recompute.py'), 'exec'))

data = pd.read_csv(HERE.parent / 'vck5000_sparse_dense/20261006_224459/valid_summary.csv')
data['absolute_mi_error'] = data.mi_diff.abs()
data[['variant','mode','size','mi_cpu','mi_hw','mi_diff','absolute_mi_error']].to_csv(OUT/'mi_errors.csv', index=False)
print('MI absolute errors (one fixed image pair per case):')
print(data.groupby(['mode','size']).absolute_mi_error.agg(['min','max']).to_string())

functions = ['log','log2','log10','inv','exp','exp2','exp10']
safe = [366,356,366,334,233,200,252]
unsafe = [247,237,247,229,126,100,129]
scalar_min = [303,311,678,281,296,304,304]
scalar_max = [3505,3512,4127,329,3170,3178,3165]
rows=[]
for fn,s,u,lo,hi in zip(functions,safe,unsafe,scalar_min,scalar_max):
    rows.append(dict(function=fn,safe_cc_per_element=s/8,unsafe_cc_per_element=u/8,
                     safe_ratio_of_minima=lo/(s/8),safe_ratio_of_maxima=hi/((295 if fn=='exp2' else s)/8),
                     safe_upper_envelope=hi/(s/8),unsafe_low=lo/(u/8),unsafe_high=hi/(u/8)))
pd.DataFrame(rows).to_csv(OUT/'table_vi_arithmetic.csv',index=False)
print('Table VI arithmetic (printed numbers only, not raw hardware verification):')
print(pd.DataFrame(rows).to_string(index=False))
print('Memory ratios:', (4096+1568)/1744, (4096+1568)/3344)
checks=pd.read_csv(OUT/'cpu_table_verification.csv')
assert len(checks)==60 and checks.match.all()
