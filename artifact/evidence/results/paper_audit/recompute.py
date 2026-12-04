"""Recompute paper (9) ratios from the archived experiments and CPU CSVs."""
from pathlib import Path
import sys, csv, json, math
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from plot_legacy_new_scalar import make_aie_dataframe
OUT=Path(__file__).resolve().parent

def gm(x): return math.exp(sum(map(math.log,x))/len(x))
def dump(name, rows):
 with (OUT/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
legacy=make_aie_dataframe(str(ROOT/'legacy/vck5000/results_aie'))
sizes=[512,1024,2048,4096]
lat={(str(c),int(s)):float(g.t_total_ms.mean()) for (c,s),g in legacy.groupby(['config','rows'],observed=True)}
power={'hephaestus-b':38,'hephaestus-u-25':36,'hephaestus-scalar-1plus1':21,'1plus1':21,'1plus8':21,'1plus16':22,'1plus32-8-4':23,'1plus32-16-2':23}
registry=json.loads((ROOT/'vck5000_sparse_dense/CURRENT.json').read_text())
new=pd.read_csv(ROOT/'vck5000_sparse_dense'/registry['summary'])
rows=[];aggs=[]
for scalar in ['old','sparse','dense']:
 for candidate in ['1plus1','1plus8','1plus16','1plus32-8-4','1plus32-16-2']:
  for baseline in ['hephaestus-u-25','hephaestus-b','scalar']:
   ratios=[];energies=[]
   for s in sizes:
    bt=lat[('hephaestus-scalar-1plus1',s)] if baseline=='scalar' and scalar=='old' else float(new[(new.variant=='1+1scalarmath')&(new['mode']==scalar)&(new['size']==s)].iloc[0].t_total_mean_ms) if baseline=='scalar' else lat[(baseline,s)]
    bp=21 if baseline=='scalar' else power[baseline]
    ct=lat[(candidate,s)];ratio=bt/ct;er=ratio*bp/power[candidate]
    ratios.append(ratio);energies.append(er)
    rows.append(dict(scalar_baseline=scalar,baseline=baseline,candidate=candidate,size=s,baseline_ms=bt,candidate_ms=ct,speedup=ratio,energy_ratio=er))
   aggs.append(dict(scalar_baseline=scalar,baseline=baseline,candidate=candidate,arithmetic_mean_speedup=sum(ratios)/4,geomean_speedup=gm(ratios),min_speedup=min(ratios),max_speedup=max(ratios),arithmetic_mean_energy_ratio=sum(energies)/4,geomean_energy_ratio=gm(energies),energy_saving_pct_from_geomean=100*(1-1/gm(energies)),mean_per_size_energy_saving_pct=sum(100*(1-1/e) for e in energies)/4))
dump('vck5000_ratios.csv',rows);dump('vck5000_aggregates.csv',aggs)
# Tables III-V: match same functions, every SLEEF/Highway row listed.
cpurows=[];summary=[]
for platform,path in [('AVX-512',ROOT/'x86-stellar-20260728-142643/throughput.csv'),('NEON (Apple M5)',ROOT/'arm_seven_function_exhaustive_throughput.csv')]:
 d=pd.read_csv(path);d['ns_vec']=1e9/d.vectors_per_s
 for family,functions in [('log',['log2','log','log10']),('exp',['exp2','exp','exp10']),('inv',['inv'])]:
  for fn in functions:
   daie=d[(d.function==fn)&(d.library=='daie')&(d.variant=='safe')].iloc[0]
   comps=d[(d.function==fn)&(d.library.isin(['sleef','highway'] if family!='inv' else ['native','highway']))]
   if fn=='exp10': comps=comps[comps.library=='sleef'] # Table IV excludes Highway derived exp10 rows.
   for c in comps.itertuples():
    cpurows.append(dict(platform=platform,family=family,function=fn,competitor=c.implementation,daie_ns=daie.ns_vec,competitor_ns=c.ns_vec,speedup=c.ns_vec/daie.ns_vec,slowdown=daie.ns_vec/c.ns_vec))
  selected=[r for r in cpurows if r['platform']==platform and r['family']==family]
  summary.append(dict(platform=platform,family=family,n=len(selected),geomean_speedup=gm([r['speedup'] for r in selected]),geomean_slowdown=gm([r['slowdown'] for r in selected]),min_speedup=min(r['speedup'] for r in selected),max_speedup=max(r['speedup'] for r in selected)))
dump('cpu_primitive_ratios.csv',cpurows);dump('cpu_primitive_aggregates.csv',summary)
se=pd.read_csv(ROOT/'softmax_entropy.csv').drop_duplicates(['machine','isa','precision','workload','implementation','variant'],keep='last')
serows=[]
for r in se.itertuples():
 b=se[(se.machine==r.machine)&(se.workload==r.workload)&(se.library=='libm')].iloc[0]
 serows.append(dict(machine=r.machine,isa=r.isa,workload=r.workload,implementation=r.implementation,library=r.library,variant=r.variant,speedup=r.throughput_elements_per_s/b.throughput_elements_per_s))
dump('softmax_entropy_ratios.csv',serows)
print('VCK5000 vs URAM (unchanged accelerator results):')
print(pd.DataFrame(aggs).query('scalar_baseline == "sparse" and baseline == "hephaestus-u-25"').to_string(index=False))
print('New scalar vs old DAIE:')
print(pd.DataFrame(aggs).query('scalar_baseline != "old" and baseline == "scalar"').to_string(index=False))
print('CPU:'); print(pd.DataFrame(summary).to_string(index=False))
print('CPU workloads:'); print(pd.DataFrame(serows).query('library=="daie" and isa!="aie"').to_string(index=False))
print('AIE workloads:');print(pd.DataFrame(serows).query('isa=="aie"').to_string(index=False))
# Audit the printed CPU table entries against the exact source CSVs.
import re
text=(OUT/'DAIE_HPCA_9.txt').read_text()
page=text.split('===== PAGE 7 =====')[1].split('===== PAGE 8 =====')[0]
labels={
 'log2f_u35':('log2','sleef','u35'),'log2f_u10':('log2','sleef','u10'),
 'logf_u35':('log','sleef','u35'),'logf_u10':('log','sleef','u10'),'log10f_u10':('log10','sleef','u10'),
 'Log2':('log2','highway','accurate'),'FastLog2':('log2','highway','fast'),
 'Log':('log','highway','accurate'),'FastLog':('log','highway','fast'),
 'Log10':('log10','highway','accurate'),'FastLog10':('log10','highway','fast'),
 'daie_log2':('log2','daie','safe'),'daie_log':('log','daie','safe'),'daie_log10':('log10','daie','safe'),
 'exp2f_u35':('exp2','sleef','u35'),'exp2f_u10':('exp2','sleef','u10'),'expf_u10':('exp','sleef','u10'),
 'exp10f_u35':('exp10','sleef','u35'),'exp10f_u10':('exp10','sleef','u10'),
 'Exp2':('exp2','highway','accurate'),'FastExp2':('exp2','highway','fast'),'Exp':('exp','highway','accurate'),'FastExp':('exp','highway','fast'),
 'daie_exp2':('exp2','daie','safe'),'daie_exp':('exp','daie','safe'),'daie_exp10':('exp10','daie','safe'),
 'div(1,x)':('inv','native','div'),'Div(1,x)':('inv','highway','accurate'),'Approx.+NR':('inv','highway','fast'),'daie_inv':('inv','daie','safe')}
checks=[]
for line in page.splitlines():
 line=re.sub(r'^(Native ISA|Highway|DAIE) ', '',line)
 m=re.match(r'^(\S+) ([\d.]+) \((\d+)\) ([\d.]+) ([\d.]+) \((\d+)\) ([\d.]+)',line)
 if not m or m[1] not in labels:continue
 fn,lib,var=labels[m[1]]
 for platform,folder,accname,thrname,offset in [('AVX-512',ROOT/'x86-stellar-20260728-142643','accuracy.csv','throughput.csv',2),('NEON (Apple M5)',ROOT,'arm_seven_function_exhaustive_accuracy.csv','arm_seven_function_exhaustive_throughput.csv',5)]:
  a=pd.read_csv(folder/accname);t=pd.read_csv(folder/thrname)
  aq=a[(a.function==fn)&(a.library==lib)&(a.variant==var)].iloc[0]
  tq=t[(t.function==fn)&(t.library==lib)&(t.variant==var)].iloc[0]
  mean=float(m[offset]);maximum=int(m[offset+1]);latency=float(m[offset+2]);true_lat=1e9/tq.vectors_per_s
  checks.append(dict(platform=platform,implementation=m[1],printed_mean_ulp=mean,source_mean_ulp=aq.mean_ulp_finite,printed_max_ulp=maximum,source_max_ulp=aq.max_ulp,printed_ns_vec=latency,source_ns_vec=true_lat,match=abs(mean-aq.mean_ulp_finite)<=.00005001 and maximum==aq.max_ulp and abs(latency-true_lat)<=.00501))
dump('cpu_table_verification.csv',checks)
print('CPU printed entries verified:',len(checks),'mismatches:',sum(not r['match'] for r in checks))
aierows=[]
for p in sorted((ROOT/'accuracy_aie').glob('*.csv')):
 d=pd.read_csv(p)
 for impl,g in d.groupby('implementation'):
  for domain,prefix in [('all-inputs',''),('non-subnormal-inputs','non_subnormal_')]:
   if prefix+'finite_pairs' not in g:continue
   n=g[prefix+'finite_pairs'].sum()
   aierows.append(dict(source=p.name,implementation=impl,domain=domain,total_values=int(g[prefix+'total_values'].sum()),finite_pairs=int(n),mean_ulp=sum(g[prefix+'finite_pairs']*g[prefix+'mean_ulp_finite'])/n,max_ulp=int(g[prefix+'max_ulp'].max()),class_mismatches=int(g[prefix+'class_mismatches'].sum())))
dump('aie_accuracy_aggregates.csv',aierows)
