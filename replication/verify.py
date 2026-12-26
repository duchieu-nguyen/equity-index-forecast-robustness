"""Offline integrity and result checks. Requires Python 3.11+ only."""
from pathlib import Path
import csv, json, hashlib, math, sys
ROOT=Path(__file__).resolve().parent
E=ROOT.parent/'evidence'
def check(condition,what):
    if not condition:
        raise ValueError(what)
def rows(name):
    with (E/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def score(path,model,h,metric='oos_r2',**kw):
    matches=[r for r in rows(path) if r['model']==model and r['horizon']==h and all(r[k]==v for k,v in kw.items())]
    check(len(matches)==1,(path,model,h))
    return 100*float(matches[0][metric])
def same(a,b):
    check(math.isclose(a,b,abs_tol=0.0051),(a,b))
def verify():
    budget=rows('training/neural_budget.csv')
    for r in budget:
        check(sum(int(r[c]) for c in ['candidates','outer_validation','holdout','other_refits'])==int(r['total']),r)
    check(sum(int(r['total']) for r in budget)==8914,'Neural fits')
    for name,digest in read(ROOT/'checksums.json').items():
        check(hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()==digest,'Changed file: '+name)
    print('PASS  Archive checksums')
    base='baseline/reference/reference_accuracy.csv'
    check(len(rows(base))==40 and all(int(r['n'])==1362 for r in rows(base)),'Reference coverage')
    a=score(base,'TSMixer','60D')
    b=score('baseline/multiseed/seed_summary.csv','TSMixer','60D','mean_oos_r2')
    c=score('extensions/sp500_reselection/multi_seed_aggregate_metrics.csv','TSMixer','60',estimand='mean')
    for got,want in zip([a,b,c],[7.59,-36.77,-12.49]):
        same(got,want)
    print(f'PASS  TSMixer 60D (%): reference {a:.2f}, mean {b:.2f}, reselected mean {c:.2f}')
    orig=score(base,'SVR','5D')
    new=score('sensitivity/svr_tolerance/retuned/evaluation/reference/reference_accuracy.csv','SVR','5D')
    rut=score('extensions/russell2000/multi_seed_aggregate_metrics.csv','SVR','5',estimand='reference')
    same(orig,-38.96);same(new,1.445);same(rut-orig,39.13)
    print(f'PASS  SVR 5D (%): original {orig:.3f}, retuned {new:.3f}, Russell {rut:.3f}')
    pools=read(E/'extensions/sp500_reselection/candidates.json')
    check(len(pools)==20,'Candidate pools')
    switches=0
    for key,pool in pools.items():
        check(sorted(r['trial'] for r in pool)==list(range(30)),key)
        for row in pool:
            check(len(row['seed_scores'])==3 and abs(sum(row['seed_scores'])/3-row['mean_rmse'])<1e-12,key)
        switches+=min(pool,key=lambda r:(r['rmse'],r['trial']))['trial']!=min(pool,key=lambda r:(r['mean_rmse'],r['trial']))['trial']
    check(switches==17,'Selection switches')
    print('PASS  Recomputed 600 candidate means and 17/20 selection switches')
    d=rows('extensions/russell2000/h2_h3.csv')
    for r in rows('extensions/russell2000/russell_regimes.csv'):
        check(sum(int(r[c]) for c in ['low','normal','high'])==1362,r)
        tests=[t for t in d if t['regime']==r['regime'] and t['test']=='interaction' and t['estimand']=='mean' and t['method']=='stationary' and int(t['width'])==60]
        check(len(tests)==8,r)
        p=[float(t['holm_p']) for t in tests if t['holm_p']]
        check(len(p)==(8 if int(r['low']) else 0),r)
        if r['regime']=='regime_20_33_67':
            check((r['low'],r['runs'],sum(v<.05 for v in p))==('26','5',5),r)
    print('PASS  Russell primary state counts and test coverage')
    n=0
    for name in ['inference/delta_cer_holm.csv','extensions/sp500_reselection/cer_price_and_cash.csv','extensions/russell2000/cer_price_and_cash.csv']:
        for row in rows(name):
            n+=1
            check(not(float(row['delta_pp'])>0 and float(row['holm_p'])<.05),name)
    check(n==12000,n)
    print('PASS  No positive adjusted CER rejection in 12,000 rows across overlapping families')
    if '--inputs' in sys.argv:
        for name,h in read(ROOT/'environments/input_hashes.json').items():
            check(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,'Input mismatch: '+name)
        print('PASS  Local inputs')
if __name__=='__main__':
    verify()
