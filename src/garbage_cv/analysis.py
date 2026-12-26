"""Independent checks and paired uncertainty estimates for the final experiments."""
import csv
import numpy as np
from garbage_cv.common import ROOT,read_json,write_json,sha256

__all__=['analyse','score','interval']
def score(y,p,n):
    cm=np.bincount(y*n+p,minlength=n*n).reshape(n,n)
    denom=cm.sum(0)+cm.sum(1)
    f=np.divide(2*cm.diagonal(),denom,out=np.zeros(n),where=denom>0)
    return cm,float(f.mean())

def interval(y,p,q,n,draws=2000):
    rng=np.random.default_rng(42)
    groups=[np.where(y==k)[0] for k in range(n)]
    delta=[]
    for _ in range(draws):
        idx=np.concatenate([rng.choice(g,len(g)) for g in groups])
        delta.append(score(y[idx],q[idx],n)[1]-score(y[idx],p[idx],n)[1])
    return np.quantile(delta,[0.025,0.975]).tolist()

def analyse(name):
    out=ROOT/'results'
    d=read_json(out/f'{name}.json')
    path=ROOT/'data/manifests'/f'{name}.json'
    assert sha256(path)==d['manifest_sha256']
    parts=read_json(path)['splits']
    assert [r['path'] for r in parts['test']]==d['test_paths']
    assert [r['label'] for r in parts['test']]==d['test_truth']
    y=np.array(d['test_truth'])
    n=len(d['classes'])
    models=d['variants']
    winner=d['winner']
    baseline=np.array(models[winner]['pred'])
    stats={}
    with (out/f'{name}_scores.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['variant','val_f1','accuracy','macro_f1','parameters','corrected','regressed','delta_lo','delta_hi'])
        for tag,r in models.items():
            p=np.array(r['pred'])
            cm,f1=score(y,p,n)
            assert cm.tolist()==r['test']['confusion_matrix']
            assert np.isclose(f1,r['test']['macro_f1'])
            assert np.isclose(np.mean(y==p),r['test']['accuracy'])
            corrected=int(np.sum((baseline!=y)&(p==y)))
            regressed=int(np.sum((baseline==y)&(p!=y)))
            ci=interval(y,baseline,p,n) if tag in ['both','flip','weight'] else [None,None]
            pairs=[]
            for pair in d['pairs']:
                a,b=pair['classes']
                pairs.append([int(cm[a,b]),int(cm[b,a])])
            stats[tag]=dict(corrected=corrected,regressed=regressed,ci=ci,pairs=pairs)
            writer.writerow([tag,r['validation']['macro_f1'],np.mean(y==p),f1,r['parameters'],corrected,regressed,*ci])
    write_json(out/f'{name}_paired.json',stats)
    print(name,winner,stats[winner],stats['both'])
if __name__=='__main__':
    import sys
    for dataset in sys.argv[1:]:
        analyse(dataset)
