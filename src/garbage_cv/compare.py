"""Frozen feature comparison and validation-guided ablation study."""
import argparse
import platform
import time
import importlib.metadata as md
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from garbage_cv.common import ROOT, sha256, write_json, read_json
from garbage_cv.data import ImageRecords, CLASSES
from garbage_cv.metrics import summarize, confusion_weights
from garbage_cv.models import MODEL_NAMES, make_model, make_transform
import torch
from torch import nn
from torch.utils.data import DataLoader

__all__ = ['run', 'fit_head']
OUT = ROOT / 'results'
CACHE = ROOT / 'cache' / 'features'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def encoder(name):
    m = make_model(name, 2)
    if name.startswith('resnet'):
        m.fc = nn.Identity()
    elif name=='densenet121':
        m.classifier = nn.Identity()
    else:
        m.classifier[-1] = nn.Identity()
    return m.to(DEVICE).eval().requires_grad_(False)

@torch.inference_mode()
def extract(m, rows, key, flip=False):
    path = CACHE / (key+'.npy')
    if path.exists():
        features = np.load(path,allow_pickle=False)
        assert len(features)==len(rows)
        return features
    loader=DataLoader(ImageRecords(rows,make_transform()),batch_size=48,shuffle=False,
                      num_workers=0,pin_memory=DEVICE=='cuda')
    batches=[]
    for x,_,_ in loader:
        x=x.to(DEVICE)
        batches.append(m(x.flip(-1) if flip else x).cpu().numpy())
    features=np.concatenate(batches)
    assert len(features)==len(rows) and np.isfinite(features).all()
    temp=path.with_suffix('.tmp.npy')
    np.save(temp,features)
    temp.replace(path)
    return features

def fit_head(x,y,w,aug=None):
    per_row=np.asarray(w)[y]
    if aug is not None:
        x=np.concatenate([x,aug])
        y=np.tile(y,2)
        per_row=np.tile(per_row,2)
    # Preserve total training weight across variants to hold regularization constant.
    per_row=per_row*(len(y) if aug is None else len(y)/2)/per_row.sum()
    clf=make_pipeline(Normalizer(),LogisticRegression(C=20.0,max_iter=800,tol=1e-6))
    clf.fit(x,y,logisticregression__sample_weight=per_row)
    assert max(clf[-1].n_iter_) < 800
    return clf

def run(name):
    CACHE.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=ROOT/'data/manifests'/f'{name}.json'
    fingerprint=sha256(manifest)
    d=read_json(manifest)
    labels=d['classes']
    a,b,c=[d['splits'][key] for key in ['train','val','test']]
    y,v,t=[np.array([r['label'] for r in rows]) for rows in (a,b,c)]
    assert len({r['pixel_sha256'] for r in a+b+c})==len(a+b+c)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    results={}
    heads={}
    def train(tag,model,x,w,extra=None):
        head=fit_head(x[:len(a)],y,w,extra)
        val=head.predict(x[len(a):])
        heads[tag]=head
        results[tag]=dict(model=model,validation=summarize(v,val,labels),val_pred=val.tolist(),
                          weights=list(w),iterations=int(head[-1].n_iter_[0]),
                          dimension=x.shape[1],flip=extra is not None)
        print(name,tag,'val F1',round(results[tag]['validation']['macro_f1'],4),flush=True)
    def key(model,part):
        return f'v1_{fingerprint}_{model}_{part}'
    ones=[1.]*len(labels)
    for model in MODEL_NAMES:
        net=encoder(model)
        x=extract(net,a+b,key(model,'dev'))
        train(model,model,x,ones)
        del net
    winner=max(MODEL_NAMES,key=lambda k:results[k]['validation']['macro_f1'])
    weights,pairs=confusion_weights(results[winner]['validation']['confusion_matrix'])
    net=encoder(winner)
    x=extract(net,a+b,key(winner,'dev'))
    extra=extract(net,a,key(winner,'flip'),True)
    train('flip',winner,x,ones,extra)
    train('weight',winner,x,weights)
    train('both',winner,x,weights,extra)
    del net
    protocol=dict(dataset=name,classes=labels,manifest_sha256=fingerprint,winner=winner,
                  pairs=pairs,validation_truth=v.tolist(),device=DEVICE,
                  gpu=torch.cuda.get_device_name() if DEVICE=='cuda' else platform.processor(),
                  versions={k:md.version(k) for k in ['torch','torchvision','numpy','scikit-learn','Pillow','scipy']},
                  variants=results)
    write_json(OUT/f'{name}_selection.json',protocol)
    for model in MODEL_NAMES:
        net=encoder(model)
        z=extract(net,c,key(model,'test'))
        for tag,r in results.items():
            if r['model']!=model:
                continue
            head=heads[tag]
            pred=head.predict(z)
            r['test']=summarize(t,pred,labels)
            r['pred']=pred.tolist()
            r['parameters']=sum(p.numel() for p in net.parameters())+head[-1].coef_.size+len(labels)
            joblib.dump(head, CACHE/f'{name}_{tag}.joblib')
            print(name,tag,'test F1',round(r['test']['macro_f1'],4),flush=True)
        del net
    protocol.update(test_truth=t.tolist(),test_paths=[r['path'] for r in c])
    write_json(OUT/f'{name}.json',protocol)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('datasets',nargs='+',choices=list(CLASSES))
    with threadpool_limits(limits=3,user_api='blas'):
        for name in parser.parse_args().datasets:
            run(name)
