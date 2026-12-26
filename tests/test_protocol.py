import json
import numpy as np
import pytest
from PIL import Image
from garbage_cv import data
from garbage_cv.metrics import summarize, confusion_weights

def test_stratification_and_disjointness():
    records = [dict(label=i%3, path=str(i)) for i in range(300)]
    parts = data.split_records(records)
    assert parts == data.split_records(records)
    assert [len(p) for p in parts.values()] == [210,45,45]
    assert sorted(int(r['path']) for p in parts.values() for r in p)==list(range(300))
    for part in parts.values():
        assert [sum(r['label']==c for r in part) for c in range(3)] == [len(part)//3]*3

def test_cross_label_exclusion_and_single_label_dedup(tmp_path,monkeypatch):
    monkeypatch.setattr(data,'ROOT',tmp_path)
    monkeypatch.setitem(data.CLASSES,'sample',['A','B'])
    base=tmp_path/'data/raw/sample'
    for c,label in enumerate(['A','B']):
        (base/label).mkdir(parents=True)
        for i in range(20):
            Image.new('RGB',(5,5),(i,c,1)).save(base/label/f'{i}.png')
        Image.new('RGB',(5,5),(255,1,1)).save(base/label/'ambiguous.png')
    Image.new('RGB',(5,5),(0,0,1)).save(base/'A/repeat.png')
    data.prepare('sample')
    d=json.loads((tmp_path/'data/manifests/sample.json').read_text())
    rows=sum(d['splits'].values(),[])
    assert len(rows)==len({r['pixel_sha256'] for r in rows})==40
    assert not any('ambiguous' in r['path'] for r in rows)

def test_macro_f1_and_orientation():
    metrics=summarize([0,0,0,1],[0,0,1,1],['paper','metal'])
    assert metrics['confusion_matrix']==[[2,1],[0,1]]
    assert metrics['accuracy']==0.75
    assert metrics['macro_f1']==pytest.approx((4/5+2/3)/2)

def test_pair_selection_accounts_for_class_size():
    w,p=confusion_weights([[90,10,0],[0,10,0],[0,2,2]],top_k=1)
    assert p[0]['classes']==[1,2]
    assert w==[1,1.5,1.5]
    assert confusion_weights(np.eye(3))==([1,1,1],[])
