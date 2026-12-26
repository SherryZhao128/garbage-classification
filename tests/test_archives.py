"""Independent checks on archived predictions with no image downloads needed."""
from collections import Counter
import json
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
def read(rel):
    return json.loads((ROOT/rel).read_text(encoding='utf8'))

@pytest.mark.parametrize('name,total,classes',[('trashnet',2527,6),('realwaste',4752,9)])
def test_saved_experiments(name,total,classes):
    splits=read(f'records/{name}.json')['splits']
    audit=read(f'records/{name}_audit.json')
    assert audit['raw_decoded']==total
    allrows=sum(splits.values(),[])
    assert len(allrows)==len(set(r['pixel_sha256'] for r in allrows))==audit['unique_images']
    assert not set(r['pixel_sha256'] for r in allrows).intersection(
        a['pixel_sha256'] for a,b in audit['label_conflicts'])
    result=read(f'results/{name}.json')
    validation=read(f'results/{name}_selection.json')
    assert len(result['classes'])==classes
    assert result['test_paths']==[row['path'] for row in splits['test']]
    assert result['test_truth']==[row['label'] for row in splits['test']]
    assert result['validation_truth']==[row['label'] for row in splits['val']]
    assert len(result['variants'])==8
    assert result['winner']==validation['winner']
    assert len({r['model'] for r in result['variants'].values()})==5
    for tag,r in result['variants'].items():
        assert 'test' not in validation['variants'][tag]
        assert r['val_pred']==validation['variants'][tag]['val_pred']
        for field,y,p in [('validation',result['validation_truth'],r['val_pred']),
                          ('test',result['test_truth'],r['pred'])]:
            assert len(y)==len(p) and set(p)<=set(range(classes))
            correct=Counter(a for a,b in zip(y,p) if a==b)
            assert sum(correct.values())/len(y)==pytest.approx(r[field]['accuracy'])
            value=sum(2*correct[k]/(y.count(k)+p.count(k)) for k in range(classes))/classes
            assert value==pytest.approx(r[field]['macro_f1'])
    baselines=[k for k,v in result['variants'].items() if v['model']==k]
    assert max(baselines,key=lambda k:result['variants'][k]['validation']['macro_f1'])==result['winner']
