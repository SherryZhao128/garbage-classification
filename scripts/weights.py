"""Download the exact ImageNet weights used by the comparison."""
import concurrent.futures, time, urllib.request, hashlib
from pathlib import Path
WEIGHTS = ['resnet18-f37072fd.pth','resnet50-11ad3fa6.pth','densenet121-a639ec97.pth','mobilenet_v3_large-5c1a4163.pth','efficientnet_b0_rwightman-7f5810bc.pth']
def fetch(name):
    path = Path('cache/torch/hub/checkpoints') / name
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_suffix('.part')
    prefix = path.stem.split('-')[-1]
    for i in range(5):
        try:
            if not path.exists():
                with urllib.request.urlopen('https://download.pytorch.org/models/'+name,timeout=40) as resp, part.open('wb') as f:
                    while data:=resp.read(512*1024):
                        f.write(data)
                assert hashlib.sha256(part.read_bytes()).hexdigest().startswith(prefix)
                part.replace(path)
            if not hashlib.sha256(path.read_bytes()).hexdigest().startswith(prefix):
                raise ValueError('Incorrect checksum')
            print(name,path.stat().st_size,flush=True)
            return
        except Exception as exc:
            print(name,repr(exc),flush=True)
            time.sleep(2)
    raise RuntimeError(name)
if __name__ == '__main__':
    list(concurrent.futures.ThreadPoolExecutor(4).map(fetch,WEIGHTS))
