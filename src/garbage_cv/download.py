"""Fetch author-hosted archives; preserve checksums and extraction safety."""
import argparse, time, shutil
import urllib.request
import zipfile
from pathlib import Path
from garbage_cv.common import ROOT, sha256, write_json

__all__ = ["download", "extract"]
SOURCES = {
    "trashnet": "https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip",
    "realwaste": "https://www.kaggle.com/api/v1/datasets/download/joebeachcapital/realwaste",
}

def extract(archive, target):
    target = Path(target).resolve()
    with zipfile.ZipFile(archive) as zipped:
        for item in zipped.infolist():
            destination = (target / item.filename).resolve()
            if not destination.is_relative_to(target):
                raise ValueError("Unsafe archive member")
        zipped.extractall(target)

def download(name):
    archive = ROOT / "data" / "archives" / f"{name}.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        partial = archive.with_suffix(".partial")
        print(f"Downloading {name}", flush=True)
        for attempt in range(8):
            try:
                with urllib.request.urlopen(SOURCES[name], timeout=90) as response, partial.open("wb") as stream:
                    shutil.copyfileobj(response, stream, 1024*256)
                if zipfile.is_zipfile(partial):
                    break
            except OSError as exc:
                print(str(exc)[:120], flush=True)
                if attempt == 7:
                    raise
                time.sleep(2)
        if not zipfile.is_zipfile(partial):
            raise ValueError(f"Invalid ZIP: {partial}")
        partial.rename(archive)
    extract(archive, ROOT / "data" / "raw" / name)
    record = {"url": SOURCES[name], "sha256": sha256(archive), "bytes": archive.stat().st_size}
    write_json(ROOT / "data" / "archives" / f"{name}.json", record)
    print(record, flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="+", choices=list(SOURCES))
    for name in parser.parse_args().datasets:
        download(name)
