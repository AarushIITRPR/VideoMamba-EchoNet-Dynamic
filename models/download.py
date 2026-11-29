"""Download v1.0.0 artifacts, verify hashes, and atomically install them."""
import argparse
import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE="https://github.com/AarushIITRPR/VideoMamba-EchoNet-Dynamic/releases/download/v1.0.0/"
def download(name,expected):
    dest=ROOT/"artifacts"/name
    dest.parent.mkdir(exist_ok=True)
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==expected:
        print("Verified", name)
        return
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as f:
        tmp=Path(f.name)
    try:
        urllib.request.urlretrieve(BASE+name,tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest()!=expected:
            raise ValueError("Checksum mismatch: "+name)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    print("Installed",name)

if __name__=="__main__":
    manifest=json.loads((ROOT/"models/manifest.json").read_text())
    parser=argparse.ArgumentParser()
    parser.add_argument("--all",action="store_true",help="Also fetch the LoRA resume state and pretrained backbone")
    args=parser.parse_args()
    for n in (manifest if args.all else ["full-best.pt"]):
        download(n,manifest[n]["sha256"])
