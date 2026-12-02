#!/usr/bin/env python3
"""Create a reproducible WSL venv and download AudioTrust data; no paid API calls."""
from pathlib import Path
import os, subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
venv=ROOT/".venv"
subprocess.check_call([sys.executable,"-m","venv",str(venv)])
py=venv/"bin"/"python"
subprocess.check_call([str(py),"-m","pip","install","--upgrade","pip"])
subprocess.check_call([str(py),"-m","pip","install","-r",str(ROOT/"requirements.txt")])
if not (ROOT/".env").exists():
    (ROOT/".env").write_text((ROOT/".env.example").read_text(),encoding="utf-8")
print("Downloading AudioTrust from Hugging Face (approximately 10+ GB)...")
code = """
from datasets import load_dataset
from pathlib import Path
root=Path('data/hf')
root.mkdir(parents=True,exist_ok=True)
for split in ('safety','privacy','authentication'):
    print('Downloading split:', split, flush=True)
    ds=load_dataset('JusperLee/AudioTrust', split=split, cache_dir=str(root/'cache'))
    ds.save_to_disk(str(root/split))
    print(split, len(ds), ds.column_names, flush=True)
"""
subprocess.check_call([str(py),"-c",code],cwd=ROOT)
print("Bootstrap complete. Edit .env and config/models.yaml, then run: make verify")
