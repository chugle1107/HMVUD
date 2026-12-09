"""Đẩy lượt E18 lên Kaggle (2× T4): mỗi GPU chạy MỘT config theo đúng quy trình AWS (run_e18.sh):
train 3 giai đoạn (dữ liệu bản 384) → prep_stage3.py → giai đoạn 4 ở 448px (dữ liệu bản 512).

Cần 2 dataset dữ liệu ĐẦY ĐỦ (có ảnh bổ sung extra + extra_e13), tải lên từ máy AWS:
  tnthongvn95/skin-lesion-full-384  (= data/processed)   ·   tnthongvn95/skin-lesion-full-512  (= data/processed512)
find_data_root ưu tiên thư mục có tên chứa đúng variant → bản 384 cho giai đoạn 1–3, bản 512 cho giai đoạn 4.

  python scripts/kaggle_e18.py --exp e18_b e18_d --slug e18-bd-s42
Theo dõi: python -m kaggle kernels status tnthongvn95/e18-bd-s42 · Lấy kết quả: python scripts/kaggle_pull.py --slug e18-bd-s42
"""
import argparse
import base64
import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = "tnthongvn95"
DATASETS = [f"{USER}/skin-lesion-full-384", f"{USER}/skin-lesion-full-512"]

RUNNER = r'''
import base64, io, os, subprocess, sys, time, zipfile, json, glob, yaml
sys.stdout.reconfigure(encoding="utf-8")
CODE = "{code}"
PAIRS = {pairs}
WORK, CODE_DIR = "/kaggle/working", "/tmp/dermnet_code"
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall(CODE_DIR)
os.makedirs(f"{{WORK}}/logs", exist_ok=True)
import torch
n_gpu = max(1, torch.cuda.device_count())
workers = max(1, (os.cpu_count() or 2) // min(n_gpu, len(PAIRS)))
print(f"GPU {{n_gpu}} x {{torch.cuda.get_device_name(0)}} | CPU {{os.cpu_count()}} | workers {{workers}}", flush=True)
T0 = time.time()

def name_of(cfg):
    d = yaml.safe_load(open(f"{{CODE_DIR}}/configs/{{cfg}}.yaml", encoding="utf-8"))
    return f"{{d['name']}}_fold{{d['data']['fold']}}"

def chain(gpu, lo, hi):
    """Chạy trong tiến trình con: lo (3 giai đoạn) → prep_stage3 → hi (448px). Ngân sách giờ chung cả phiên."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONIOENCODING="utf-8")
    left = lambda: max(0.3, 11.3 - (time.time() - T0) / 3600)   # phiên Kaggle tối đa 12h
    log = open(f"{{WORK}}/logs/{{lo}}.log", "a")
    tr = lambda c: subprocess.call([sys.executable, f"{{CODE_DIR}}/scripts/train.py", "--config",
                                    f"{{CODE_DIR}}/configs/{{c}}.yaml", f"out_root={{WORK}}/experiments",
                                    f"data.num_workers={{workers}}", f"train.time_budget_h={{left():.2f}}"],
                                   stdout=log, stderr=subprocess.STDOUT, env=env)
    rc = tr(lo)
    src, dst = f"{{WORK}}/experiments/{{name_of(lo)}}", f"{{WORK}}/experiments/{{name_of(hi)}}"
    if rc == 0 and os.path.exists(f"{{src}}/summary.json"):
        subprocess.call([sys.executable, f"{{CODE_DIR}}/scripts/prep_stage3.py", src, dst], stdout=log,
                        stderr=subprocess.STDOUT, env=env)
        rc = tr(hi)
    for ck in glob.glob(f"{{WORK}}/experiments/*/last.pt"):
        if os.path.exists(os.path.join(os.path.dirname(ck), "summary.json")):
            os.remove(ck)
    return rc

import multiprocessing as mp
procs = [mp.Process(target=lambda g=g, p=p: sys.exit(chain(g, *p))) for g, p in enumerate(PAIRS[:n_gpu])]
for p in procs: p.start()
while any(p.is_alive() for p in procs):
    time.sleep(900)
    for lo, _ in PAIRS[:n_gpu]:
        L = open(f"{{WORK}}/logs/{{lo}}.log", encoding="utf-8", errors="ignore").read().strip().splitlines()[-1:]
        print(f"[{{(time.time()-T0)/3600:.1f}}h {{lo}}] {{L[0] if L else ''}}", flush=True)
print("ALL DONE", [p.exitcode for p in procs], flush=True)
'''


def bundle_code() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in list((ROOT / "src").rglob("*.py")) + list((ROOT / "configs").glob("*.yaml")):
            z.write(p, p.relative_to(ROOT))
        for s in ("train.py", "prep_stage3.py"):
            z.write(ROOT / "scripts" / s, f"scripts/{s}")
    return base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", required=True, help="config 3 giai đoạn, vd e18_b e18_d (tối đa 2 = số GPU)")
    ap.add_argument("--slug", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    pairs = []
    for e in a.exp:
        hi = re.sub(r"^(e18_[a-e])(_s\d+)?$", r"\1_448\2", e)
        for c in (e, hi):
            if not (ROOT / "configs" / f"{c}.yaml").exists():
                sys.exit(f"Không có configs/{c}.yaml")
        pairs.append((e, hi))
    kdir = ROOT / "kaggle" / "kernels" / a.slug
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "run.py").write_text(RUNNER.format(code=bundle_code(), pairs=json.dumps(pairs)), encoding="utf-8")
    meta = {"id": f"{USER}/{a.slug}", "title": a.slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": DATASETS, "competition_sources": [], "kernel_sources": []}
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Đã tạo {kdir} | {pairs}")
    if not a.dry_run:
        subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(kdir),
                        "--accelerator", "NvidiaTeslaT4"], check=True)


if __name__ == "__main__":
    main()
