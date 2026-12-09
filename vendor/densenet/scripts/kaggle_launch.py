#!/usr/bin/env python
"""Đóng gói code hiện tại vào 1 script và đẩy lên Kaggle chạy (kernel private).

    # 1) tạo cache (CPU, cần internet để tải từ Google Drive)
    python scripts/kaggle_launch.py prepare --slug hmvud-prepare
    # 2) train: mỗi job "config:fold:seed[:key=val;key=val]"; mỗi GPU (T4 x2) chạy 1 job song song
    python scripts/kaggle_launch.py train --slug hmvud-abl1 --jobs configs/a0_baseline.yaml:0:42 configs/a1_aug.yaml:0:42
    # 3) đánh giá checkpoint từ các kernel train
    python scripts/kaggle_launch.py eval --slug hmvud-eval --sources hmvud-final-a hmvud-final-b --name final_r34 --splits val

Theo dõi:  kaggle kernels status <user>/<slug>   |   kaggle kernels output <user>/<slug> -p runs_kaggle/<slug>
"""
import argparse
import base64
import io
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE_ITEMS = ["hmvud", "configs", "train.py", "evaluate.py", "prepare_cache.py"]
KAGGLE = str(Path(sys.executable).parent / "kaggle")


def kaggle_user() -> str:
    out = subprocess.run([KAGGLE, "config", "view"], capture_output=True, text=True).stdout
    m = re.search(r"username:\s*(\S+)", out)
    if not m:
        raise SystemExit("Không đọc được username Kaggle (kaggle config view).")
    return m.group(1)


def code_b64() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for item in CODE_ITEMS:
            t.add(ROOT / item, arcname=item, filter=lambda ti: None if "__pycache__" in ti.name else ti)
    return base64.b64encode(buf.getvalue()).decode()


def parse_job(s: str) -> dict:
    parts = s.split(":", 3)
    job = {"config": parts[0], "fold": int(parts[1]) if len(parts) > 1 else 0,
           "seed": int(parts[2]) if len(parts) > 2 else 42, "set": parts[3].split(";") if len(parts) > 3 else []}
    if not (ROOT / job["config"]).exists():
        raise SystemExit(f"không có config {job['config']}")
    return job


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "train", "eval"])
    ap.add_argument("--slug", required=True)
    ap.add_argument("--jobs", nargs="*", default=[], help="train: config:fold:seed[:k=v;k=v]")
    ap.add_argument("--prepare-slug", default="hmvud-prepare", help="kernel chứa cache (train/eval)")
    ap.add_argument("--sources", nargs="*", default=[], help="eval: các kernel train chứa checkpoint")
    ap.add_argument("--name", nargs="*", help="eval: tên config (thư mục runs/<name> hoặc file <name>__*.pt)")
    ap.add_argument("--datasets", nargs="*", default=[], help="eval: dataset chứa checkpoint dạng <name>__*.pt")
    ap.add_argument("--splits", nargs="*", default=["val"], help="eval: val và/hoặc test")
    ap.add_argument("--tta", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    user = kaggle_user()
    if args.mode == "train":
        jobs = [parse_job(j) for j in args.jobs]
        if not jobs:
            raise SystemExit("cần --jobs")
    elif args.mode == "eval":
        jobs = [{"name": n, "splits": args.splits, "tta": args.tta} for n in args.name]
    else:
        jobs = []
    gpu = args.mode in ("train", "eval")
    kernel_sources = [] if args.mode == "prepare" else [f"{user}/{args.prepare_slug}"] + [
        s if "/" in s else f"{user}/{s}" for s in args.sources]

    out = ROOT / "build" / "kaggle" / args.slug
    out.mkdir(parents=True, exist_ok=True)
    tpl = (ROOT / "kaggle" / "runner_template.py").read_text()
    script = (tpl.replace("__MODE__", args.mode).replace("__JOBS__", json.dumps(jobs))
              .replace("__CODE__", code_b64()))
    (out / "run.py").write_text(script)
    meta = {"id": f"{user}/{args.slug}", "title": args.slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
            "enable_internet": args.mode == "prepare", "machine_shape": "NvidiaTeslaT4" if gpu else "",
            "dataset_sources": [d if "/" in d else f"{user}/{d}" for d in args.datasets], "competition_sources": [], "kernel_sources": kernel_sources, "model_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"{out}: {len(script) / 1024:.0f} KB, {len(jobs)} job, sources={kernel_sources}")
    for j in jobs:
        print("  ", j)
    if args.dry_run:
        return
    cmd = [KAGGLE, "kernels", "push", "-p", str(out)] + (["--accelerator", "NvidiaTeslaT4"] if gpu else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout + r.stderr)
    if r.returncode or "error" in (r.stdout + r.stderr).lower():
        raise SystemExit("ĐẨY KERNEL THẤT BẠI (xem thông báo ở trên)")
    print(f"Theo dõi: kaggle kernels status {user}/{args.slug}")


if __name__ == "__main__":
    main()
