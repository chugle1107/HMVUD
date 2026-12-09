"""Đóng gói code + đẩy lên Kaggle để train bằng GPU (T4 ×2).

Code (src/, scripts/train.py, configs/) được nén và nhúng thẳng vào run.py → không cần
version một dataset code riêng. Mỗi GPU chạy một thí nghiệm song song.

Ví dụ:
  python scripts/kaggle_push.py --exp baseline_simplecnn baseline_resnet18
  python scripts/kaggle_push.py --exp baseline_resnet18 --set train.epochs=50 --slug dermnet-r18
Theo dõi:  python -m kaggle kernels status tnthongvn95/<slug>
Lấy kết quả: python scripts/kaggle_pull.py --slug <slug>
"""
import argparse
import base64
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = "tnthongvn95"
DATASETS = {"384": f"{USER}/skin-lesion-isic2019-padufes20-384",
            "288": f"{USER}/skin-lesion-isic2019-padufes20-288"}

RUNNER = r'''
import base64, io, os, subprocess, sys, time, zipfile, json, glob
sys.stdout.reconfigure(encoding="utf-8")
CODE = "{code}"
EXPERIMENTS = {experiments}
WORK = "/kaggle/working"
CODE_DIR = "/tmp/dermnet_code"
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall(CODE_DIR)
os.makedirs(f"{{WORK}}/logs", exist_ok=True)

import torch
n_gpu = max(1, torch.cuda.device_count())
n_par = min(n_gpu, len(EXPERIMENTS))
workers = max(1, min(6, (os.cpu_count() or 2) // n_par))
print(f"GPU: {{torch.cuda.device_count()}} x {{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}} | CPU {{os.cpu_count()}} | workers/exp {{workers}}", flush=True)

queue, running, results = list(EXPERIMENTS), {{}}, {{}}
while queue or running:
    for g in range(n_gpu):
        if g not in running and queue:
            exp = queue.pop(0)
            name = exp["config"].replace(".yaml", "")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONIOENCODING="utf-8")
            cmd = [sys.executable, f"{{CODE_DIR}}/scripts/train.py", "--config", f"{{CODE_DIR}}/configs/{{exp['config']}}",
                   f"out_root={{WORK}}/experiments", f"data.num_workers={{workers}}", *exp.get("overrides", [])]
            log = open(f"{{WORK}}/logs/{{name}}.log", "w")
            running[g] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), name, log, time.time())
            print(f"[start] GPU{{g}}: {{name}}", flush=True)
    time.sleep(60)
    for g, (p, name, log, t0) in list(running.items()):
        last = open(f"{{WORK}}/logs/{{name}}.log", encoding="utf-8", errors="ignore").read().strip().splitlines()[-1:]
        if p.poll() is None:
            if int(time.time() - t0) % 900 < 60:
                print(f"[{{name}}] {{last[0] if last else ''}}", flush=True)
            continue
        log.close()
        tail = open(f"{{WORK}}/logs/{{name}}.log", encoding="utf-8", errors="ignore").read().strip().splitlines()[-6:]
        print(f"[end] {{name}} exit={{p.returncode}} ({{(time.time()-t0)/3600:.2f}}h)\n  " + "\n  ".join(tail), flush=True)
        for s in glob.glob(f"{{WORK}}/experiments/{{name}}_fold*/summary.json"):
            for ck in glob.glob(os.path.join(os.path.dirname(s), "last.pt")):
                os.remove(ck)  # train xong -> bỏ checkpoint resume cho nhẹ output
        results[name] = p.returncode
        del running[g]
print("ALL DONE", json.dumps(results), flush=True)
'''


def bundle_code() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in list((ROOT / "src").rglob("*.py")) + list((ROOT / "configs").glob("*.yaml")):
            z.write(p, p.relative_to(ROOT))
        z.write(ROOT / "scripts" / "train.py", "scripts/train.py")
    return base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", required=True, help="tên config trong configs/ (không cần .yaml)")
    ap.add_argument("--set", nargs="*", default=[], help="ghi đè cấu hình cho mọi thí nghiệm, vd train.epochs=50")
    ap.add_argument("--slug", default="dermnet-train")
    ap.add_argument("--data", default="288", choices=list(DATASETS),
                    help="bản dữ liệu gắn vào kernel; phải khớp data.variant trong config")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for e in args.exp:
        if not (ROOT / "configs" / f"{e}.yaml").exists():
            sys.exit(f"Không có configs/{e}.yaml")
    overrides = [f"data.variant='{args.data}'", *args.set]  # luôn khớp với dataset được gắn vào kernel
    experiments = [{"config": f"{e}.yaml", "overrides": overrides} for e in args.exp]

    kdir = ROOT / "kaggle" / "kernels" / args.slug
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "run.py").write_text(RUNNER.format(code=bundle_code(), experiments=json.dumps(experiments)),
                                 encoding="utf-8")
    meta = {
        "id": f"{USER}/{args.slug}", "title": args.slug, "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [DATASETS[args.data]], "competition_sources": [], "kernel_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Đã tạo {kdir} | thí nghiệm: {args.exp} | ghi đè: {args.set}")
    if args.dry_run:
        return
    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(kdir),
                    "--accelerator", "NvidiaTeslaT4"], check=True)


if __name__ == "__main__":
    main()
