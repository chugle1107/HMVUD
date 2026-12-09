# Script chạy trên Kaggle, tự sinh bởi scripts/kaggle_launch.py (không sửa tay bản trong build/).
# MODE = prepare: tải dataset từ Google Drive, tạo cache 256px -> /kaggle/working/cache_256
# MODE = train:   chạy danh sách JOBS, mỗi GPU một job song song -> /kaggle/working/runs
# MODE = eval:    chạy evaluate.py trên checkpoint của các kernel train (gắn qua kernel_sources)
import base64
import glob
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

MODE = "__MODE__"
JOBS = json.loads(r'''__JOBS__''')
CODE_B64 = "__CODE__"
DRIVE_ID = "1mTniXIKzAO-pBgsFwTT0maRQm77DGVIo"  # dermnet_dataset_384_v1.zip
WORK = Path("/kaggle/working")
CODE = Path("/tmp/hmvud_code")


def sh(cmd, **kw):
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def unpack_code():
    CODE.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE_B64)), mode="r:gz") as t:
        t.extractall(CODE)
    print("code ->", CODE, sorted(os.listdir(CODE)), flush=True)


def find_cache() -> Path:
    hits = sorted(glob.glob("/kaggle/input/**/cache_info.json", recursive=True))
    if not hits:
        raise SystemExit("Không thấy cache_info.json trong /kaggle/input — gắn output của kernel hmvud-prepare.")
    return Path(hits[0]).parent


def prepare():
    tmp = Path("/tmp/ds")
    tmp.mkdir(exist_ok=True)
    print("disk /tmp:", shutil.disk_usage("/tmp"), flush=True)
    z = tmp / "ds.zip"
    url = f"https://drive.usercontent.google.com/download?id={DRIVE_ID}&export=download&confirm=t"
    sh(["curl", "-sS", "-L", "--retry", "5", "-o", z, url])
    print("zip size", z.stat().st_size, flush=True)
    zipfile.ZipFile(z).extractall(tmp)
    z.unlink()
    src = next(tmp.rglob("metadata.csv")).parent
    sh([sys.executable, CODE / "prepare_cache.py", "--src", src, "--out", WORK / "cache_256", "--size", "256",
        "--workers", str(os.cpu_count())], cwd=CODE)
    shutil.rmtree(tmp)


def tail(path, n=2):
    try:
        return "".join(Path(path).read_text(errors="ignore").splitlines(True)[-n:]).rstrip()
    except FileNotFoundError:
        return ""


def train():
    import torch
    cache = find_cache()
    n_gpu = max(torch.cuda.device_count(), 1)
    workers = min(4, max(1, (os.cpu_count() or 4) // n_gpu))
    print(f"cache {cache}, {n_gpu} GPU, {os.cpu_count()} CPU, {workers} loader worker/job", flush=True)
    t0 = time.time()
    sh(["cat", cache / "images.u8"], stdout=subprocess.DEVNULL)  # nạp sẵn vào page cache
    print(f"warm cache {time.time() - t0:.0f}s", flush=True)
    (WORK / "logs").mkdir(parents=True, exist_ok=True)
    queue, running, last_report = list(JOBS), {}, 0.0
    while queue or running:
        for g in range(n_gpu):
            if g not in running and queue:
                job = queue.pop(0)
                name = f"{Path(job['config']).stem}_f{job['fold']}_s{job['seed']}"
                log = WORK / "logs" / f"{name}.log"
                cmd = [sys.executable, CODE / "train.py", "--config", CODE / job["config"], "--fold", job["fold"],
                       "--seed", job["seed"], "--out", WORK / "runs", "--cache-dir", cache,
                       "--set", f"data.num_workers={workers}", *job.get("set", [])]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), OMP_NUM_THREADS="2", PYTHONPATH=str(CODE))
                p = subprocess.Popen([str(c) for c in cmd], stdout=open(log, "w"), stderr=subprocess.STDOUT,
                                     env=env, cwd=CODE)
                running[g] = (p, name, log, time.time())
                print(f"[start gpu{g}] {name}", flush=True)
        time.sleep(20)
        for g, (p, name, log, ts) in list(running.items()):
            if p.poll() is not None:
                print(f"[done gpu{g} rc={p.returncode} {(time.time() - ts) / 60:.1f}min] {name}\n{tail(log, 3)}",
                      flush=True)
                del running[g]
        if time.time() - last_report > 300:
            last_report = time.time()
            for g, (p, name, log, ts) in running.items():
                print(f"[gpu{g} {name} {(time.time() - ts) / 60:.0f}min] {tail(log, 1)}", flush=True)
    for s in sorted(WORK.glob("runs/**/summary.json")):
        print(s.read_text(), flush=True)


def evaluate():
    cache = find_cache()
    for job in JOBS:
        names = job["name"].split("+")  # "a+b" = ensemble checkpoint của nhiều config
        runs = sorted({Path(p).parents[1] for n in names
                       for p in glob.glob(f"/kaggle/input/**/runs/{n}/*/best.pt", recursive=True)})
        flat = sorted(p for n in names for p in glob.glob(f"/kaggle/input/**/{n}__*.pt", recursive=True))
        if not runs and not flat:
            raise SystemExit(f"không thấy checkpoint của {job['name']}")
        out = WORK / "eval" / job["name"]
        out.mkdir(parents=True, exist_ok=True)
        staging = Path("/tmp/eval_runs") / job["name"]  # gom checkpoint từ nhiều kernel vào 1 chỗ
        for r in runs:
            for ck in r.glob("*/best.pt"):
                dst = staging / f"{r.parents[1].name}_{ck.parent.name}"
                dst.mkdir(parents=True, exist_ok=True)
                if not (dst / "best.pt").exists():
                    os.symlink(ck, dst / "best.pt")
        for ck in flat:
            dst = staging / Path(ck).stem.replace("__", "_")
            dst.mkdir(parents=True, exist_ok=True)
            if not (dst / "best.pt").exists():
                os.symlink(ck, dst / "best.pt")
        print(job["name"], "checkpoint:", sorted(p.name for p in staging.iterdir()), flush=True)
        for split in job["splits"]:
            cmd = [sys.executable, CODE / "evaluate.py", "--runs", staging, "--split", split, "--cache-dir", cache,
                   "--tta", job.get("tta", 8), "--out", out, "--workers", 2]
            if split == "test":
                cmd.append("--final")
            sh(cmd, cwd=CODE, env=dict(os.environ, PYTHONPATH=str(CODE)))


if __name__ == "__main__":
    unpack_code()
    {"prepare": prepare, "train": train, "eval": evaluate}[MODE]()
