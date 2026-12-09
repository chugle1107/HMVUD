"""Chạy chuỗi thí nghiệm trên laptop (Windows), giữ máy không ngủ trong lúc train.

  python scripts/run_local.py <tên-lượt> <config1> [config2 ...]
Log: logs/local/<tên-lượt>/<config>.log · Kết quả: experiments/local/<tên-lượt>/
"""
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    run, configs = sys.argv[1], sys.argv[2:]
    # giữ hệ thống thức (màn hình vẫn có thể tắt) cho tới khi script kết thúc
    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    logdir = ROOT / "logs" / "local" / run
    logdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", NO_ALBUMENTATIONS_UPDATE="1")
    status = open(logdir / "status.txt", "a", encoding="utf-8")
    for c in configs:
        status.write(f"{time.strftime('%F %T')} start {c}\n"); status.flush()
        with open(logdir / f"{c}.log", "w", encoding="utf-8") as log:
            rc = subprocess.run([sys.executable, "scripts/train.py", "--config", f"configs/{c}.yaml",
                                 "data.num_workers=4", f"out_root=experiments/local/{run}"],
                                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        status.write(f"{time.strftime('%F %T')} end {c} exit={rc}\n"); status.flush()
    status.write(f"{time.strftime('%F %T')} all done\n")


if __name__ == "__main__":
    main()
