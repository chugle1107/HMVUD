#!/bin/bash
# E12: train đủ 3 giai đoạn (cfg FULL) → chạy tiếp giai đoạn 4 ở 448px (cfg S4, từ best.pt của FULL) → đẩy Kaggle
# → nếu còn hàng chờ thì chạy tiếp (run_aws.sh, tự tắt cuối), không thì tắt máy.
# Dùng: bash scripts/run_e12.sh <RUN> <cfg_full> <cfg_s4> [<RUN_tiếp> <cfg> ...]
RUN=$1; FULL=$2; S4=$3; shift 3
source /opt/pytorch/bin/activate
cd ~/dermnet
export PYTHONIOENCODING=utf-8
mkdir -p logs/$RUN
sudo shutdown -h +660 "watchdog 11h"
echo "$(date '+%F %T') start $FULL" >> logs/$RUN/status.txt
timeout 5h python scripts/train.py --config configs/$FULL.yaml data.num_workers=7 out_root=experiments/$RUN \
    >> logs/$RUN/$FULL.log 2>&1
rc=$?
echo "$(date '+%F %T') end $FULL exit=$rc" >> logs/$RUN/status.txt
bash scripts/run_stage3.sh $RUN $S4=experiments/$RUN/${FULL}_fold0 --
[ $# -gt 0 ] && bash scripts/run_aws.sh "$@"
sudo shutdown -h now
