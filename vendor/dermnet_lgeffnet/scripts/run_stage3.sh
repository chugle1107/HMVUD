#!/bin/bash
# Chạy giai đoạn 3 (384px) cho các lượt final đã xong → đẩy lên Kaggle → chạy tiếp hàng chờ E9 (run_aws.sh, tự tắt máy cuối).
# Dùng: bash scripts/run_stage3.sh <RUN> <cfg>=<thư-mục-lượt-cũ> [...] -- <RUN_E9> <cfg_e9> [...]
#   vd: bash scripts/run_stage3.sh fin384f0 final_dn384_f0=experiments/final_f0/final_dn_fold0 \
#         final_r18_384_f0=experiments/final_r18f0/final_r18_fold0 -- e9a e9_mix_long_s2 e9_long150_s2
RUN=$1; shift
source /opt/pytorch/bin/activate
cd ~/dermnet
export PYTHONIOENCODING=utf-8
mkdir -p logs/$RUN
while [ $# -gt 0 ] && [ "$1" != "--" ]; do
  cfg=${1%%=*}; src=${1#*=}; shift
  name=$(python -c "import yaml,sys;d=yaml.safe_load(open('configs/$cfg.yaml'));print(f\"{d['name']}_fold{d['data']['fold']}\")")
  echo "$(date '+%F %T') start $cfg (từ $src)" >> logs/$RUN/status.txt
  python scripts/prep_stage3.py "$src" "experiments/$RUN/$name" >> logs/$RUN/$cfg.log 2>&1 &&
  timeout 3h python scripts/train.py --config configs/$cfg.yaml data.num_workers=7 out_root=experiments/$RUN \
      >> logs/$RUN/$cfg.log 2>&1
  rc=$?
  echo "$(date '+%F %T') end $cfg exit=$rc" >> logs/$RUN/status.txt
done
bash scripts/upload_results.sh "$RUN"
shift   # bỏ "--"
[ $# -gt 0 ] && bash scripts/run_aws.sh "$@"
