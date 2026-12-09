#!/bin/bash
# Gom kết quả 1 lượt (bỏ last.pt) và đẩy lên Kaggle thành dataset riêng tư tnthongvn95/dermnet-aws-<RUN>.
# Dùng: bash scripts/upload_results.sh <RUN>
# Chỉ ghi "uploaded" khi Kaggle báo thành công (bản cũ ghi bất kể kết quả → lượt e6spot tưởng đã đẩy mà không có).
RUN=$1
SLUG="dermnet-aws-${RUN//_/-}"   # Kaggle chỉ cho chữ, số và "-" trong tên dataset (lỗi 23/11: final_f0)
source /opt/pytorch/bin/activate
cd ~/dermnet || exit 1
R=~/results/$RUN; rm -rf "$R"; mkdir -p "$R"
rsync -a --exclude last.pt "experiments/$RUN/" "$R/experiments/"
cp -r "logs/$RUN" "$R/logs"
cat > "$R/dataset-metadata.json" <<META
{"title": "$SLUG", "id": "tnthongvn95/$SLUG", "licenses": [{"name": "other"}]}
META
for attempt in 1 2 3; do
  if kaggle datasets status "tnthongvn95/$SLUG" >/dev/null 2>&1; then
    out=$(kaggle datasets version -p "$R" -r zip -m "update" 2>&1)
  else
    out=$(kaggle datasets create -p "$R" -r zip 2>&1)
  fi
  echo "$out" | tail -3 >> "logs/$RUN/status.txt"
  if echo "$out" | grep -qiE "successfully|being created|Dataset version is being created"; then
    echo "$(date '+%F %T') uploaded" >> "logs/$RUN/status.txt"; exit 0
  fi
  sleep 30
done
echo "$(date '+%F %T') UPLOAD FAILED" >> "logs/$RUN/status.txt"; exit 1
