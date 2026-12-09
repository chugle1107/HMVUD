"""Ước tính chi phí AWS NGAY LẬP TỨC (không chờ hóa đơn trễ 8–24h): giờ chạy của từng máy × đơn giá.

  python scripts/aws_cost_now.py                              # máy đang chạy + lần chạy gần nhất của máy đã tắt
  python scripts/aws_cost_now.py --since "2026-11-29 16:00"   # chỉ cộng các lần chạy bắt đầu từ mốc này (UTC)

Thời gian chạy: máy đang chạy = bây giờ − LaunchTime; máy đã tắt = giờ tắt (StateTransitionReason) − LaunchTime.
Giá Singapore (AWS Price List API, 29/11/2026): g4dn.2xlarge on-demand $1.052/h; Spot = giá thị trường hiện tại
theo vùng của máy; ổ gp3 $0.096/GB-tháng; snapshot ~$0.05/GB-tháng. Chỉ là ƯỚC TÍNH (bỏ qua phí mạng/IP nhỏ),
và chỉ thấy LẦN CHẠY GẦN NHẤT của mỗi máy — con số chính thức vẫn là trang Billing.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

OD = {"g4dn.2xlarge": 1.052}


def aws(*args):
    exe = shutil.which("aws") or str(Path.home() / "scoop" / "shims" / "aws.exe")
    return json.loads(subprocess.check_output([exe, *args, "--output", "json"]))


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2000-01-01 00:00", help="chỉ tính lần chạy bắt đầu từ mốc này (UTC)")
    a = ap.parse_args()
    t0 = datetime.fromisoformat(a.since).replace(tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    print(f"Lúc {now:%H:%M} UTC = {(now.hour + 7) % 24:02d}:{now:%M} giờ VN · tính các lần chạy từ {a.since} UTC\n")
    print(f"{'máy':<18}{'id':<21}{'loại':<8}{'trạng thái':<10}{'giờ':>6}{'$/h':>7}{'đã tốn':>9}")
    total = 0.0
    for r in aws("ec2", "describe-instances")["Reservations"]:
        for i in r["Instances"]:
            if i["InstanceType"] not in OD:
                continue
            name = next((t["Value"] for t in i.get("Tags", []) if t["Key"] == "Name"), "-")
            spot = i.get("InstanceLifecycle") == "spot"
            price = OD[i["InstanceType"]]
            if spot:
                h = aws("ec2", "describe-spot-price-history", "--instance-types", i["InstanceType"],
                        "--availability-zone", i["Placement"]["AvailabilityZone"],
                        "--product-descriptions", "Linux/UNIX", "--max-items", "1")["SpotPriceHistory"]
                price = float(h[0]["SpotPrice"]) if h else price
            start, state = ts(i["LaunchTime"]), i["State"]["Name"]
            if state == "running":
                end = now
            else:
                m = re.search(r"\((\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) GMT\)", i.get("StateTransitionReason", ""))
                end = datetime.fromisoformat(m.group(1)).replace(tzinfo=timezone.utc) if m else None
            if end is None:  # máy tự tắt từ bên trong (shutdown -h) → AWS không ghi giờ tắt
                if start >= t0:
                    print(f"{name[:17]:<18}{i['InstanceId']:<21}{'spot' if spot else 'on-dem':<8}{state:<10}"
                          f"{'?':>6}{price:>7.3f}   (không rõ giờ tắt — xem logs/<RUN>/status.txt)")
                continue
            hrs = max(0.0, (end - start).total_seconds() / 3600) if start >= t0 else 0.0
            cost = hrs * price
            total += cost
            if hrs > 0 or state == "running":
                print(f"{name[:17]:<18}{i['InstanceId']:<21}{'spot' if spot else 'on-dem':<8}{state:<10}"
                      f"{hrs:>6.2f}{price:>7.3f}{cost:>8.2f}$")
    vols = aws("ec2", "describe-volumes")["Volumes"]
    gb = sum(v["Size"] for v in vols)
    sgb = sum(s["VolumeSize"] for s in aws("ec2", "describe-snapshots", "--owner-ids", "self")["Snapshots"])
    disk_day = gb * 0.096 / 30 + sgb * 0.05 / 30
    print(f"\nTiền MÁY (các lần chạy trên): ${total:.2f}")
    print(f"Ổ đĩa {gb} GB + snapshot {sgb} GB: ${disk_day:.2f}/ngày (tính cả khi máy tắt)")


if __name__ == "__main__":
    main()
