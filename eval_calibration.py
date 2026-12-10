"""Đo calibration (ECE, NLL, Brier, độ tự tin) của 4 mô hình trên tập test.
Dùng lại predictions_*.csv đã có (không chạy lại mô hình, không mở thêm test).
Thêm ECE sau temperature scaling (T chọn trên val của từng mô hình) để xem phần lệch có sửa được không."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[2] / "reports"
D = R / "eval_4models_test"
C = ["MEL","BCC","SCC","AK","NV","BKL","DF","VASC"]
P = ["p_"+c for c in C]
MODELS = {"clin_mobilevit":"Clin-MobileViT-S","dermnet":"DermNet","lgeffnet":"LG-EffNet E","hmv_densenet":"HMV-DenseNet"}
E = R.parent / "experiments"
VAL = {"dermnet":E/"e16/e16a/experiments/e16_full_448_fold0/oof_val.csv","lgeffnet":E/"e18/e18es42/experiments/e18_e_448_fold0/oof_val.csv","clin_mobilevit":D/"val_fold0_clin_mobilevit.csv","hmv_densenet":D/"val_fold4_hmv_densenet.csv"}

def load(f):
    df = pd.read_csv(f)
    if all(p in df for p in P):
        p = df[P].to_numpy(float)
    else:  # oof_val.csv kiểu khác: tìm cột theo tên lớp
        cols=[c for c in df.columns if c.split("_")[-1] in C and c!="label"]
        p = df[[next(c for c in cols if c.endswith(k)) for k in C]].to_numpy(float)
    y = df["label"].to_numpy(int)
    return p/p.sum(1,keepdims=True), y

def ece(p, y, n=15):
    conf=p.max(1); ok=(p.argmax(1)==y); e=0; bins=[]
    edges=np.linspace(0,1,n+1)
    for a,b in zip(edges[:-1],edges[1:]):
        m=(conf>a)&(conf<=b)
        if m.any():
            e+=m.mean()*abs(ok[m].mean()-conf[m].mean())
            bins.append((conf[m].mean(),ok[m].mean(),m.sum()))
    return e,bins

def cw_ece(p,y,n=15):  # classwise ECE trung bình 8 lớp
    out=[]
    for k in range(p.shape[1]):
        c=p[:,k]; t=(y==k); e=0
        for a,b in zip(np.linspace(0,1,n+1)[:-1],np.linspace(0,1,n+1)[1:]):
            m=(c>a)&(c<=b)
            if m.any(): e+=m.mean()*abs(t[m].mean()-c[m].mean())
        out.append(e)
    return float(np.mean(out))

def nll(p,y): return float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean())
def brier(p,y): return float(((p-np.eye(p.shape[1])[y])**2).sum(1).mean())
def temp(p,T):
    l=np.log(np.clip(p,1e-12,1))/T; l-=l.max(1,keepdims=True); e=np.exp(l); return e/e.sum(1,keepdims=True)
def fitT(p,y): 
    Ts=np.exp(np.linspace(np.log(0.2),np.log(5),400)); return float(Ts[np.argmin([nll(temp(p,T),y) for T in Ts])])

def val_file(k): return VAL.get(k)

res={}; fig,ax=plt.subplots(1,4,figsize=(16,4.2))
for i,(k,name) in enumerate(MODELS.items()):
    p,y=load(D/f"predictions_{k}.csv")
    e,bins=ece(p,y); T=None; eT=None
    vf=val_file(k)
    if vf and vf.exists():
        try:
            pv,yv=load(vf); T=fitT(pv,yv); eT=ece(temp(p,T),y)[0]
        except Exception as ex: print("bỏ qua T cho",k,ex,file=sys.stderr)
    ok=p.argmax(1)==y; conf=p.max(1)
    res[k]=dict(name=name,acc=float(ok.mean()),mean_conf=float(conf.mean()),
        conf_correct=float(conf[ok].mean()),conf_wrong=float(conf[~ok].mean()),
        ece=float(e),cw_ece=cw_ece(p,y),nll=nll(p,y),brier=brier(p,y),
        T=T,ece_after_T=None if eT is None else float(eT),val_file=str(vf) if vf else None)
    a=ax[i]; a.plot([0,1],[0,1],"k--",lw=1)
    xs,ys,ns=zip(*bins); a.bar(xs,ys,width=0.06,alpha=.7); a.plot(xs,ys,"o-")
    a.set_title(f"{name}\nECE={e*100:.1f}%"); a.set_xlabel("độ tự tin"); a.set_xlim(0,1); a.set_ylim(0,1)
ax[0].set_ylabel("tỉ lệ đúng thực tế")
plt.tight_layout(); plt.savefig(D/"calibration_reliability.png",dpi=130)
json.dump(res,open(D/"calibration.json","w",encoding="utf-8"),ensure_ascii=False,indent=2)

L=["# Calibration trên tập test (3947 ảnh, không TTA)","",
"Dùng lại dự đoán test đã có, không mở thêm test. ECE: chênh lệch trung bình giữa độ tự tin và tỉ lệ đúng (thấp = tốt). "
"Dương (tự tin > đúng) là overconfident, âm là underconfident.","",
"| Mô hình | Acc | Tự tin TB | Lệch (TB−Acc) | Tự tin khi đúng | Tự tin khi sai | ECE | Classwise ECE | NLL | Brier | T (val) | ECE sau T |",
"|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
for r in res.values():
    L.append(f"| {r['name']} | {r['acc']*100:.1f}% | {r['mean_conf']*100:.1f}% | {(r['mean_conf']-r['acc'])*100:+.1f} | {r['conf_correct']*100:.1f}% | {r['conf_wrong']*100:.1f}% | "
             f"{r['ece']*100:.2f}% | {r['cw_ece']*100:.2f}% | {r['nll']:.3f} | {r['brier']:.3f} | "
             f"{'-' if r['T'] is None else f'{r['T']:.2f}'} | {'-' if r['ece_after_T'] is None else f'{r['ece_after_T']*100:.2f}%'} |")
L+=["","Biểu đồ: calibration_reliability.png. T>1 nghĩa là mô hình quá tự tin (cần làm mềm), T<1 là thiếu tự tin."]
(D/"calibration.md").write_text("\n".join(L),encoding="utf-8"); print("\n".join(L))

# ---- Bảng tra cho web demo: độ tự tin x% -> tỉ lệ đúng thực tế trên test (cửa sổ ±5 điểm) ----
lut = {}
for k in MODELS:
    p, y = load(D / f"predictions_{k}.csv"); c = p.max(1); ok = p.argmax(1) == y
    rows = []
    for g in range(0, 101):
        m = np.abs(c * 100 - g) <= 5
        rows.append(None if m.sum() < 30 else [round(float(ok[m].mean()) * 100, 1), int(m.sum())])
    lut[k] = rows
out = Path(__file__).resolve().parent / "results" / "calibration_lookup.json"
out.write_text(json.dumps({"note": "test 3947 ảnh, không TTA; [tỉ lệ đúng %, số ca] theo độ tự tin 0..100 (±5)", "lut": lut}), encoding="utf-8")
print("->", out)
