#!/usr/bin/env python3
"""
Evaluate a trained position CNN on a DIFFERENT session -- cross-session test.

The walk model is trained and tested on temporally-split slices of one 30-minute
recording. That rules out packet-level leakage but not session-level overfitting:
same room, same hardware state, same afternoon. CSI fingerprints are known to
drift between sessions, so a within-session score is an upper bound.

This runs the trained model on the Fresnel session -- a separate recording, with
the subject standing still at three positions rather than walking. Same camera,
same homography, so the metre labels are directly comparable.

Usage:
    python3 BSC/eval_position_cnn.py --model pos_walk --session fresnel_1rx
"""
import argparse, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
MODELS = os.path.join(ROOT, "data", "models")


class DataProblem(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="pos_walk")
    ap.add_argument("--session", default="fresnel_1rx")
    ap.add_argument("--stride", type=int, default=8)
    a = ap.parse_args()
    import torch, torch.nn as nn

    mp = os.path.join(MODELS, f"csi_{a.model}.pt")
    dp = os.path.join(PROC, f"train_{a.session}.npz")
    for p in (mp, dp):
        if not os.path.exists(p):
            raise DataProblem(f"missing {p}")
    ck = torch.load(mp, map_location="cpu", weights_only=False)
    W, mu, sd, lo, hi = ck["window"], ck["mu"], ck["sd"], ck["lo"], ck["hi"]

    z = np.load(dp, allow_pickle=True)
    amp = z["amp"].astype(np.float32); xy = z["xy"].astype(np.float32)
    ok = z["valid"] & np.isfinite(xy).all(1)
    seg = z["seg"] if "seg" in z.files else np.zeros(len(amp), np.int8)
    labels = [str(v) for v in z["seg_labels"]] if "seg_labels" in z.files else ["all"]
    if amp.shape[1] != ck["subcarriers"]:
        raise DataProblem(f"model expects {ck['subcarriers']} subcarriers, "
                          f"{a.session} has {amp.shape[1]}")

    # rebuild the architecture from the checkpoint's window size
    class Block(nn.Module):
        def __init__(s, ci, co, st=1):
            super().__init__()
            s.c1 = nn.Conv1d(ci, co, 3, stride=st, padding=1, bias=False); s.b1 = nn.BatchNorm1d(co)
            s.c2 = nn.Conv1d(co, co, 3, padding=1, bias=False); s.b2 = nn.BatchNorm1d(co)
            s.ds = nn.Sequential(nn.Conv1d(ci, co, 1, stride=st, bias=False),
                                 nn.BatchNorm1d(co)) if (st != 1 or ci != co) else None
        def forward(s, x):
            r = x if s.ds is None else s.ds(x)
            x = torch.relu(s.b1(s.c1(x)))
            return torch.relu(s.b2(s.c2(x)) + r)

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.stem = nn.Sequential(nn.Conv1d(W, 64, 7, stride=2, padding=3, bias=False),
                                   nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(3, stride=2, padding=1))
            s.l1 = Block(64, 64); s.l2 = Block(64, 128, 2); s.d2 = nn.Dropout1d(0.1)
            s.l3 = Block(128, 256, 2); s.d3 = nn.Dropout1d(0.1)
            s.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                   nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.4),
                                   nn.Linear(128, 2), nn.Sigmoid())
        def forward(s, x):
            x = s.stem(x); x = s.l1(x); x = s.d2(s.l2(x)); x = s.d3(s.l3(x)); return s.head(x)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = Net().to(dev); net.load_state_dict(ck["state"]); net.eval()

    okc = np.concatenate([[0], np.cumsum(ok)])
    st = np.arange(0, len(ok) - W, a.stride)
    st = st[(okc[st + W] - okc[st]) == W]
    if st.size < 50:
        raise DataProblem(f"only {st.size} valid windows in {a.session}")
    print(f"  {a.session}: {st.size} windows of {W} packets")

    P = []
    with torch.no_grad():
        for i in range(0, len(st), 256):
            b = np.stack([(amp[s:s + W] - mu) / sd for s in st[i:i + 256]])
            P.append(net(torch.from_numpy(b.astype(np.float32)).to(dev)).cpu().numpy())
    P = np.vstack(P) * (hi - lo) + lo
    T = xy[st + W // 2]
    err = np.abs(P - T); eu = np.hypot(*err.T)

    print("\n" + "=" * 66)
    print(f"  CROSS-SESSION: model '{a.model}' evaluated on '{a.session}'")
    print("=" * 66)
    print(f"  MAE      x {err[:,0].mean()*100:5.1f} cm   y {err[:,1].mean()*100:5.1f} cm"
          f"   euclidean {eu.mean()*100:5.1f} cm (median {np.median(eu)*100:.1f})")
    base = np.abs(T - T.mean(0)).mean(0) * 100
    print(f"  baseline x {base[0]:5.1f} cm   y {base[1]:5.1f} cm   (predict this session's mean)")
    sg = seg[st + W // 2]
    if len(labels) > 1:
        print(f"\n  {'segment':10s} {'n':>6s}  {'true y':>8s}  {'pred y':>8s}  "
              f"{'MAE x':>7s} {'MAE y':>7s}")
        for k, l in enumerate(labels):
            m = sg == k
            if m.sum() == 0: continue
            print(f"  {l:10s} {int(m.sum()):6d}  {T[m,1].mean():+7.2f}m  {P[m,1].mean():+7.2f}m  "
                  f"{err[m,0].mean()*100:6.1f} {err[m,1].mean()*100:6.1f}")
        print("\n  Ordering of predicted y across the three positions is the thing to look at:")
        print("  if it is monotonic, the model transfers; if flat, it memorised the walk.")
    op = os.path.join(PROC, f"pred_{a.model}_on_{a.session}.npz")
    np.savez_compressed(op, pred=P, true=T, seg=sg, seg_labels=np.array(labels), starts=st)
    print(f"\n  wrote {op}")


if __name__ == "__main__":
    try:
        main()
    except DataProblem as e:
        sys.exit(f"\nDATA PROBLEM: {e}\n")
