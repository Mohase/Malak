#!/usr/bin/env python3
"""
1D ResNet regressing floor position (x, y) in metres from CSI amplitude.

Reads the validated BSC pipeline outputs directly -- NOT the old scripts/
merged-CSV path, which used pixel box-centres from a different session set:

    data/processed/sync_walk_1rx.npz   CSI + YOLO labels, camera-synced
    data/processed/walk_xy.npz         same packets, position in metres

Target is (x, y) on the floor, TX at (0,0), RX at (5.06, 0). Metres rather than
pixels so the error is reportable in cm and directly comparable to the Fresnel
geometry.

Splits are CONTIGUOUS IN TIME with a gap of one window between them. At 100 Hz
adjacent packets are near-duplicates and the measured correlation time is ~21 s,
so a random split would leak and report a meaningless score.

Ground-truth coverage is x in [0, 2.7] m: the camera cannot see the floor nearer
than 2.38 m to itself, so the RX half of the link carries no labels. The script
refuses to run if asked to evaluate outside the labelled region.

Usage:
    python3 BSC/train_position_cnn.py                    # defaults
    python3 BSC/train_position_cnn.py --window 64 --epochs 60
"""
import argparse, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC = os.path.join(ROOT, "data", "processed")
MODELS = os.path.join(ROOT, "data", "models")


class DataProblem(Exception):
    """Input cannot support training. Never silently worked around."""


def load(args):
    # Slim file first: float16 amplitude of the active subcarriers plus (x, y).
    # ~23 MB instead of ~45 MB, so it travels through git without dragging the
    # full complex I/Q into the repo history. float16 costs 0.03 on an
    # amplitude scale of ~29, far under the int8 quantisation step of the raw
    # I/Q, so nothing measurable is lost.
    slim = os.path.join(PROC, f"train_{args.session}.npz")
    if os.path.exists(slim):
        z = np.load(slim, allow_pickle=True)
        amp = z["amp"].astype(np.float32); y = z["xy"].astype(np.float32)
        ok = z["valid"] & np.isfinite(y).all(1)
        print(f"  slim set: {len(amp)} packets, {amp.shape[1]} subcarriers, "
              f"{int(ok.sum())} with a valid position ({ok.mean()*100:.1f} %)")
        print(f"  x {y[ok,0].min():+.2f}..{y[ok,0].max():+.2f} m   "
              f"y {y[ok,1].min():+.2f}..{y[ok,1].max():+.2f} m")
        return amp, y, ok

    sp = os.path.join(PROC, f"sync_{args.session}.npz")
    xp = os.path.join(PROC, f"{args.session.split('_')[0]}_xy.npz")
    for p in (sp, xp):
        if not os.path.exists(p):
            raise DataProblem(
                f"missing {p} (and no slim {os.path.basename(slim)}). Run "
                "detect_video.py, sync_csi_camera.py and the homography step first.")
    s = np.load(sp, allow_pickle=True)
    g = np.load(xp, allow_pickle=True)
    iq = s["iq"]
    if len(iq) != len(g["x"]):
        raise DataProblem(f"sync has {len(iq)} packets, xy has {len(g['x'])}; "
                          "they must come from the same capture")

    active = np.flatnonzero((np.abs(iq) > 0).mean(0) == 1.0)
    if active.size < 8:
        raise DataProblem(f"only {active.size} always-on subcarriers")
    amp = np.abs(iq[:, active]).astype(np.float32)         # (N, S)
    y = np.stack([g["x"], g["y"]], 1).astype(np.float32)   # (N, 2) metres
    ok = g["valid"] & np.isfinite(y).all(1)
    print(f"  {len(amp)} packets, {active.size} subcarriers, "
          f"{int(ok.sum())} with a valid position ({ok.mean()*100:.1f} %)")
    print(f"  x {y[ok,0].min():+.2f}..{y[ok,0].max():+.2f} m   "
          f"y {y[ok,1].min():+.2f}..{y[ok,1].max():+.2f} m")
    return amp, y, ok


def windows(ok, W, stride):
    """Start indices of fully-valid windows."""
    okc = np.concatenate([[0], np.cumsum(ok)])
    starts = np.arange(0, len(ok) - W, stride)
    full = (okc[starts + W] - okc[starts]) == W
    return starts[full]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="walk_1rx")
    ap.add_argument("--window", type=int, default=64, help="packets per window (0.64 s at 100 Hz)")
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--tag", default="pos_walk")
    args = ap.parse_args()

    try:
        import torch, torch.nn as nn
        from torch.utils.data import Dataset, DataLoader
    except ImportError:
        sys.exit("pytorch is required:  pip install torch")

    print("=" * 70)
    print("  CSI -> floor position, 1D ResNet")
    print("=" * 70)
    amp, tgt, ok = load(args)
    W, S = args.window, amp.shape[1]
    starts = windows(ok, W, args.stride)
    if starts.size < 500:
        raise DataProblem(f"only {starts.size} valid windows; need far more to train")
    print(f"  {starts.size} windows of {W} packets (stride {args.stride})")

    # contiguous temporal split, with a one-window gap so no window straddles a boundary
    n = starts.size
    i_tr, i_va = int(0.70 * n), int(0.85 * n)
    gap = max(1, W // args.stride)
    tr = starts[: i_tr - gap]
    va = starts[i_tr + gap: i_va - gap]
    te = starts[i_va + gap:]
    print(f"  temporal split -> train {len(tr)}  val {len(va)}  test {len(te)}"
          f"   (gap {gap} windows at each boundary)")

    # normalisation from TRAIN ONLY
    tr_pk = np.concatenate([np.arange(s, s + W) for s in tr[:: max(1, len(tr) // 2000)]])
    mu, sd = amp[tr_pk].mean(0), amp[tr_pk].std(0) + 1e-6
    lo = tgt[np.concatenate([np.arange(s, s + W) for s in tr[::10]])].min(0)
    hi = tgt[np.concatenate([np.arange(s, s + W) for s in tr[::10]])].max(0)
    print(f"  target range from train: x {lo[0]:+.2f}..{hi[0]:+.2f}  y {lo[1]:+.2f}..{hi[1]:+.2f} m")

    class DS(Dataset):
        def __init__(self, st): self.st = st
        def __len__(self): return len(self.st)
        def __getitem__(self, i):
            s = self.st[i]
            x = (amp[s:s + W] - mu) / sd                       # (W, S)
            t = (tgt[s + W // 2] - lo) / (hi - lo)             # centre of window
            return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(t.astype(np.float32))

    class Block(nn.Module):
        def __init__(self, ci, co, stride=1):
            super().__init__()
            self.c1 = nn.Conv1d(ci, co, 3, stride=stride, padding=1, bias=False)
            self.b1 = nn.BatchNorm1d(co)
            self.c2 = nn.Conv1d(co, co, 3, padding=1, bias=False)
            self.b2 = nn.BatchNorm1d(co)
            self.ds = None
            if stride != 1 or ci != co:
                self.ds = nn.Sequential(nn.Conv1d(ci, co, 1, stride=stride, bias=False),
                                        nn.BatchNorm1d(co))
        def forward(self, x):
            r = x if self.ds is None else self.ds(x)
            x = torch.relu(self.b1(self.c1(x)))
            return torch.relu(self.b2(self.c2(x)) + r)

    class Net(nn.Module):
        """Same 1D ResNet as scripts/train_detector.py: time is the channel axis,
        convolution runs across subcarriers. Head outputs 2 values, not 3 --
        there is no confidence target here, the person is present throughout."""
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv1d(W, 64, 7, stride=2, padding=3, bias=False),
                nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(3, stride=2, padding=1))
            self.l1 = Block(64, 64)
            self.l2 = Block(64, 128, stride=2); self.d2 = nn.Dropout1d(0.1)
            self.l3 = Block(128, 256, stride=2); self.d3 = nn.Dropout1d(0.1)
            self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                      nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.4),
                                      nn.Linear(128, 2), nn.Sigmoid())
        def forward(self, x):
            x = self.stem(x); x = self.l1(x)
            x = self.d2(self.l2(x)); x = self.d3(self.l3(x))
            return self.head(x)

    # Trivial baselines, so the network's MAE can be judged rather than admired.
    tr_c = tgt[np.array([s + W // 2 for s in tr])]
    va_c = tgt[np.array([s + W // 2 for s in va])]
    te_c = tgt[np.array([s + W // 2 for s in te])]
    b_mean = np.abs(te_c - tr_c.mean(0)).mean(0) * 100
    b_med = np.abs(te_c - np.median(tr_c, 0)).mean(0) * 100
    print(f"  BASELINE (predict train mean)   test MAE  x {b_mean[0]:5.1f} cm  y {b_mean[1]:5.1f} cm")
    print(f"  BASELINE (predict train median) test MAE  x {b_med[0]:5.1f} cm  y {b_med[1]:5.1f} cm")

    dev = ("cuda" if torch.cuda.is_available()
           else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"  device: {dev}")
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    nw = 0 if dev == "mps" else 4
    dl_tr = DataLoader(DS(tr), batch_size=args.batch, shuffle=True, num_workers=nw, drop_last=True)
    dl_va = DataLoader(DS(va), batch_size=256, num_workers=nw)
    dl_te = DataLoader(DS(te), batch_size=256, num_workers=nw)
    span = torch.tensor(hi - lo, device=dev)

    def run(dl, train=False):
        net.train(train); tot = np.zeros(2); nb = 0; L = 0.0
        for xb, tb in dl:
            xb, tb = xb.to(dev), tb.to(dev)
            with torch.set_grad_enabled(train):
                p = net(xb); loss = nn.functional.mse_loss(p, tb)
            if train:
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            L += loss.item()
            tot += ((p - tb).abs() * span).mean(0).detach().cpu().numpy(); nb += 1
        return L / nb, tot / nb          # loss, per-axis MAE in metres

    os.makedirs(MODELS, exist_ok=True)
    mp = os.path.join(MODELS, f"csi_{args.tag}.pt")
    best, bad, hist = np.inf, 0, []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        ltr, mtr = run(dl_tr, True)
        lva, mva = run(dl_va)
        sch.step(lva); hist.append(dict(epoch=ep, train=ltr, val=lva,
                                        val_mae_x_cm=float(mva[0] * 100), val_mae_y_cm=float(mva[1] * 100)))
        flag = ""
        if lva < best:
            best, bad = lva, 0
            torch.save(dict(state=net.state_dict(), mu=mu, sd=sd, lo=lo, hi=hi,
                            window=W, subcarriers=S), mp); flag = "  <- best"
        else:
            bad += 1
        print(f"  ep {ep:3d}  train {ltr:.5f}  val {lva:.5f}   "
              f"val MAE  x {mva[0]*100:5.1f} cm  y {mva[1]*100:5.1f} cm  "
              f"({time.time()-t0:.0f}s){flag}")
        if bad >= args.patience:
            print(f"  early stop at epoch {ep}"); break

    net.load_state_dict(torch.load(mp, map_location=dev, weights_only=False)["state"])
    _, mte = run(dl_te)
    print("\n" + "=" * 70)
    print(f"  TEST MAE   x {mte[0]*100:.1f} cm   y {mte[1]*100:.1f} cm   "
          f"euclidean ~{np.hypot(*mte)*100:.1f} cm")
    print(f"  baseline   x {b_mean[0]:.1f} cm   y {b_mean[1]:.1f} cm   (predict the train mean)")
    imp = (1 - np.array([mte[0]*100, mte[1]*100]) / b_mean) * 100
    print(f"  improvement over baseline:  x {imp[0]:+.0f} %   y {imp[1]:+.0f} %")
    if imp.max() < 5:
        print("  WARNING: barely beats predicting a constant. The model has not learned position.")
    print("=" * 70)

    # save predictions for the ellipse analysis
    net.eval(); P, T = [], []
    with torch.no_grad():
        for xb, tb in dl_te:
            P.append(net(xb.to(dev)).cpu().numpy()); T.append(tb.numpy())
    P = np.vstack(P) * (hi - lo) + lo; T = np.vstack(T) * (hi - lo) + lo
    op = os.path.join(PROC, f"pred_{args.tag}.npz")
    np.savez_compressed(op, pred=P, true=T, test_starts=te, window=W,
                        history=json.dumps(hist),
                        test_mae_cm=np.array([mte[0]*100, mte[1]*100]))
    print(f"\n  model       {mp}")
    print(f"  predictions {op}   <- bring this back for the Fresnel-ellipse analysis")


if __name__ == "__main__":
    try:
        main()
    except DataProblem as e:
        sys.exit(f"\nDATA PROBLEM: {e}\n")
