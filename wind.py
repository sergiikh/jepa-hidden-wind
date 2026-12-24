"""Wind in the doorway: a tiny hidden-rule game and small JEPAs trained on it. One file.

Frame 0: the ball is next to a door. Frame 1: it went through and was pushed along the wall by +t. Frame 2: it was placed elsewhere in the same room (no action).
Frame 3: it moved to the door (known action). Frame 4 is the question: it went back through and was pushed by -t. t can only be read exactly from frames 0 and 1.
A +t / -t pair shares frames 0, 2, 3 and all actions; only frame 1 and the answer differ.
The write-up counts frames from 1, the code counts from 0.

python wind.py --baselines   simple baselines and shortcut formulas, no training
python wind.py --quick       checks that the script runs end to end (CPU, about a minute)
python wind.py               full run (needs a GPU, 2 to 3 hours on a Colab T4)
"""
import argparse, itertools, json, math, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SIZE, BORDER, C, R, DOOR, PX = 224, 14, 112, 7.0, 18, 56
MOVE = 35.0                                   # largest approach move per axis, px
D = 192

# ---------- game ----------
ALL = np.arange(72, 153)
OLD, NEW = ALL[(ALL // 8) % 3 != 1], ALL[(ALL // 8) % 3 == 1]
SPLITS = {"train": (OLD, 6, 18, 101), "dev": (OLD, 6, 18, 102), "devC": (OLD, 20, 34, 103),      # used for development
          "A": (OLD, 6, 18, 201), "B": (NEW, 6, 18, 202), "C": (OLD, 20, 34, 203)}               # final test, each model scored once


def make(split, n, plain=False):
    """Returns positions P [n, 2, 5, 2] (x, y), actions A [n, 2, 4, 2] and scenes S."""
    doors, lo, hi, seed = SPLITS[split]; r = np.random.default_rng(seed); u = lambda a, b: r.uniform(a, b, n)
    axis, side, door, t = r.integers(0, 2, n), r.choice([-1, 1], n), r.choice(doors, n), u(lo, hi)
    y0, y3 = door + u(-14, 14), door + u(-14, 14); back, along = u(0, MOVE), u(-MOVE, MOVE)
    col = r.integers(0, 256, (n, 3)); col[np.arange(n), r.integers(0, 3, n)] = r.integers(0, 90, n)
    S = {"axis": axis, "door": door, "thick": r.integers(7, 12, n), "bg": r.integers(200, 256, (n, 3)), "wall": r.integers(0, 60, (n, 3)), "col": col, "side": side, "t": t}
    if plain: S.update(thick=np.full(n, 9), bg=np.full((n, 3), 235), wall=np.full((n, 3), 30), col=np.tile([40, 60, 200], (n, 1)))
    near, far = C + side * 17.0, C - side * 17.0; P, A = [], []
    for s in (1, -1):
        w = s * t
        p = [(near, y0), (C - side * 18.0, y0 + w), (far - side * back, y3 - along), (far, y3), (C + side * 18.0, y3 - w)]
        a = [(-side, 0), (0, 0), (side * back / MOVE, along / MOVE), (side, 0)]
        f = lambda L: np.stack([np.stack([np.broadcast_to(np.asarray(v, float), n) for v in q], -1) for q in L], 1)
        P.append(f(p)); A.append(f(a))
    P, A = np.stack(P, 1), np.stack(A, 1); k = axis == 0; P[k], A[k] = P[k][..., ::-1].copy(), A[k][..., ::-1].copy()
    assert P.min() >= BORDER + R and P.max() <= SIZE - BORDER - R
    return P.astype(np.float32), A.astype(np.float32), S


def backs(S, i):
    """Scenes i without the ball [B, 3, 224, 224] and ball colours."""
    g = torch.arange(SIZE, dtype=torch.float32, device=DEV); f = lambda k: torch.tensor(np.asarray(S[k][i]), dtype=torch.float32, device=DEV); B = len(f("door"))
    half = torch.div(f("thick"), 2, rounding_mode="floor")[:, None]
    st = ((g >= C - half) & (g <= C + half))[:, None, :]; d = ((g >= f("door")[:, None] - DOOR) & (g <= f("door")[:, None] + DOOR))[:, :, None]
    b = f("bg")[:, :, None, None].expand(B, 3, SIZE, SIZE); w = f("wall")[:, :, None, None]
    b = torch.where((st & d)[:, None], torch.full_like(b, 255.0), torch.where((st & ~d)[:, None], w, b))
    e = ((g >= BORDER - 4) & (g < BORDER)) | ((g >= SIZE - BORDER) & (g < SIZE - BORDER + 4)); b = torch.where((e[None, :] | e[:, None])[None, None], w, b)
    return torch.where((f("axis") == 0)[:, None, None, None], b.transpose(2, 3), b), f("col")


def paint(b, col, p):
    """Ball at positions p [B, K, 2] on scenes b, shrunk 4x; uint8 [B, K, 3, 56, 56]."""
    g = torch.arange(SIZE, dtype=torch.float32, device=DEV); B, K = p.shape[:2]
    a = torch.exp(-((g - p[..., 0, None, None]) ** 2 + (g[:, None] - p[..., 1, None, None]) ** 2) / (2 * R * R))[:, :, None]
    return F.avg_pool2d((b[:, None] * (1 - a) + col[:, None, :, None, None] * a).flatten(0, 1), 4).round().byte().reshape(B, K, 3, PX, PX)


def paint1(b, col, p, small, w=72):
    """Same for one scene and many positions p [K, 2], redrawing only a w x w square around the ball (beyond it the trace is under 1 brightness level)."""
    o = ((p - w / 2) / 4).round().long().mul(4).clamp(0, SIZE - w); k = torch.arange(w, device=DEV); X, Y = o[:, :1] + k, o[:, 1:] + k
    a = torch.exp(-((X.float() - p[:, :1]) ** 2)[:, None, :] / (2 * R * R)) * torch.exp(-((Y.float() - p[:, 1:]) ** 2)[:, :, None] / (2 * R * R)); a = a[:, None]
    bb = b[0][:, Y[:, :, None], X[:, None, :]].transpose(0, 1); q = F.avg_pool2d(bb * (1 - a) + col[0][None, :, None, None] * a, 4).round().byte()
    out = small.expand(len(p), -1, -1, -1).clone(); i = torch.arange(len(p), device=DEV)[:, None, None]; j = torch.arange(w // 4, device=DEV); oy, ox = o[:, 1, None] // 4 + j, o[:, 0, None] // 4 + j
    out[i, :, oy[:, :, None], ox[:, None, :]] = q.permute(0, 2, 3, 1); return out


@torch.no_grad()
def load(split, n, plain=False):
    P, A, S = make(split, n, plain); out = []
    for i in range(0, n, 64):
        b, col = backs(S, slice(i, i + 64)); out.append(paint(b, col, torch.tensor(P[i:i + 64], device=DEV).flatten(1, 2)).reshape(-1, 2, 5, 3, PX, PX).cpu())
    return torch.cat(out), torch.tensor(A), torch.tensor(P), S


# ---------- simple baselines ----------
def along(P, S):
    """Coordinate along the wall [n, 2, 5]."""
    return np.where(S["axis"][:, None, None] == 1, P[..., 1], P[..., 0])


def baselines(ntr, n):
    XT, AT, PT, ST = load("train", ntr); YT = along(PT.numpy(), ST).reshape(-1, 5); sT = YT[:, 4] - YT[:, 3]; dT = np.repeat(ST["door"], 2); out = {}
    ap = lambda A, S: np.where(S["axis"][:, None] == 1, A[:, :, 2, 1], A[:, :, 2, 0]).reshape(-1) * MOVE
    names = ["frame 0", "frame 1", "frame 2", "frame 3", "approach action", "door"]; VT = np.c_[YT[:, :4], ap(AT.numpy(), ST), dT]
    img = lambda X, A: torch.cat([X[:, :, :4].flatten(0, 1).float().mean(2).flatten(1).sub(128).div(64), 5 * A.flatten(0, 1).flatten(1)], 1)
    GT = img(XT, AT); g2 = GT.square().sum(1); pos = lambda P, A: np.c_[P.numpy().reshape(-1, 5, 2)[:, :4].reshape(-1, 8) / 10, 3 * A.numpy().reshape(-1, 8)]
    ET = torch.tensor(pos(PT, AT)).float()
    for sp in ("A", "B", "C"):
        X, A, P, S = load(sp, n); Y = along(P.numpy(), S).reshape(-1, 5); true = Y[:, 4]; hit = lambda q: round(100 * float((abs(q - true) <= 3).mean()), 1); o = {}
        d = Y[:, 1] - Y[:, 0]; o["no wind"] = hit(Y[:, 3]); o["repeat the seen push"] = hit(Y[:, 3] + d); o["copy frame 0"] = hit(Y[:, 0])
        o["right direction, strength 18 (largest in training)"] = hit(Y[:, 3] - 18 * np.sign(d))
        o["best constant strength, tuned on the test"] = max(hit(Y[:, 3] - c * np.sign(d)) for c in np.arange(6, 34, 0.1))
        x = Y[:, 1] - np.repeat(S["door"], 2); lo, hi = (23, 31) if sp == "C" else (9, 15)
        o["without frame 0: push from distance to door, limits tuned on the test"] = hit(Y[:, 3] - np.sign(x) * np.clip(abs(x), lo, hi))
        q = img(X, A); n1 = torch.cat([(g2 - 2 * b @ GT.T).argmin(1) for b in q.split(64)]).numpy(); n2 = torch.cdist(torch.tensor(pos(P, A)).float(), ET).argmin(1).numpy()
        o["nearest training example by image"] = hit(Y[:, 3] + sT[n1]); o["nearest training example by exact positions"] = hit(Y[:, 3] + sT[n2])
        V = np.c_[Y[:, :4], ap(A.numpy(), S), np.repeat(S["door"], 2)]; o["linear formulas"] = {}
        for k in range(1, 7):
            for c in map(list, itertools.combinations(range(6), k)):
                if {0, 1} <= set(c) and (3 in c or {2, 4} <= set(c)): continue            # has everything needed: a legitimate solution
                f = lambda Z: np.c_[Z[:, c], np.ones(len(Z))]; w = np.linalg.lstsq(f(VT), YT[:, 4], rcond=None)[0]; o["linear formulas"][" + ".join(names[i] for i in c)] = hit(f(V) @ w)
        o["linear formulas"] = dict(sorted(o["linear formulas"].items(), key=lambda x: -x[1])[:3])
        o["the rule, given all needed frames"] = hit(Y[:, 3] - d); out[sp] = o; print("##", sp); [print("  ", k, v) for k, v in o.items()]
    seen = {tuple(x) for x in YT.round(1)}; print("training trajectories repeated in the test:", sum(tuple(x) in seen for sp in "ABC" for x in along(*[make(sp, n)[k] for k in (0, 2)]).reshape(-1, 5).round(1)))
    return out


# ---------- models ----------
class Net(nn.Module):
    """Frame encoder + predictor. Trained with the LeWM loss (MSE on features + SIGReg, no EMA, no stop-gradient), but the network is my own and smaller."""
    def __init__(s):
        super().__init__(); c = lambda i, o, k: nn.Sequential(nn.Conv2d(i, o, 3, k, 1), nn.GroupNorm(8, o), nn.GELU())
        enc = lambda: nn.Sequential(c(3, 32, 2), c(32, 64, 2), c(64, 128, 2), c(128, 64, 1), nn.Flatten(), nn.Linear(64 * 49, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, D))
        s.enc, s.diff = enc(), enc(); s.inp, s.act, s.pos = nn.Linear(D, 256), nn.Sequential(nn.Linear(2, 128), nn.GELU(), nn.Linear(128, 256)), nn.Parameter(torch.zeros(4, 256))
        s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(256, 4, 768, 0.0, "gelu", batch_first=True, norm_first=True), 4, enable_nested_tensor=False)
        s.out = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 512), nn.GELU(), nn.Linear(512, D)); s.head = nn.Linear(D, 2)
        s.inv = nn.Linear(D, 2, bias=False); s.pair = nn.Sequential(nn.Linear(2 * D, 512), nn.GELU(), nn.Linear(512, D))

    def encode(s, x): return s.enc(x.flatten(0, -4).float().div(127.5).sub(1)).reshape(*x.shape[:-3], D)
    def predict(s, z, a):
        """Frame 3 from frames 0-2 and frame 4 from frames 0-3 (the mask blocks looking ahead): [B, 2, D]."""
        m = torch.triu(torch.full((4, 4), float("-inf"), device=z.device), 1); return z[:, 2:4] + s.out(s.tr(s.inp(z[:, :4]) + s.act(a) + s.pos, mask=m)[:, 2:])


def sigreg(z, m=1024):
    """Epps-Pulley test on random projections, as in LeWM."""
    u = F.normalize(torch.randn(z.shape[-1], m, device=z.device), dim=0); t = torch.linspace(0, 3, 17, device=z.device); w = torch.exp(-t**2 / 2); h = (z @ u)[..., None] * t
    return (torch.trapezoid(((h.cos().mean(0) - w) ** 2 + h.sin().mean(0) ** 2) * w, t, dim=-1) * len(z)).mean()


def train(kind, seed, data, steps, log, devs, bs=256, lr=1e-3, cap=2100):
    """direct: told the ball position in frames 3 and 4 (control). jepa: only predicts features of frames 3 and 4 (moves 0-1 and 1-2 can't be predicted). jepa+action: also guesses the approach action linearly from the feature change between frames 2 and 3.
    jepa+diff: also describes the difference of neighbouring frames (simplified idea from MotionJEPA)."""
    X, A, P, _ = data; torch.manual_seed(seed); net = Net().to(DEV); g = torch.Generator().manual_seed(seed); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1, i / steps)))); X, A, P = X.flatten(0, 1), A.flatten(0, 1), P.flatten(0, 1); t0 = time.time()
    for i in range(steps):
        k = torch.randint(len(X), (bs,), generator=g); x, a, p = X[k.to(X.device)].to(DEV), A[k].to(DEV), P[k].to(DEV); z = net.encode(x); q = net.predict(z, a); L = {}
        if kind == "direct": L["position"] = (net.head(q) - (p[:, 3:] - C) / 50).square().mean()
        else:
            L["prediction"] = (q - z[:, 3:]).square().mean(); L["sigreg"] = 0.1 * torch.stack([sigreg(z[:, j]) for j in range(5)]).mean()
            if kind == "jepa+action": L["action"] = (net.inv(z[:, 3] - z[:, 2]) - a[:, 2]).square().mean()
            if kind == "jepa+diff":
                d = net.diff((x[:, 1:].float() - x[:, :-1].float()).div(127.5).flatten(0, 1)).reshape(-1, 4, D)
                L["diff"] = (net.pair(torch.cat([z[:, :-1], z[:, 1:]], -1)) - d).square().mean() + 0.1 * torch.stack([sigreg(d[:, j]) for j in range(4)]).mean()
        loss = sum(L.values()); opt.zero_grad(); loss.backward(); gn = nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if not torch.isfinite(gn): raise TimeoutError(f"non-finite gradient at step {i}")
        if time.time() - t0 > cap: raise TimeoutError(f"time limit at step {i}")
        if (i + 1) % log == 0: print(f"  {kind} {seed} step {i+1}: " + ", ".join(f"{k} {v.item():.4f}" for k, v in L.items()), {k: show(evaluate(net, kind, v, 24)) for k, v in devs.items()}, f"{time.time()-t0:.0f} s", flush=True); net.train()
    return net.eval()


@torch.no_grad()
def locate(net, S, V, step=4, chunk=256):
    """Turns features into a position: draw the ball at every grid point of the scene, take the one with the closest features. V [n, m, D] -> [n, m, 2]."""
    g = torch.arange(BORDER + 7, SIZE - BORDER - 6, step, dtype=torch.float32, device=DEV); G2 = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2); out = []
    r = torch.arange(-step, step + 1, dtype=torch.float32, device=DEV); L2 = torch.stack(torch.meshgrid(r, r, indexing="xy"), -1).reshape(-1, 2)
    for i, v in enumerate(V.to(DEV)):
        b, col = backs(S, slice(i, i + 1)); small = F.avg_pool2d(b, 4).round().byte(); near = lambda p, v: (torch.cat([net.encode(paint1(b, col, q, small)) for q in p.split(chunk)])[None] - v[:, None]).square().sum(-1).argmin(1)
        out.append(torch.stack([(x + L2)[near(x + L2, u[None])[0]] for x, u in zip(G2[near(G2, v)], v)]))
    return torch.stack(out)


@torch.no_grad()
def evaluate(net, kind, data, n):
    net.eval(); X, A, P, S = data; X, A, P = X[:n], A[:n].to(DEV), P[:n]; n = len(X); r = {}
    z = torch.cat([net.encode(x.to(DEV)) for x in X.split(64)]); q = net.predict(z.flatten(0, 1), A.flatten(0, 1))[:, 1].reshape(n, 2, D)
    if kind == "direct": v = (net.head(q) * 50 + C).cpu()
    else:
        t = z[:, :, 4]; r["choice"] = 100 * ((q - t).square().sum(-1) < (q - t.flip(1)).square().sum(-1)).float().mean().item()
        L = locate(net, S, torch.cat([q, t], 1)).cpu(); v = L[:, :2]; r["real frame 4"] = 100 * ((L[:, 2:] - P[:, :, 4]).norm(dim=-1) <= 3).float().mean().item()
    return {**r, **score(v.numpy(), P.numpy(), {k: x[:n] for k, x in S.items()})}


def score(v, P, S):
    """v [n, 2, 2] - answers. "sensitivity": how much the guessed strength grows when the true one grows by 1 (with intercept; constant gives 0, correct gives 1)."""
    e = np.linalg.norm(v - P[:, :, 4], axis=-1); f = lambda Q: np.where(S["axis"][:, None] == 1, Q[..., 1], Q[..., 0]); y = f(v); h = (y[:, 1] - y[:, 0]) / 2
    Y = along(P, S); ok = np.abs(Y[:, :, [1, 4]] - S["door"][:, None, None]).max(-1) <= 32; hit = e <= 3
    lo, hi = np.percentile([hit[k].mean() for k in np.random.default_rng(0).integers(0, len(hit), (1000, len(hit)))], [2.5, 97.5])
    return {"hits": 100 * hit.mean(), "interval": [100 * lo, 100 * hi], "median px": np.median(e), "sensitivity": np.polyfit(S["t"], h, 1)[0], "guessed/true strength": h.mean() / S["t"].mean(),
            "hits, familiar positions": 100 * hit[ok].mean() if ok.any() else None, "hits, new positions": 100 * hit[~ok].mean() if (~ok).any() else None}


def show(r): return {k: show(v) if isinstance(v, dict) else [round(float(x), 1) for x in v] if isinstance(v, list) else round(float(v), 2) if v is not None else None for k, v in r.items()}


# ---------- run ----------
# First a short trial of both extra losses (3000 steps, dev only). The code then picks the one with more hits on dev (ties: smaller median). The trial never sees the test sets A / B / C.
TRY = ["jepa+action", "jepa+diff"]
plan = lambda best: [("direct", 0, False), (best, 1, False), (best, 2, False), (best, 3, False), ("jepa", 0, False), ("direct", 1, False), ("jepa", 0, True)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--baselines", action="store_true"); ap.add_argument("--out", default="wind_runs"); a = ap.parse_args()
    if a.baselines: json.dump(baselines(16384, 256), open("baselines.json", "w"), ensure_ascii=False, indent=1); raise SystemExit
    steps, ntr, nte = (10, 64, 2) if a.quick else (8000, 16384, 256); out = a.out + ("_quick" if a.quick else ""); os.makedirs(out, exist_ok=True)
    print("torch", torch.__version__, "|", torch.cuda.get_device_name(0) if DEV == "cuda" else "CPU (in Colab switch on a T4)", flush=True)
    if DEV == "cpu" and not a.quick: raise SystemExit("This takes hours without a GPU. Runtime -> Change runtime type -> T4 GPU.")
    res, cache = {}, {}
    tr = lambda plain: {s: load(s, ntr if s == "train" else nte, plain) for s in ("train", "dev", "devC", "A", "B", "C")}
    def data(plain):
        if plain not in cache:
            cache.clear(); cache[plain] = tr(plain)
            if DEV == "cuda": x = cache[plain]["train"]; cache[plain]["train"] = (x[0].to(DEV), *x[1:])
        return cache[plain]
    f = f"{out}/trial.json"; probe = json.load(open(f)) if os.path.exists(f) else {}
    for kind in TRY:
        if kind in probe: continue
        try: T = data(False); st = steps if a.quick else 3000; print("== trial", kind, flush=True); probe[kind] = evaluate(train(kind, 100, T["train"], st, st, {}), kind, T["dev"], nte)
        except TimeoutError as e: probe[kind] = {"failed": str(e), "hits": -1, "median px": 999}
        json.dump(probe, open(f, "w"), ensure_ascii=False, default=float); print("trial", kind, probe[kind] if "failed" in probe[kind] else show(probe[kind]), flush=True)
    best = max(TRY, key=lambda k: (probe[k]["hits"], -probe[k]["median px"])); print("picked:", best, flush=True)
    for kind, seed, plain in ([(k, 0, False) for k in ("direct", "jepa", *TRY)] if a.quick else plan(best)):
        name = f"{kind}{'+same scene' if plain else ''}-{seed}"; f, w = f"{out}/{name}.json", f"{out}/{name}.pt"
        if os.path.exists(f): res[name] = json.load(open(f)); print(name, "already done", flush=True); continue
        T = data(plain); print("==", name, flush=True); t1 = time.time()
        try:
            if os.path.exists(w): net = Net().to(DEV); net.load_state_dict(torch.load(w, map_location=DEV)); net.eval()
            else: net = train(kind, seed, T["train"], steps, steps if a.quick else steps // 5, {s: T[s] for s in ("dev", "devC")}); torch.save(net.state_dict(), w)
            res[name] = {s: evaluate(net, kind, T[s], nte) for s in ("A", "B", "C")}; res[name]["min"] = (time.time() - t1) / 60; json.dump(res[name], open(f, "w"), ensure_ascii=False, default=float)
        except TimeoutError as e: res[name] = {"failed": str(e)}
        print(name, show(res[name]) if "failed" not in res[name] else res[name], flush=True)
    print("\n===== RESULTS ====="); print("trial", json.dumps({k: v if "failed" in v else show(v) for k, v in probe.items()}, ensure_ascii=False), "| picked:", best); [print(k, json.dumps(v if "failed" in v else show(v), ensure_ascii=False)) for k, v in res.items()]; print("===== END =====")
