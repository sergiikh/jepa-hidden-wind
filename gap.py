"""The gap test: a JEPA trained on weak and very strong wind, tested on the wind in between. One file, same game as wind.py.

Frame 0: the ball is next to a door. Frame 1: it went through and was pushed along the wall by +t. Frame 2: it was placed elsewhere in the same room (no action).
Frame 3: it moved to the door (known action). Frame 4 is the question: it went back through and was pushed by -t. t can only be read exactly from frames 0 and 1.
Training sets: "weak" 6-18 px; "ends" 6-18 and 36-48 px; "all" 6-48 px (upper bound). Test: A 6-18, M 20-34 (never seen by "ends"), S 36-48.
Only the wind strength differs between the training sets: scenes, doors, positions and actions are the same.
The write-up counts frames from 1, the code counts from 0.

python gap.py --baselines   simple baselines and shortcuts, no training
python gap.py --quick       checks that the script runs end to end (CPU, a few minutes)
python gap.py               full run (needs a GPU, about 23 minutes per JEPA on a Colab T4, 9 models)
"""
import argparse, json, math, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SIZE, BORDER, C, R, DOOR, PX = 224, 14, 112, 7.0, 18, 56
MOVE = 35.0                                   # largest approach move per axis, px
D = 192

# ---------- game ----------
ALL = np.arange(83, 142)                      # strength 48 + offset 14 from the door must keep the ball on the board
OLD = ALL[(ALL // 8) % 3 != 1]
WEAK, MID, STRONG = (6, 18), (20, 34), (36, 48)
TRAIN = {"weak": [WEAK], "ends": [WEAK, STRONG], "all": [(6, 48)]}
SPLITS = {**{k: (v, 301) for k, v in TRAIN.items()}, **{f"dev {k}": (v, 302) for k, v in TRAIN.items()}, "devM": ([MID], 303),     # dev and devM are only printed during training, nothing is chosen with them
          "A": ([WEAK], 401), "M": ([MID], 402), "S": ([STRONG], 403)}                                                       # final test, each model scored once


def make(split, n):
    """Returns positions P [n, 2, 5, 2] (x, y), actions A [n, 2, 4, 2] and scenes S."""
    ranges, seed = SPLITS[split]; r = np.random.default_rng(seed); u = lambda a, b: r.uniform(a, b, n)
    axis, side, door, t = r.integers(0, 2, n), r.choice([-1, 1], n), r.choice(OLD, n), u(0, 1)
    w = np.array([b - a for a, b in ranges], float); j = np.minimum((t[:, None] >= np.cumsum(w / w.sum())).sum(1), len(w) - 1)     # uniform over all ranges
    t = np.array([a for a, _ in ranges])[j] + t * w.sum() - np.r_[0, np.cumsum(w)][j]
    y0, y3 = door + u(-14, 14), door + u(-14, 14); back, along = u(0, MOVE), u(-MOVE, MOVE)
    col = r.integers(0, 256, (n, 3)); col[np.arange(n), r.integers(0, 3, n)] = r.integers(0, 90, n)
    S = {"axis": axis, "door": door, "thick": r.integers(7, 12, n), "bg": r.integers(200, 256, (n, 3)), "wall": r.integers(0, 60, (n, 3)), "col": col, "side": side, "t": t}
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
def load(split, n, first=None):
    """Renders the split; with first, only its first games."""
    P, A, S = make(split, n); n = first or n; P, A, S = P[:n], A[:n], {k: v[:n] for k, v in S.items()}; out = []
    for i in range(0, n, 64):
        b, col = backs(S, slice(i, i + 64)); out.append(paint(b, col, torch.tensor(P[i:i + 64], device=DEV).flatten(1, 2)).reshape(-1, 2, 5, 3, PX, PX).cpu())
    return torch.cat(out), torch.tensor(A), torch.tensor(P), S


# ---------- simple baselines ----------
def along(P, S):
    """Coordinate along the wall [n, 2, 5]."""
    return np.where(S["axis"][:, None, None] == 1, P[..., 1], P[..., 0])


def baselines(ntr, n):
    """Answer = frame 3 minus the guessed strength. Same scores as for the models."""
    out = {}; T = {k: make(k, ntr) for k in TRAIN}; E = {k: make(k, n) for k in "AMS"}
    pos = lambda P, A: torch.tensor(np.c_[P.reshape(-1, 5, 2)[:, :4].reshape(-1, 8) / 10, 3 * A.reshape(-1, 8)]).float()
    for tr, (PT, AT, ST) in T.items():
        YT = along(PT, ST).reshape(-1, 5); dT, xT = YT[:, 1] - YT[:, 0], YT[:, 1] - np.repeat(ST["door"], 2); ET = pos(PT, AT)
        for sp, (P, A, S) in E.items():
            Y = along(P, S).reshape(-1, 5); d, x = Y[:, 1] - Y[:, 0], Y[:, 1] - np.repeat(S["door"], 2); o = {}
            def put(name, force):
                v = P[:, :, 3].copy(); k = np.where(S["axis"] == 1, 1, 0)[:, None]; near = P[:, :, 4].copy()            # across the wall the answer is known, only the position along it is asked
                np.put_along_axis(near, k[..., None].repeat(2, 1), (np.take_along_axis(v, k[..., None].repeat(2, 1), 2)[..., 0] - force.reshape(-1, 2))[..., None], 2); q = score(near, P, S); o[name] = [q["hits"], q["sensitivity"], q["hits, familiar positions"]]
            ends = np.array([e for r in TRAIN[tr] for e in r], float); c = np.abs(d); inside = np.any([(c >= a) & (c <= b) for a, b in TRAIN[tr]], 0)
            put("the rule", d); put("nearest strength seen in training", np.sign(d) * np.where(inside, c, ends[np.abs(c[:, None] - ends).argmin(1)]))
            put("constant strength 27", 27 * np.sign(d)); put("nearest training example by exact positions", dT[torch.cat([torch.cdist(q, ET).argmin(1) for q in pos(P, A).split(256)]).numpy()])
            near = np.abs(x[:, None] - xT[None]).argpartition(200, 1)[:, :200]; put("without frame 0: mean of the 200 nearest by distance to the door", dT[near].mean(1)); put("without frame 0: median of the same", np.median(dT[near], 1))
            put("without frame 0: strength = distance to the door", x); put("without frame 0: same, limits tuned on the test", np.sign(x) * np.clip(np.abs(x), *[(w[0] + 3, w[1] - 3) for w in ({"A": WEAK, "M": MID, "S": STRONG}[sp],)][0]))
            out[f"{tr} -> {sp}"] = {k: [round(float(v), 2) if v is not None else None for v in q] for k, q in o.items()}; print("##", tr, "->", sp, "(hits, sensitivity, hits at familiar positions)"); [print("  ", k, v) for k, v in out[f"{tr} -> {sp}"].items()]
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
        s.pair = nn.Sequential(nn.Linear(2 * D, 512), nn.GELU(), nn.Linear(512, D))

    def encode(s, x): return s.enc(x.flatten(0, -4).float().div(127.5).sub(1)).reshape(*x.shape[:-3], D)
    def predict(s, z, a):
        """Frame 3 from frames 0-2 and frame 4 from frames 0-3 (the mask blocks looking ahead): [B, 2, D]."""
        m = torch.triu(torch.full((4, 4), float("-inf"), device=z.device), 1); return z[:, 2:4] + s.out(s.tr(s.inp(z[:, :4]) + s.act(a) + s.pos, mask=m)[:, 2:])


def sigreg(z, m=1024):
    """Epps-Pulley test on random projections, as in LeWM."""
    u = F.normalize(torch.randn(z.shape[-1], m, device=z.device), dim=0); t = torch.linspace(0, 3, 17, device=z.device); w = torch.exp(-t**2 / 2); h = (z @ u)[..., None] * t
    return (torch.trapezoid(((h.cos().mean(0) - w) ** 2 + h.sin().mean(0) ** 2) * w, t, dim=-1) * len(z)).mean()


def train(kind, seed, data, steps, log, devs, bs=256, lr=1e-3, cap=2100, init=None, new=None, share=0.25):
    """direct: told the ball position in frames 3 and 4 (control). jepa: only predicts features of frames 3 and 4 (moves 0-1 and 1-2 can't be predicted).
    jepa+diff: also describes the difference of neighbouring frames (simplified idea from MotionJEPA).
    init and new are used only by examples.py: start from saved weights, fill a share of every batch with a few new games (X, A, P)."""
    X, A, P, _ = data; torch.manual_seed(seed); net = Net().to(DEV); g = torch.Generator().manual_seed(seed)
    if init is not None: net.load_state_dict(init)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(1, i / steps)))); X, A, P = X.flatten(0, 1), A.flatten(0, 1), P.flatten(0, 1); t0 = time.time()
    for i in range(steps):
        k = torch.randint(len(X), (bs,), generator=g); x, a, p = X[k.to(X.device)].to(DEV), A[k].to(DEV), P[k].to(DEV)
        if new is not None: m = int(bs * share); q = torch.randint(len(new[0]), (m,), generator=g); x[:m], a[:m], p[:m] = new[0][q.to(DEV)], new[1][q].to(DEV), new[2][q].to(DEV)
        z = net.encode(x); q = net.predict(z, a); L = {}
        if kind == "direct": L["position"] = (net.head(q) - (p[:, 3:] - C) / 50).square().mean()
        else:
            L["prediction"] = (q - z[:, 3:]).square().mean(); L["sigreg"] = 0.1 * torch.stack([sigreg(z[:, j]) for j in range(5)]).mean()
            if kind == "jepa+diff":
                d = net.diff((x[:, 1:].float() - x[:, :-1].float()).div(127.5).flatten(0, 1)).reshape(-1, 4, D)
                L["diff"] = (net.pair(torch.cat([z[:, :-1], z[:, 1:]], -1)) - d).square().mean() + 0.1 * torch.stack([sigreg(d[:, j]) for j in range(4)]).mean()
        loss = sum(L.values()); opt.zero_grad(); loss.backward(); gn = nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if not torch.isfinite(gn): raise TimeoutError(f"non-finite gradient at step {i}")
        if time.time() - t0 > cap: raise TimeoutError(f"time limit at step {i}")
        if (i + 1) % log == 0: print(f"  {kind} {seed} step {i+1}: " + ", ".join(f"{k} {v.item():.4f}" for k, v in L.items()), {k: {m: x for m, x in show(evaluate(net, kind, v, 24)).items() if m in ("hits", "sensitivity", "real frame 4")} for k, v in devs.items()}, f"{time.time()-t0:.0f} s", flush=True); net.train()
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
    t = S["t"]; core = (t >= 24) & (t <= 30); g = np.arange(6, 48, 2); cur = [[a + 1, np.median(h[m]), *np.percentile(h[m], [10, 90])] for a in g if (m := (t >= a) & (t < a + 2)).any()]
    part = lambda a, b: 100 * hit[m].mean() if (m := (t >= a) & (t < b)).any() else None
    return {"hits": 100 * hit.mean(), "hits 20-24": part(20, 24), "hits 30-34": part(30, 34), "hits 24-30": 100 * hit[core].mean() if core.any() else None, "hits 24-30, familiar positions": 100 * hit[ok & core[:, None]].mean() if (ok & core[:, None]).any() else None, "curve [strength, median guess, 10%, 90%]": cur, "interval": [100 * lo, 100 * hi], "median px": np.median(e), "sensitivity": np.polyfit(S["t"], h, 1)[0], "guessed/true strength": h.mean() / S["t"].mean(),
            "hits, familiar positions": 100 * hit[ok].mean() if ok.any() else None, "hits, new positions": 100 * hit[~ok].mean() if (~ok).any() else None}


def show(r): return {k: show(v) if isinstance(v, dict) else [[round(float(y), 1) for y in x] if isinstance(x, list) else round(float(x), 1) for x in v] if isinstance(v, list) else round(float(v), 2) if v is not None else None for k, v in r.items()}


# ---------- run ----------
J = "jepa+diff"
PLAN = [(J, "ends", 1), (J, "weak", 1), (J, "ends", 2), (J, "weak", 2), (J, "all", 1), ("direct", "ends", 0), (J, "ends", 3), (J, "weak", 3), ("direct", "weak", 0)]     # most important first: the session may be cut off


def verdict(res):
    """The reading rules, written before the training."""
    base = lambda r, need: "failed" not in r and min(r[s].get("real frame 4", 100) for s in need + "M") >= 90 and all(r[s]["hits"] >= 80 and 0.85 <= r[s]["sensitivity"] <= 1.15 for s in need)
    W, N = ([res[f"{J}, {c}-{i}"] for i in (1, 2, 3) if f"{J}, {c}-{i}" in res] for c in ("ends", "weak")); W, N = [r for r in W if base(r, "AS")], [r for r in N if base(r, "A")]
    if len(W) < 2 or len(N) < 2: return f"NOT JUDGED: familiar strengths learned by {len(W)} 'ends' and {len(N)} 'weak' (2 of each needed)"
    top = res.get(f"{J}, all-1", {}).get("M", {}).get("hits"); note = "upper bound 'all' not run" if top is None else f"upper bound 'all' {top:.1f}" + ("" if top >= 80 else ": WARNING, the task is too hard for the network, a failure cannot be blamed on the gap")
    old = float(np.median([r["M"]["hits"] for r in N])); gain = [r["M"]["hits"] - old for r in W]; full = sum(r["M"]["hits"] >= 65 and 0.75 <= r["M"]["sensitivity"] <= 1.5 and g >= 20 for r, g in zip(W, gain))
    return f"{'FILLS THE GAP' if full >= 2 else 'DID NOT HELP' if np.median(gain) < 10 else 'PARTLY'}: gain on medium wind {[round(g, 1) for g in gain]} points over the median of 'weak' {old:.1f}; all conditions met by {full}; {note}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--baselines", action="store_true"); ap.add_argument("--out", default="gap_runs"); a = ap.parse_args()
    if a.baselines: json.dump(baselines(16384, 256), open("gap_baselines.json", "w"), ensure_ascii=False, indent=1); raise SystemExit
    steps, ntr, nte = (10, 64, 2) if a.quick else (8000, 16384, 256); out = a.out + ("_quick" if a.quick else ""); os.makedirs(out, exist_ok=True)
    print("torch", torch.__version__, "|", torch.cuda.get_device_name(0) if DEV == "cuda" else "CPU (in Colab switch on a T4)", flush=True)
    if DEV == "cpu" and not a.quick: raise SystemExit("This takes hours without a GPU. Runtime -> Change runtime type -> T4 GPU.")
    res, cache, t0 = {}, {}, time.time(); exam = {s: load(s, nte) for s in "AMS"}; devM = load("devM", nte); dump = lambda r: json.dumps(r if "failed" in r else show(r), ensure_ascii=False)
    def data(c):
        if c not in cache:
            cache.clear(); torch.cuda.empty_cache(); x = load(c, ntr); cache[c] = {"train": (x[0].to(DEV), *x[1:]), "dev": load(f"dev {c}", nte)}
        return cache[c]
    for kind, c, seed in PLAN:
        name = f"{kind}, {c}-{seed}"; f, w = f"{out}/{name}.json", f"{out}/{name}.pt"
        if os.path.exists(f): res[name] = json.load(open(f)); print(name, "already done", flush=True); continue
        T = data(c); print(f"== {name} ({len(res) + 1} of {len(PLAN)}, {(time.time() - t0) / 60:.0f} min so far)", flush=True); t1 = time.time()
        try:
            if os.path.exists(w): net = Net().to(DEV); net.load_state_dict(torch.load(w, map_location=DEV)); net.eval()
            else: net = train(kind, seed, T["train"], steps, steps if a.quick else steps // 4, {"dev": T["dev"], "devM": devM}); torch.save(net.state_dict(), w)
            res[name] = {s: evaluate(net, kind, exam[s], nte) for s in "AMS"}; res[name]["min"] = (time.time() - t1) / 60; json.dump(res[name], open(f, "w"), ensure_ascii=False, default=float)
        except TimeoutError as e: res[name] = {"failed": str(e)}
        print("DONE", name, dump(res[name]), flush=True)
    print("\n===== RESULTS ====="); [print(k, dump(v)) for k, v in res.items()]; print("VERDICT BY THE RULES:", verdict(res)); print("===== END =====")
