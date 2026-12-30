"""How many examples of stronger wind does a trained model need, and which ones? Uses the game, the network and the scoring from gap.py.

The base JEPA knows only weak wind (6-18 px, 8000 steps). A copy of it is trained for 1500 more steps: a quarter of every batch is N new games with stronger wind, repeated, the rest is weak wind.
count: N = 10 ... 1000 games spread over 20-34 px, plus N = 0 and N = 16384 as controls.
which: 300 games, "spread" 20-34, "upper half" 27-34, "edge" 30-34 or "beyond" 36-48 px. Within a repeat all four have the same scenes, positions and actions, only the wind strength differs.
Test: A 6-18, M 20-34 (the main one), S 36-48.

python examples.py count | which              full run on a GPU: 23 minutes for the base (shared by both), then 5 minutes per model
python examples.py count | which --quick      checks that the script runs end to end (CPU, a few minutes)
python examples.py count | which --baselines  simple baselines, no training
"""
import argparse, json, os, time
import numpy as np
import torch
import gap
from gap import DEV, J, MID, STRONG, Net, along, evaluate, load, make, show, train

ARMS = {"spread": MID, "upper half": (27, 34), "edge": (30, 34), "beyond": STRONG}
gap.SPLITS.update({f"{k} {i}": ([v], 500 + i) for k, v in ARMS.items() for i in (1, 2, 3)})
NS, MANY = (10, 30, 100, 300, 1000), 16384
PLANS = {"count": [("spread", MANY, 1)] + [("spread", n, 1) for n in NS] + [("spread", 0, 1)] + [("spread", n, i) for i in (2, 3) for n in NS[::-1]],
         "which": [(k, 300, i) for i in (1, 2, 3) for k in ("edge", "spread")] + [(k, 300, i) for i in (1, 2, 3) for k in ("upper half", "beyond")]}
title = lambda arm, n, i: f"{arm}, N={n}, repeat {i}"


def few(arm, rep, n):
    """n separate games: only one of each +t / -t pair, because real data has no mirrored pairs. Larger sets contain the smaller ones."""
    m = max(n, 1024); X, A, P, _ = load(f"{arm} {rep}", m, n); k = torch.arange(n); j = torch.randint(2, (m,), generator=torch.Generator().manual_seed(rep))[:n]; return X[k, j].to(DEV), A[k, j], P[k, j]


# ---------- simple baselines, given exact ball positions ----------
def baselines(what):
    flat = lambda D: (D[0].reshape(-1, 5, 2), D[1].reshape(-1, 4, 2), along(D[0], D[2]).reshape(-1, 5), np.repeat(D[2]["door"], 2)); out = {}
    p, a, y, door = flat(make("M", 256)); d, u = y[:, 1] - y[:, 0], y[:, 1] - door; hit = lambda f: 100 * (abs((y[:, 3] - f) - y[:, 4]) <= 3).mean()
    if what == "which":
        c = np.abs(d)
        for k, (lo, hi) in ARMS.items(): out[k] = {"nearest strength seen": hit(np.sign(d) * np.where((c <= 18) | ((c >= lo) & (c <= hi)), c, np.where(c > hi, hi, np.where(c - 18 < lo - c, 18, lo)))), "always the middle of the new range": hit(np.sign(d) * (lo + hi) / 2)}
    else:
        pos = lambda P, A: torch.tensor(np.c_[P[:, :4].reshape(-1, 8) / 10, 3 * A.reshape(-1, 8)]).float(); W = flat(make("weak", 16384))
        for n in (0, *NS):
            r = {}
            for i in (1, 2, 3):
                F = flat(make(f"spread {i}", 1024)); k = 2 * np.arange(n) + torch.randint(2, (1024,), generator=torch.Generator().manual_seed(i))[:n].numpy(); P, A, Y, D = (np.r_[w, f[k]] for w, f in zip(W, F)); T = pos(P, A); push = Y[:, 1] - Y[:, 0]
                r.setdefault("nearest training example", []).append(hit(push[np.concatenate([torch.cdist(q, T).argmin(1).numpy() for q in pos(p, a).split(128)])]))
                if n: near = np.abs(np.abs(u)[:, None] - np.abs(Y[-n:, 1] - D[-n:])[None]).argsort(1)[:, :max(1, n // 20)]; r.setdefault("without frame 0, from the new games only", []).append(hit(np.sign(u) * np.abs(push[-n:])[near].mean(1)))
            out[f"N={n}"] = {k: np.median(v) for k, v in r.items()}
    return {k: {m: round(float(x), 1) for m, x in v.items()} for k, v in out.items()}


# ---------- reading rules, written before each run ----------
def passed(r, h): return "failed" not in r and r["M"]["hits"] >= h and 0.75 <= r["M"]["sensitivity"] <= 1.5 and r["M"]["real frame 4"] >= 90 and r["A"]["hits"] >= 90


def verdict(what, res):
    R = {(k, n): {i: r for i in (1, 2, 3) if (r := res.get(title(k, n, i))) and "failed" not in r} for k, n, _ in PLANS[what]}
    if what == "count":
        top = list(R["spread", MANY].values())
        if not top or not passed(top[0], 80): return f"NOT JUDGED: {MANY} games did not reach 80%, so the extra training itself is too short"
        if any(len(R["spread", n]) < 2 for n in NS): return "NOT JUDGED: at least 2 runs needed for every N"
        def first(h):
            if not passed(top[0], h): return f"not judged, {MANY} games did not get there either"
            good = [sum(passed(r, h) for r in R["spread", n].values()) >= 2 for n in NS]; return next((str(n) for i, n in enumerate(NS) if all(good[i:])), "even 1000 is not enough")
        return f"ENOUGH for 80%: {first(80)}; for 90%: {first(90)}"
    out, base = [], R["spread", 300]
    for k in ("edge", "upper half", "beyond"):
        r = R[k, 300]; dif = lambda key: [None if None in (r[i]["M"][key], base[i]["M"][key]) else round(float(r[i]["M"][key] - base[i]["M"][key]), 1) for i in r if i in base]; d = dif("hits")
        out.append(f"{k}: {'NOT JUDGED, fewer than 3 pairs' if len(d) < 3 else 'BETTER than spread' if min(d) > 0 and np.median(d) >= 8 else 'WORSE than spread' if max(d) < 0 and np.median(d) <= -8 else 'NO CLEAR DIFFERENCE'}, paired difference {d}; 20-24 {dif('hits 20-24')}, 24-30 {dif('hits 24-30')}, 30-34 {dif('hits 30-34')}")
    for k in ("edge", "upper half"): q = [passed(r, 90) for r in R[k, 300].values()]; out.append(f"300 games '{k}' reach 90%: {'YES' if sum(q) >= 2 else 'NO' if q.count(False) >= 2 else 'not judged'}")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=PLANS); ap.add_argument("--quick", action="store_true"); ap.add_argument("--baselines", action="store_true"); ap.add_argument("--out", default="examples_runs"); a = ap.parse_args()
    if a.baselines: print(json.dumps(baselines(a.what), indent=1)); raise SystemExit
    steps, tune, ntr, nte = (10, 4, 64, 2) if a.quick else (8000, 1500, 16384, 256); out = a.out + ("_quick" if a.quick else ""); os.makedirs(out, exist_ok=True)
    print("torch", torch.__version__, "|", torch.cuda.get_device_name(0) if DEV == "cuda" else "CPU (in Colab switch on a T4)", flush=True)
    if DEV == "cpu" and not a.quick: raise SystemExit("This takes hours without a GPU. Runtime -> Change runtime type -> T4 GPU.")
    res, t0, plan = {}, time.time(), PLANS[a.what]; exam = {s: load(s, nte) for s in "AMS"}; dump = lambda r: json.dumps(r if "failed" in r else show(r))
    x = load("weak", ntr); T = (x[0].to(DEV), *x[1:]); w = f"{out}/base.pt"
    def run(name, get):
        f = f"{out}/{name}.json"
        if os.path.exists(f): res[name] = json.load(open(f)); print(name, "already done", flush=True); return
        try: net = get(); res[name] = {s: evaluate(net, J, exam[s], nte) for s in "AMS"}; json.dump(res[name], open(f, "w"), default=float)
        except TimeoutError as e: res[name] = {"failed": str(e)}
        print(f"DONE ({len(res)} of {len(plan) + 1}, {(time.time() - t0) / 60:.0f} min so far)", name, dump(res[name]), flush=True)
    if not os.path.exists(w): net = train(J, 1, T, steps, steps if a.quick else steps // 4, {"dev": load("dev weak", nte), "devM": load("devM", nte)}); torch.save(net.state_dict(), w)
    base = torch.load(w, map_location=DEV); net = Net().to(DEV); net.load_state_dict(base); run("base, weak only", lambda: net.eval())
    for arm, n, rep in plan:
        run(title(arm, n, rep), lambda: train(J, 10 * rep, T, tune, 10**9, {}, init=base, new=few(arm, rep, min(n, 8) if a.quick else n) if n else None))
        if n == MANY and not a.quick and not passed(res[title(arm, n, rep)], 80): print("STOP: even with 16384 games the extra training did not reach 80%, so it is too short. Skipping the rest.", flush=True); break
    print("\n===== RESULTS ====="); [print(k, dump(v)) for k, v in res.items()]; print("VERDICT BY THE RULES:\n" + verdict(a.what, res)); print("===== END =====")
