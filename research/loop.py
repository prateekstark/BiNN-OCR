"""Autoresearch loop for the recognizer, W1A1 (the W1A8 search is in results_w1a8.tsv). Resumable: finished (name, seed) pairs are skipped.
Waits while another project's training loop is alive or the GPU is hot. Files PAUSE and STOP control it."""
import csv, glob, itertools, os, statistics as S, subprocess, sys, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
TGO, TMAX = 75, 94
MIXERS = ["conv", "attn", "linattn", "retnet", "bdh", "moe"]
LATENT = ["adam", "adamw", "sgd", "muon", "lion", "bop", "bop2", "bayes", "ivon"]
TRIALS = ["lr=2e-3 lrL=3e-3", "lr=2e-3 lrL=1e-2", "lr=2e-3 lrL=3e-2"]      # 1-bit: latent rate
TRIAL_HI = "lr=2e-3 lrL=1e-1"                                             # added when the last trial wins
TRIALS_FP = ["lr=1e-3", "lr=3e-3", "lr=8e-3"]                              # fp, int8: one rate
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def rows():
    return list(csv.DictReader(open("results.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE)) if os.path.exists("results.tsv") else []
def get(name, seed=0):
    r = [x for x in rows() if x["name"] == name and int(x["seed"]) == seed]
    return None if not r else (float(r[-1]["val_cer"]) if r[-1]["val_cer"] != "CRASH" else 9.0)
def temp(): return int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout)
def other():
    for p in glob.glob("/proc/[0-9]*"):
        try: a, c = open(p + "/cmdline").read().split("\0"), os.readlink(p + "/cwd")
        except OSError: continue
        if c.endswith(("/forward-forward", "/retnet-optim")) and any(os.path.basename(x) in ("loop.py", "train.py", "q.sh", "bp.py") for x in a):
            # A loop.py held by its PAUSE file is idle; its running train.py still counts.
            if not (any(os.path.basename(x) == "loop.py" for x in a) and os.path.exists(c + "/PAUSE")): return c
    return None
def gate():
    said = None
    while True:
        if os.path.exists("STOP"): log("STOP file"); sys.exit()
        o = other(); why = f"waiting for {o}" if o else "PAUSE file" if os.path.exists("PAUSE") else f"GPU over {TGO} C" if temp() > TGO else None
        if not why: return
        if why != said: log(why); said = why
        time.sleep(20)


def run(name, conf, note, seed=0, steps=2000):
    if get(name, seed) is not None: return get(name, seed)
    gate(); os.makedirs("runs", exist_ok=True); t = time.time(); lf = f"runs/{name}-s{seed}.log"
    with open(lf, "w") as f:
        p = subprocess.Popen([sys.executable, "-W", "ignore", "train.py", "--name", name, "--seed", str(seed), "--steps", str(steps), "--note", note, "--set", *conf.split()], stdout=f, stderr=subprocess.STDOUT)
        hot, why = 0, ""
        while p.poll() is None:
            time.sleep(5); hot = hot + 1 if temp() > TMAX else 0
            if hot >= 6 or os.path.exists("STOP"): why = "hot" if hot >= 6 else "STOP"; p.terminate(); p.wait()
    if why == "STOP": sys.exit()
    if get(name, seed) is None:
        msg = why or open(lf).read().strip().split("\n")[-1][:100].replace("\t", " ")
        new = not os.path.exists("results.tsv")
        from_cols = "name seed steps val_cer en hi bn ta macs_M bytes D train_loss sec vram_mb set note".split()
        with open("results.tsv", "a") as f:
            if new: f.write("\t".join(from_cols) + "\n")
            f.write("\t".join([name, str(seed), str(steps), "CRASH"] + ["-"] * 10 + [conf, msg]) + "\n")
    log(name, f"s{seed}", get(name, seed), f"{time.time() - t:.0f}s"); return get(name, seed)


def best(prefix, confs, note, **k):
    """Run all trials, return (score, name, conf). If the highest latent rate wins, also try TRIAL_HI."""
    def go(i, c): return run(f"{prefix}_{i}", c, note, **k), f"{prefix}_{i}", c
    res = [go(i, c) for i, c in enumerate(confs)]
    if min(res)[0] < 9 and min(res) == res[-1] and confs[-1].endswith(TRIALS[-1]):
        res.append(go(len(confs), confs[-1].removesuffix(TRIALS[-1]) + TRIAL_HI))
    if min(res)[0] < 9 and min(res) == res[-1]: log("EDGE", prefix, "best rate is still the highest tried")
    return min(res)


def main():
    log("phase 1: architectures, Adam + STE, 3 latent rates each")
    arch = sorted(best(f"a_{m}", [f"mixer={m} opt=adam {t}" for t in TRIALS], "architecture") + (m,) for m in MIXERS)
    for r in arch: log("ARCH", r)
    log("phase 2: noise floor, best architecture, seeds 1-4")
    floor = [arch[0][0]] + [run(arch[0][1], arch[0][2], "noise floor", seed=s) for s in range(1, 5)]
    sd = S.stdev(floor); log("NOISE", f"mean {S.mean(floor):.4f} sd {sd:.4f}")
    top = [a[3] for a in arch[:2]]
    log("phase 3: optimizers and references on", top)
    res = {}
    for m in top:
        for o in LATENT[1:]: res[m, o] = best(f"o_{m}_{o}", [f"mixer={m} opt={o} {t}" for t in TRIALS], "optimizer")
        res[m, "adam"] = [a for a in arch if a[3] == m][0][:3]
        D = next(x["D"] for x in rows() if x["name"] == res[m, "adam"][1])
        best(f"ref_{m}_int8", [f"mixer={m} w=int8 {t}" for t in TRIALS_FP], "INT8 at equal measured cost")
        best(f"ref_{m}_fp", [f"mixer={m} w=fp D={D} {t}" for t in TRIALS_FP], "float at equal width, no cost cap")
        best(f"ref_{m}_w1a8", [f"mixer={m} opt=adam abits=8 {t}" for t in TRIALS], "W1A8 at equal measured cost")
    rank = sorted(LATENT, key=lambda o: min(res[m, o][0] for m in top)); log("OPT RANK", rank)
    log("phase 4: top 2 architectures x top 3 optimizers, 3x steps, 3 seeds")
    for m, o, s in itertools.product(top, rank[:3], range(3)): run(f"c_{m}_{o}", res[m, o][2], "confirm 3x", seed=s, steps=6000)
    log("phase 5: interaction check on the third architecture")
    m = arch[2][3]
    for o in dict.fromkeys([min(("bayes", "ivon"), key=rank.index), "muon"]): best(f"o_{m}_{o}", [f"mixer={m} opt={o} {t}" for t in TRIALS], "interaction")
    log("done")


main()
