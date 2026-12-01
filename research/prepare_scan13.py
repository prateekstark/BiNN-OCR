"""Build a scan-hardened, symbol-complete 13-language training dataset (train13_v2) for the ~850 KB D=256 RetNet.

Key improvements over train13:
  1. Adds real-world book/exam/financial symbols previously stripped by make_pages.py:
     &, %, $, @, #, =, +, /, *, _, Rs., (a)-(d), 1.-9., years (2024-25), percentages (8.5%), acronyms (RBI, GDP, CPI).
  2. Includes italic, bold, varied letter-spacing, tight/loose crops, and neighbouring-line bleed (from prepare_v2).
  3. Preserves strict TEST_FONTS and frozen test bucket (hash < 64) isolation.

Usage:
  /usr/bin/python3 research/prepare_scan13.py
"""
import os, random, sys, time
import numpy as np
from PIL import Image

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R + "/research")
sys.path.insert(0, R + "/data/gen")
import prepare as P
import prepare_v2 as P2
from prepare_13lang import LANGS13, TRAIN_FONTS13, VAL_FONTS13
from fontlist import TEST_FONTS

D = R + "/research/data"

# Real-world document/book/exam/financial templates that teach &, %, $, (a)-(d), numbers, acronyms
DOC_TEMPLATES = [
    "(a) {a} & {b} only",
    "(b) {a}, {b} & {c} only",
    "(c) Both {a} & {b}",
    "(d) Neither {a} nor {b}",
    "(a) {a} only",
    "(d) All of the above",
    "(d) None of the above",
    "{n}. Consider the following statements regarding {w1} & {w2}:",
    "{n}. Which of the following statements are true for {w1} ({acr})?",
    "Select the correct answer using the code given below:",
    "1. {w1} increases by {pct}% in {yr} (Rs. {num} crore)",
    "2. {w2} & {w3} account for {pct}% of {acr} ({yr})",
    "Revenue: ${num}M | EBIT: {pct}% | Growth: +{pct2}% ({yr})",
    "{acr} Act {yr1}, Sec. {n}: {w1} & {w2} = {num}",
    "Email: user{n}@example.com | Phone: +91-{ph}",
    "Rate of growth of real {acr} in {yr} was {pct}% vs {pct2}%",
]
WORDS = [
    "Monetary Policy", "Gross Domestic Product", "Inflation", "Reserve Bank of India",
    "Capital Formation", "Fiscal Deficit", "Exchange Rate", "Commercial Banks",
    "Foreign Direct Investment", "Money Multiplier", "Open Market Operations",
    "Treasury Bills", "Statutory Liquidity Ratio", "Cash Reserve Ratio",
    "Consumer Price Index", "Wholesale Price Index", "Balance of Payments",
    "Financial Stability", "Public Sector", "Marginal Standing Facility",
]
ACRS = ["GDP", "GNP", "RBI", "CPI", "WPI", "SLR", "CRR", "FDI", "OMO", "LAF", "MSF", "NBFC", "SEBI", "MPC", "NPA", "CAR"]


def synth_doc_line(rng: random.Random) -> str:
    tpl = rng.choice(DOC_TEMPLATES)
    return tpl.format(
        a=rng.randint(1, 3), b=rng.randint(2, 4), c=rng.randint(3, 4),
        n=rng.randint(1, 250), w1=rng.choice(WORDS), w2=rng.choice(WORDS), w3=rng.choice(WORDS),
        acr=rng.choice(ACRS), pct=f"{rng.uniform(0.5, 99.5):.1f}", pct2=f"{rng.uniform(0.5, 40.0):.1f}",
        yr=f"{rng.randint(2011, 2025)}-{rng.randint(12, 26):02d}", yr1=rng.randint(1934, 2026),
        num=f"{rng.randint(10, 99999):,}", ph=rng.randint(7000000000, 9999999999),
    )


def build_train_v2(n_en=10000, n_indic=3500):
    off, texts, langs = [0], [], []
    bin_path = f"{D}/train13_v2.bin"
    t0 = time.time()
    with open(bin_path + ".tmp", "wb") as fbin:
        for li, lang in enumerate(LANGS13):
            rng = random.Random(f"scan13/{lang}")
            S = P.pool(lang, 96, 256)
            if len(S) < 20:
                S = P.pool(lang, 64, 256)
            fam = []
            for f in TRAIN_FONTS13[lang]:
                assert f not in TEST_FONTS[lang], f"leak: {f}"
                c = P.any_face_chars(f)
                ok = [s for s in S if set(s) - {"\u200c", "\u200d"} <= c]
                if len(ok) >= 5:
                    fam.append((f, ok, c))
            assert fam, f"no fonts for {lang}"
            target = n_en if lang == "en" else n_indic
            got, tries = 0, 0
            while got < target and tries < target * 12:
                tries += 1
                f, ok, c = rng.choice(fam)
                if lang == "en" and rng.random() < 0.45:
                    s = synth_doc_line(rng)
                    if not (set(s) <= c):
                        continue
                else:
                    s = rng.choice(ok)
                other = rng.choice(ok)
                # 65% varied P2 style (italic, spacing, neighbour line), 35% clean P1
                arr = P2.render(rng, s, f, other) if rng.random() < 0.65 else P.render(rng, s, f)
                if arr is None:
                    continue
                fbin.write(arr.T.tobytes())
                off.append(off[-1] + arr.shape[1])
                texts.append(s)
                langs.append(li)
                got += 1
            print(f"  [train13_v2] {lang}: {got} lines ({len(fam)} fonts) {time.time()-t0:.1f}s", flush=True)
    os.replace(bin_path + ".tmp", bin_path)
    np.savez(f"{D}/train13_v2.npz", off=np.array(off, np.int64),
             text=np.array(texts, dtype=object), lang=np.array(langs, np.int32),
             langs=np.array(LANGS13, dtype=object))
    print(f"Saved train13_v2: {len(texts)} lines, {off[-1]} cols ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    build_train_v2()
