"""Every assigned code point below U+3000, plus random mark sequences, with Python's NFC as the oracle."""
import random, sys, unicodedata as u
rng = random.Random(0)
cps = [c for c in range(0x20, 0x3000) if u.category(chr(c)) not in ("Cn", "Cs", "Cc")]
hot = [c for c in cps if u.combining(chr(c)) or u.decomposition(chr(c)) or 0x900 <= c < 0xE00]
rows = [chr(c) for c in cps] + ["".join(chr(rng.choice(hot)) for _ in range(rng.randint(2, 6))) for _ in range(200000)]
with open(sys.argv[1], "w") as f:
    for s in rows:
        # skip results that leave the table range (compositions at or above U+3000 do not occur here)
        f.write(f"{s}\t{u.normalize('NFC', s)}\n")
