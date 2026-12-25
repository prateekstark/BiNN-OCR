"""Adds letters to a recognizer checkpoint: European Latin letters and common signs. The new outputs start as copies of the base letter
(é from e) with a lower bias, so that the widened model reads like the old one until it is trained.

    python research/widen_alphabet.py research/full/v15rl/best.pt wide.pt
"""
import sys, unicodedata

LETTERS = "äöüß" "àâæçéèêëîïôœùûüÿ" "áéíñóúü" "ãõ" "ìò" "ąćęłńóśźż" "čďěňřšťůýž" "ľĺŕ" "őű" "ăâîșț" "ğışİ" "åø" "đ"
SIGNS = "§¶°©®™«»‹›„¡¿¼¾²³µ·¢¥‰№□☐☑☒■●○▪"
BASE = {"ß": "B", "æ": "a", "œ": "o", "ø": "o", "ł": "l", "đ": "d", "ı": "i", "§": "S", "°": "o", "©": "o", "®": "o", "²": "2", "³": "3", "µ": "u", "¡": "!", "¿": "?", "¢": "c", "¥": "Y",
        "«": "<", "»": ">", "‹": "<", "›": ">", "„": ",", "·": ".", "●": "•", "○": "o", "■": "•", "▪": "•", "¼": "1", "¾": "3"}


def new_chars(have):
    out = []
    for c in LETTERS + "".join(c.upper() for c in LETTERS if len(c.upper()) == 1) + SIGNS:
        c = unicodedata.normalize("NFC", c)
        if c not in have and c not in out: out.append(c)
    return out


def widen(k, seed=0):
    import torch
    chars, net = list(k["chars"]), k["net"]
    add, (w, b) = new_chars(set(chars)), (net["head.weight"], net["head.bias"])
    g = torch.Generator().manual_seed(seed)
    rows, bias = [], []
    for c in add:
        low = c.lower() if len(c.lower()) == 1 else c
        base = BASE.get(low, unicodedata.normalize("NFD", c)[0])
        if c != low and base.isalpha(): base = base.upper()
        i = chars.index(base) + 1 if base in chars else None
        rows.append((w[i] if i else w.mean(0)) + torch.randn(w.shape[1], generator=g) * w.std() * 0.05)
        bias.append((b[i] if i else b.mean()) - 3.0)
    net["head.weight"], net["head.bias"] = torch.cat([w, torch.stack(rows)]), torch.cat([b, torch.stack(bias)])
    k["chars"] = chars + add
    for x in ("opts", "opt", "step", "seen", "best", "run"): k.pop(x, None)
    return k, add


if __name__ == "__main__":
    import torch
    k, add = widen(torch.load(sys.argv[1], map_location="cpu", weights_only=False))
    torch.save(k, sys.argv[2])
    print(len(add), "new letters:", "".join(add), "| now", len(k["chars"]))
