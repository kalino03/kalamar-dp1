"""Testovacia sada 50 úloh pre agenta s hodnotami, ktoré sa v trénovacích dátach LoRA nevyskytujú:
SNR s polovicami (napr. 27.5 dB), nové cieľové BER a nepárne množiny SNR.

Spustenie:  python gen_eval_tasks.py      -> eval_tasks.jsonl
"""
import os, json, random

BASE = os.path.expanduser("~/kalamar")
src = open(os.path.join(BASE, "agent.py"), encoding="utf8").read()
ns = {}
exec(src[:src.index("import torch")], ns)
tool_ber, TABLE = ns["tool_ber"], ns["TABLE"]
MODS = ["QPSK", "16-QAM", "64-QAM"]
TARGETS = ["3e-2", "3e-3", "7e-4", "3e-4"]            # v trénovaní nie sú (tam 1e-2 ... 1e-4 bez týchto)
LO, HI = TABLE["QPSK"][0][0], TABLE["QPSK"][-1][0]

def ber(m, s):
    return float(tool_ber(m, s).split("=")[1])

def far(v, t):
    return abs(v - t) / t >= 0.05                    # žiadne hraničné prípady

rng = random.Random(2026)
tasks = []
# úloha A: 12 x QPSK, 12 x 16-QAM, 12 x 64-QAM, 4 x NONE
for want in ["QPSK"] * 12 + ["16-QAM"] * 12 + ["64-QAM"] * 12 + ["NONE"] * 4:
    for _ in range(100000):
        snr = rng.randint(int(max(LO, 10)), int(HI) - 1) + 0.5
        t = rng.choice(TARGETS); tv = float(t)
        v = {m: ber(m, snr) for m in MODS}
        if not all(far(x, tv) for x in v.values()):
            continue
        ok = [m for m in MODS if v[m] <= tv]
        if (ok[-1] if ok else "NONE") == want and (snr, t) not in [(x["snr"], x["target"]) for x in tasks]:
            tasks.append({"task": f"The average SNR is {snr:g} dB and the target BER is {t}. "
                                  "Which modulation gives the highest data rate while meeting the target?",
                          "expected": want, "snr": snr, "target": t})
            break
    else:
        print("Nenašla sa úloha s odpoveďou", want)
# úloha B: 10 x najnižšie SNR z nepárnej množiny
while sum("lowest" in x["task"] for x in tasks) < 10:
    m = rng.choice(MODS); t = rng.choice(TARGETS); tv = float(t)
    start = rng.randrange(int(LO) + 1, int(HI) - 6, 2)
    snrs = list(range(start, start + 8, 2))
    v = {s: ber(m, s) for s in snrs}
    below = [s for s in snrs if v[s] < tv]
    if not below or not all(far(x, tv) for x in v.values()) or (below[0] == snrs[0] and rng.random() > 0.3):
        continue
    tasks.append({"task": f"What is the lowest SNR from the set {', '.join(map(str, snrs[:-1]))}, {snrs[-1]} dB "
                          f"at which {m} reaches a BER below {t}?", "expected": str(below[0]), "snr": None, "target": t})

rng.shuffle(tasks)
with open(os.path.join(BASE, "eval_tasks.jsonl"), "w", encoding="utf8") as f:
    for x in tasks:
        f.write(json.dumps({"task": x["task"], "expected": x["expected"]}) + "\n")
from collections import Counter
print(f"{len(tasks)} úloh -> eval_tasks.jsonl, odpovede: {dict(Counter(x['expected'] for x in tasks if 'lowest' not in x['task']))}, "
      f"úloh s najnižším SNR: {sum('lowest' in x['task'] for x in tasks)}")
