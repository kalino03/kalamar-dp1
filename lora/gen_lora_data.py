"""Generátor trénovacích dát pre LoRA – agent verzie 1 (nástroj vracia iba hodnotu BER).
Inštrukcie, nástroj aj formát úloh sa preberajú priamo z agent.py, aby dáta presne sedeli s agentom.
Testovacie úlohy z agent.py sa do trénovacích dát nedostanú.

Spustenie:  python gen_lora_data.py              -> lora_data/train.jsonl, lora_data/val.jsonl
            python gen_lora_data.py lora_data_ds -> iný priečinok (napr. pre DeepSeek)
Každá odpoveď asistenta má aj pole "think" (krátka úvaha) – šablóny Qwen ho ignorujú, pre DeepSeek-R1 sa
vkladá do bloku <think> ... </think>.
"""
import os, json, random

BASE = os.path.expanduser("~/kalamar")
src = open(os.path.join(BASE, "agent.py"), encoding="utf8").read()
ns = {"__file__": "agent.py"}
exec(src[:src.index("import torch")], ns)            # iba časť bez modelu: TABLE, tool_ber, INSTRUCTIONS, TASKS
INSTRUCTIONS, tool_ber, TABLE = ns["INSTRUCTIONS"], ns["tool_ber"], ns["TABLE"]

MODS = [("QPSK", 2), ("16-QAM", 4), ("64-QAM", 6)]
TARGETS = ["1e-2", "5e-3", "2e-3", "1e-3", "5e-4", "2e-4", "1e-4"]
TEST_A = {(30, "1e-3"), (36, "1e-3"), (40, "1e-3"), (20, "1e-2")}      # testovacie úlohy 1–4
TEST_B = ("16-QAM", (30, 32, 34, 36), "1e-3")                           # testovacia úloha 5
LO, HI = int(TABLE["QPSK"][0][0]), int(TABLE["QPSK"][-1][0])

def ber(mod, snr):
    """Hodnota BER presne tak, ako ju vráti nástroj (zaokrúhlená na 3 platné číslice)."""
    return float(tool_ber(mod, snr).split("=")[1])

def call(mod, snr):
    return 'TOOL: {"name": "ber", "args": {"modulation": "%s", "snr_db": %d}}' % (mod, snr)

def task_a(rng):
    """Ktorá modulácia dá najvyššiu rýchlosť pri danom SNR a cieli?
    Správna odpoveď sa losuje rovnomerne (QPSK/16-QAM/64-QAM, ojedinele NONE), aby model nemal preferenciu."""
    want = rng.choices(["QPSK", "16-QAM", "64-QAM", "NONE"], weights=[3, 3, 3, 1])[0]
    while True:
        snr, t = rng.randint(max(LO, 10), HI), rng.choice(TARGETS)
        if (snr, t) in TEST_A:
            continue
        tv = float(t)
        vals = {m: ber(m, snr) for m, _ in MODS}
        if any(abs(v - tv) / tv < 0.02 for v in vals.values()):   # príliš tesne pri cieli -> preskočiť
            continue
        okm = [m for m, _ in MODS if vals[m] <= tv]
        if (okm[-1] if okm else "NONE") == want:
            break
    task = (f"The average SNR is {snr} dB and the target BER is {t}. "
            "Which modulation gives the highest data rate while meeting the target?")
    calls = "\n".join(call(m, snr) for m, _ in MODS)
    results = "TOOL RESULTS:\n" + "\n".join(tool_ber(m, snr) for m, _ in MODS)
    ok = [m for m, _ in MODS if vals[m] <= tv]
    bad = [m for m, _ in MODS if vals[m] > tv]
    T = f"{tv:.2e}"
    cmp = "\n".join(f"{m}: {vals[m]:.2e} <= {T}, meets the target" if vals[m] <= tv else
                    f"{m}: {vals[m]:.2e} > {T}, does not meet the target" for m, _ in MODS)
    if ok:
        best = ok[-1]
        final = (f"FINAL: {best} | {best} is the highest-rate modulation whose BER "
                 f"({vals[best]:.2e}) does not exceed the target {T}.")
    else:
        final = f"FINAL: NONE | All modulations exceed the target {T} at this SNR."
    final = cmp + "\n" + final
    return task, calls, results, final, (
        f"The SNR is {snr} dB and the target BER is {t}. I must not guess BER values, so I will ask the tool "
        f"for QPSK, 16-QAM and 64-QAM at {snr} dB.",
        f"I have the measured BER values. I will compare each of them with the target {T} and choose the "
        "highest-rate modulation that does not exceed it.")

def task_b(rng):
    """Najnižšie SNR z množiny, pri ktorom modulácia dosiahne BER pod cieľom."""
    while True:
        mod = rng.choice([m for m, _ in MODS])
        t = rng.choice(TARGETS)
        start = rng.randrange(LO, HI - 6 + 1, 2)
        snrs = tuple(range(start, start + 8, 2))
        if (mod, snrs, t) == TEST_B:
            continue
        tv = float(t)
        vals = {s: ber(mod, s) for s in snrs}
        if any(abs(v - tv) / tv < 0.02 for v in vals.values()):
            continue
        below = [s for s in snrs if vals[s] < tv]
        if below and (below[0] != snrs[0] or rng.random() < 0.25):   # väčšinou nie hneď prvé SNR
            break
    task = (f"What is the lowest SNR from the set {', '.join(map(str, snrs[:-1]))}, {snrs[-1]} dB "
            f"at which {mod} reaches a BER below {t}?")
    calls = "\n".join(call(mod, s) for s in snrs)
    results = "TOOL RESULTS:\n" + "\n".join(tool_ber(mod, s) for s in snrs)
    s0 = below[0]
    T = f"{tv:.2e}"
    cmp = "\n".join(f"{s} dB: {vals[s]:.2e} < {T}, below the target" if vals[s] < tv else
                    f"{s} dB: {vals[s]:.2e} >= {T}, not below the target" for s in snrs)
    final = cmp + f"\nFINAL: {s0} dB | {s0} dB is the lowest SNR at which {mod} has a BER ({vals[s0]:.2e}) below {T}."
    return task, calls, results, final, (
        f"I need the BER of {mod} at each SNR in the set and must not guess, so I will ask the tool for all of them.",
        f"I have the measured BER values. I will compare each of them with the target {T} and take the lowest "
        "SNR where the BER is below it.")

def conversation(rng):
    task, calls, results, final, (th1, th2) = (task_b if rng.random() < 0.2 else task_a)(rng)
    return {"messages": [
        {"role": "user", "content": INSTRUCTIONS + task},
        {"role": "assistant", "content": calls, "think": th1},
        {"role": "user", "content": results},
        {"role": "assistant", "content": final, "think": th2}]}

if __name__ == "__main__":
    rng = random.Random(42)
    import sys
    out = os.path.join(BASE, sys.argv[1] if len(sys.argv) > 1 else "lora_data"); os.makedirs(out, exist_ok=True)
    for name, n in (("train", 800), ("val", 100)):
        with open(os.path.join(out, f"{name}.jsonl"), "w", encoding="utf8") as f:
            for _ in range(n):
                f.write(json.dumps(conversation(rng), ensure_ascii=False) + "\n")
        print(f"{name}: {n} konverzácií -> {out}/{name}.jsonl")
    ex = conversation(random.Random(1))
    print("\nUkážka:\n" + ex["messages"][0]["content"].split("Task: ")[-1])
    for m in ex["messages"][1:]:
        print(f"--- {m['role']} ---\n{m['content']}")
