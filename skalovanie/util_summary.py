# Zhrnutie využitia GPU zo záznamu nvidia-smi dmon (súbor util_<job>.txt).
#
# Pre každé GPU vypíše priemerné využitie výpočtových jednotiek (SM) počas behu
# a koľko GPU je v priemere efektívne vyťažených (súčet využitia / 100 %).
# Do priemeru sa berú len sekundy, keď pracovalo aspoň jedno GPU.
#
# Spustenie:  python util_summary.py util_123456.txt
import sys
from collections import defaultdict

rows = defaultdict(dict)                 # čas -> {gpu: sm %}
for line in open(sys.argv[1]):
    if line.startswith("#") or not line.strip():
        continue
    p = line.split()                     # formát nvidia-smi dmon -o T: čas gpu sm mem ...
    try:
        t, gpu, sm = p[0], int(p[1]), p[2]
    except (ValueError, IndexError):
        continue
    rows[t][gpu] = 0 if sm == "-" else int(sm)

gpus = sorted({g for r in rows.values() for g in r})
active = [r for r in rows.values() if any(v > 0 for v in r.values())]
if not active:
    sys.exit("Žiadne aktívne vzorky.")

print(f"Vzoriek s aktivitou: {len(active)} s")
for g in gpus:
    vals = [r.get(g, 0) for r in active]
    print(f"  GPU {g}: priemerné využitie SM {sum(vals) / len(vals):5.1f} %")
# Vzorka je priemer za 1 s, preto pri postupnej práci kariet (pipeline) vyzerajú „aktívne“ všetky.
# Lepšie meradlo je súčet využitia: 4 karty po 25 % = výkon jednej plne vyťaženej karty.
eff = [sum(r.values()) / 100 for r in active]
print(f"Efektívne vyťažené GPU (súčet SM / 100 %): {sum(eff) / len(eff):.2f} z {len(gpus)}")
