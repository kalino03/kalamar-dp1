"""Rozdelí PDF z ~/kalamar/rag/docs do K zoznamov s približne rovnakým počtom strán.
Spustenie:  python rozdel.py 4     ->  zoznam_0.txt ... zoznam_3.txt (v aktuálnom priečinku)
"""
import glob, os, sys
import pypdfium2 as pdfium

K = int(sys.argv[1]) if len(sys.argv) > 1 else 4
subory = sorted(f for f in glob.glob(os.path.expanduser("~/kalamar/rag/docs/**/*"), recursive=True)
                if f.lower().endswith(".pdf"))     # .pdf aj .PDF
info = []
for f in subory:
    try:
        info.append((len(pdfium.PdfDocument(f)), f))
    except Exception as e:
        print("CHYBA", f, e)
info.sort(reverse=True)                       # najväčšie dokumenty rozdeliť ako prvé
kosiky = [[0, []] for _ in range(K)]
for n, f in info:
    k = min(kosiky, key=lambda x: x[0])       # dokument dostane GPU s najmenej stranami
    k[0] += n
    k[1].append(f)
for i, (strany, zoznam) in enumerate(kosiky):
    with open(f"zoznam_{i}.txt", "w") as z:
        z.write("\n".join(zoznam) + "\n")
    print(f"GPU {i}: {len(zoznam)} dokumentov, {strany} strán")
print(f"Spolu {len(info)} dokumentov, {sum(n for n, _ in info)} strán")
