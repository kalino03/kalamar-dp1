"""Rozdelenie Markdownu z Markeru na úseky, embeddingy (BGE-M3) a index FAISS.
Spustenie:  python build_index.py
Vstup:  ~/kalamar/rag/md/**/*.md       Výstup: ~/kalamar/rag/index.faiss, chunks.json
"""
import os, re, glob, json
import numpy as np

BASE = os.path.expanduser("~/kalamar/rag")
MAX_SLOV, PREKRYV = 350, 1          # max. dĺžka úseku v slovách (~500 tokenov), prekryv v odsekoch
SMETIE = ["Authorized licensed use limited to", "Personal use is permitted", "See https://www.ieee.org"]
# nadpisy sekcií, ktoré do indexu nedávame (zoznam literatúry)
VYNECHAT = re.compile(r"references|bibliography|literat[uú]r|zoznam použit", re.I)

def vycisti(text):
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)                 # odkazy na obrázky
    # odkazy Markeru na strany: [\[3\]. H](#page-15-0)owever -> [3]. However
    text = re.sub(r"\[((?:\\.|[^\]\\])*)\]\(#page-[^)]*\)", r"\1", text)
    text = text.replace("\\[", "[").replace("\\]", "]")
    # horné a dolné indexy z HTML: c<sup>1</sup> -> c^1, k<sub>max</sub> -> k_max
    text = re.sub(r"<sup>(.*?)</sup>", r"^\1", text)
    text = re.sub(r"<sub>(.*?)</sub>", r"_\1", text)
    text = re.sub(r"</?span[^>]*>", "", text)                          # kotvy <span id="page-..">
    riadky = [r for r in text.splitlines() if not any(s in r for s in SMETIE)]
    return "\n".join(riadky)

def useky_z_dokumentu(nazov, text):
    """Delí podľa nadpisov, odseky balí do úsekov do MAX_SLOV slov s prekryvom 1 odseku.
    Číslo strany sleduje podľa oddeľovačov Markeru (--paginate_output: riadok '{N}------').
    Sekcie so zoznamom literatúry preskakuje."""
    useky, nadpis, strana, buf, preskoc = [], "", 1, [], False
    def uloz():
        if buf and not preskoc:
            t = "\n\n".join(p for _, p in buf).strip()
            if len(t.split()) > 20:
                useky.append({"text": t, "zdroj": f"{nazov}, {nadpis or 'úvod'}, s. {buf[0][0]}"})
    for blok in re.split(r"\n\s*\n", text):
        b = blok.strip()
        m = re.match(r"^\{(\d+)\}-{5,}", b)
        if m:
            strana = int(m.group(1)) + 1                              # Marker čísluje od 0
            continue
        if not b:
            continue
        if b.startswith("#"):                                         # nový nadpis = nový úsek
            uloz(); buf = []
            nadpis = b.lstrip("#").strip().strip("*")[:80]
            preskoc = bool(VYNECHAT.search(nadpis))
            continue
        if sum(len(p.split()) for _, p in buf) + len(b.split()) > MAX_SLOV and buf:
            uloz()
            buf = buf[-PREKRYV:] if sum(len(p.split()) for _, p in buf[-PREKRYV:]) < MAX_SLOV // 3 else []
        buf.append((strana, b))
    uloz()
    return useky

if __name__ == "__main__":
    useky = []
    for f in sorted(glob.glob(os.path.join(BASE, "md", "**", "*.md"), recursive=True)):
        nazov = os.path.splitext(os.path.basename(f))[0]
        u = useky_z_dokumentu(nazov, vycisti(open(f, encoding="utf8").read()))
        print(f"{nazov}: {len(u)} úsekov")
        useky += u
    print(f"Spolu {len(useky)} úsekov")

    import faiss
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(os.path.expanduser("~/kalamar/models/bge-m3"), device="cuda")
    vek = model.encode([u["text"] for u in useky], normalize_embeddings=True,
                       batch_size=16, show_progress_bar=True)
    index = faiss.IndexFlatIP(vek.shape[1])                           # kosínusová podobnosť
    index.add(np.asarray(vek, dtype="float32"))
    faiss.write_index(index, os.path.join(BASE, "index.faiss"))
    json.dump(useky, open(os.path.join(BASE, "chunks.json"), "w", encoding="utf8"), ensure_ascii=False)
    print("Uložené: index.faiss, chunks.json")
