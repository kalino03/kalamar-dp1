# Využitie neurónových sietí pre optimalizáciu parametrov rádiovej linky – DP1

Zdrojové kódy k Diplomovému projektu 1 (Bc. Jakub Kalamár, FEI STU, ÚMIKT, vedúci doc. Ing. Tomáš Páleník, PhD.).
Všetky výpočty bežali na klastri Devana (Výpočtové stredisko SAV) ako dávkové úlohy SLURM.

| Priečinok | Kapitola DP1 | Obsah |
|---|---|---|
| `PRIPRAVA_PROSTREDIA.md` | 4.1 | príprava Python prostredia a stiahnutie modelov |
| `simulacia/` | 3 | referenčná simulácia OFDM linky v Rayleighovom kanáli na GPU |
| `skalovanie/` | 4.2 | benchmark inferencie 70B modelu na 2 a 4 GPU, doladenie QLoRA na 1, 2 a 4 GPU |
| `llm_testy/` | 5.1 | test prostredia, odborné otázky a generovanie kódu lokálnymi modelmi |
| `agent/` | 5.2, 5.3, príloha B | agent s nástrojom `ber`, verzia 1 a 2 |
| `lora/` | 5.4 | trénovacie dáta, doladenie QLoRA a vyhodnotenie na 50 úlohách |
| `rag/` | 6 | prevod dokumentov, index FAISS a vyhľadávanie (RAG) |

## Spustenie (príklady)

```bash
sbatch simulacia/run_ofdm.sh                       # vytvorí ber_results.csv
sbatch agent/run_agent_v2.sh qwen2.5-32b           # agent verzie 2
sbatch lora/run_eval.sh qwen2.5-32b agent.py qwen2.5-32b-cmp
```

Agent potrebuje súbor `ber_results.csv` zo simulácie. Modely sa sťahujú zvlášť (pozri `PRIPRAVA_PROSTREDIA.md`) a do repozitára sa nedávajú.

## Použitie umelej inteligencie

Väčšinu skriptov vygeneroval jazykový model Claude (Anthropic) podľa zadania autora; autor ich spúšťal, ladil a overoval na klastri Devana. Podrobnosti sú v časti Deklarácia k využitiu umelej inteligencie v správe DP1.
