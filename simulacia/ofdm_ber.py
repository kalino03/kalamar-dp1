# Výstupy: ber_results.csv (používa ho agent), ber_ofdm_rayleigh.png.

"""
OFDM linka vo viaccestnom Rayleighovom kanáli – BER pre QPSK, 16-QAM, 64-QAM.
Simulácia beží na GPU (PyTorch) a porovnáva sa s teoretickou krivkou.

Reťazec: bity -> Gray QAM -> IFFT -> cyklický prefix -> viaccestný kanál
         (L odbočiek, exponenciálny PDP, blokový únik) -> AWGN
         -> odstránenie CP -> FFT -> ZF ekvalizácia (ideálny odhad kanála) -> demodulácia
"""
import math, time, csv
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)

# ---- parametre ----
N, CP, L = 1024, 16, 8              # subnosné, dĺžka CP, počet odbočiek kanála (CP >= L-1)
SNR_DB = list(range(0, 46, 2))      # SNR na symbol (Es/N0) v dB
MODS = {"QPSK": 4, "16-QAM": 16, "64-QAM": 64}
BATCH = 500                         # počet OFDM symbolov naraz
MIN_ERR, MAX_BITS = 1000, 5e7       # zastavenie: dosť chýb alebo max. počet bitov

pdp = torch.exp(-torch.arange(L, device=dev) / 2.0)
pdp = pdp / pdp.sum()               # normovaný výkon kanála = 1

def gray_to_idx(g, k):
    i = g.clone()
    for s in range(1, k):
        i ^= g >> s
    return i

def modulate(bits, k):
    m = 2 ** k
    w = 2 ** torch.arange(k - 1, -1, -1, device=dev)
    iI = gray_to_idx((bits[..., :k] * w).sum(-1), k)
    iQ = gray_to_idx((bits[..., k:] * w).sum(-1), k)
    nrm = math.sqrt(2 * (m * m - 1) / 3)              # priemerná energia symbolu = 1
    return torch.complex((2 * iI - (m - 1)).float(), (2 * iQ - (m - 1)).float()) / nrm

def demodulate(x, k):
    m = 2 ** k
    nrm = math.sqrt(2 * (m * m - 1) / 3)
    sh = torch.arange(k - 1, -1, -1, device=dev)
    out = []
    for c in (x.real * nrm, x.imag * nrm):
        i = torch.clamp(torch.round((c + (m - 1)) / 2), 0, m - 1).long()
        g = i ^ (i >> 1)
        out.append((g.unsqueeze(-1) >> sh) & 1)
    return torch.cat(out, -1)

def theory(M, snr):
    """Rayleigh, Gray M-QAM (pre QPSK presné, pre vyššie rády aproximácia)."""
    g = 1.5 / (M - 1) * snr
    return (2 / math.log2(M)) * (1 - 1 / math.sqrt(M)) * (1 - math.sqrt(g / (1 + g)))

def crandn(*shape):
    return torch.complex(torch.randn(*shape, device=dev), torch.randn(*shape, device=dev)) / math.sqrt(2)

def simulate(M, snr_db):
    k = int(math.log2(M)) // 2
    snr = 10 ** (snr_db / 10)
    err = nb = 0
    while err < MIN_ERR and nb < MAX_BITS:
        bits = torch.randint(0, 2, (BATCH, N, 2 * k), device=dev)
        X = modulate(bits, k)
        x = torch.fft.ifft(X, dim=1, norm="ortho")
        xcp = torch.cat([x[:, -CP:], x], dim=1)
        h = crandn(BATCH, L) * torch.sqrt(pdp)
        y = torch.zeros_like(xcp)
        T = xcp.shape[1]
        for l in range(L):
            y[:, l:] += h[:, l:l + 1] * xcp[:, :T - l]
        y += math.sqrt(1 / snr) * crandn(*y.shape)
        Y = torch.fft.fft(y[:, CP:CP + N], dim=1, norm="ortho")
        H = torch.fft.fft(h, n=N, dim=1)
        err += (demodulate(Y / H, k) != bits).sum().item()
        nb += bits.numel()
    return err / nb, nb

t0 = time.time()
print(f"Zariadenie: {torch.cuda.get_device_name(0) if dev == 'cuda' else 'CPU'}")
print(f"N={N}, CP={CP}, L={L}\n")
rows, res = [], {}
for name, M in MODS.items():
    res[name] = []
    for s in SNR_DB:
        ber, nb = simulate(M, s)
        th = theory(M, 10 ** (s / 10))
        res[name].append((s, ber, th))
        rows.append([name, s, ber, th, nb])
        print(f"{name:7s} SNR={s:2d} dB  BER sim={ber:.3e}  teória={th:.3e}  bitov={nb:.1e}", flush=True)

with open("ber_results.csv", "w", newline="") as f:
    csv.writer(f).writerows([["modulacia", "snr_db", "ber_sim", "ber_teoria", "bitov"]] + rows)

# SNR potrebné na BER = 1e-3 (lineárna interpolácia v log mierke)
print("\nSNR potrebné na BER = 1e-3 (simulácia):")
for name, pts in res.items():
    for (s1, b1, _), (s2, b2, _) in zip(pts, pts[1:]):
        if b1 >= 1e-3 > b2 > 0:
            s = s1 + (math.log10(b1) - (-3)) / (math.log10(b1) - math.log10(b2)) * (s2 - s1)
            print(f"  {name:7s} {s:.1f} dB")
            break

plt.figure(figsize=(8, 5.5))
for (name, pts), c in zip(res.items(), ["tab:blue", "tab:orange", "tab:green"]):
    s = [p[0] for p in pts]
    plt.semilogy(s, [p[1] if p[1] > 0 else float("nan") for p in pts], "o", color=c, label=f"{name} simulácia")
    plt.semilogy(s, [p[2] for p in pts], "-", color=c, label=f"{name} teória")
plt.grid(True, which="both", alpha=0.4)
plt.xlabel("SNR (Es/N0) [dB]")
plt.ylabel("BER")
plt.ylim(1e-6, 1)
plt.title(f"OFDM v Rayleighovom kanáli (N={N}, CP={CP}, L={L}, ZF)")
plt.legend()
plt.tight_layout()
plt.savefig("ber_ofdm_rayleigh.png", dpi=150)
print(f"\nHotovo za {time.time() - t0:.1f} s. Uložené: ber_results.csv, ber_ofdm_rayleigh.png")
