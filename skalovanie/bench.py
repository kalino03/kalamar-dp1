# Benchmark DeepSeek-R1-Distill-Llama-70B na viacerých GPU (kap. 4.2, Tab. 3, Obr. 6).
#
# Meria čas načítania, rozdelenie vrstiev medzi GPU, pamäť na GPU, čas prvého tokenu
# a rýchlosť generovania pri pevnom počte tokenov (aby boli behy porovnateľné).
#
# Spustenie:  python bench.py bf16      (plná presnosť, potrebuje 4 GPU)
#             python bench.py 8bit
#             python bench.py 4bit
import os, sys, time, torch
from collections import Counter
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, PreTrainedTokenizerFast

PREC = sys.argv[1] if len(sys.argv) > 1 else "bf16"
PATH = os.path.expanduser("~/kalamar/models/deepseek-r1-70b")
NEW_TOKENS = 256                     # pevný počet generovaných tokenov
BATCHES = (1, 4, 16)                 # počet súčasne generovaných sekvencií

ngpu = torch.cuda.device_count()
print(f"Presnosť: {PREC} | GPU: {ngpu}", flush=True)
for i in range(ngpu):
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)}", flush=True)

# max_memory bez CPU: ak sa model nezmestí, skončí chybou namiesto pomalého presunu do RAM
kw = dict(device_map="auto", max_memory={i: "37GiB" for i in range(ngpu)})
if PREC == "bf16":
    kw["dtype"] = torch.bfloat16
elif PREC == "8bit":
    kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
elif PREC == "4bit":
    kw["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
else:
    sys.exit("Neznáma presnosť, použite bf16, 8bit alebo 4bit")

t0 = time.time()
tok = PreTrainedTokenizerFast.from_pretrained(PATH)   # AutoTokenizer tu kazí text
model = AutoModelForCausalLM.from_pretrained(PATH, **kw)
print(f"\nNačítanie modelu: {time.time() - t0:.0f} s", flush=True)

# koľko transformerových vrstiev pripadlo na ktoré GPU
layers = Counter(str(dev) for name, dev in model.hf_device_map.items() if ".layers." in name)
print("Rozdelenie vrstiev:", ", ".join(f"GPU {d}: {n}" for d, n in sorted(layers.items())), flush=True)
for i in range(ngpu):
    print(f"  pamäť po načítaní GPU {i}: {torch.cuda.memory_allocated(i) / 1e9:.1f} GB", flush=True)

msgs = [{"role": "user", "content": "Explain in detail how OFDM works in wireless communication systems."}]
base = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
dev0 = model.get_input_embeddings().weight.device

def generate(batch, n):
    # rovnaký prompt v každej sekvencii -> rovnaká dĺžka, netreba padding
    inp = {k: v.repeat(batch, 1).to(dev0) for k, v in base.items()}
    torch.cuda.synchronize()
    t = time.time()
    out = model.generate(**inp, max_new_tokens=n, min_new_tokens=n, do_sample=False)
    torch.cuda.synchronize()
    return time.time() - t, out.shape[1] - inp["input_ids"].shape[1]

generate(1, 8)                                   # zahriatie
ttft, _ = generate(1, 1)
print(f"\nČas prvého tokenu (prompt {base['input_ids'].shape[1]} tokenov): {ttft * 1000:.0f} ms", flush=True)

print(f"\nGenerovanie {NEW_TOKENS} tokenov:", flush=True)
for b in BATCHES:
    dt, n = generate(b, NEW_TOKENS)
    print(f"  batch {b:>2}: {dt:6.1f} s | {n / dt:5.1f} tok/s na sekvenciu | {b * n / dt:6.1f} tok/s spolu "
          f"| {dt / n * 1000:5.0f} ms na token", flush=True)

print("\nMaximálna pamäť:", flush=True)
for i in range(ngpu):
    print(f"  GPU {i}: {torch.cuda.max_memory_allocated(i) / 1e9:.1f} GB", flush=True)
