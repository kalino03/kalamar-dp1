"""
Jednoduchý LLM agent s nástrojom (bez frameworku) – výber modulácie podľa SNR. VERZIA 2:
  1) nástroj vie porovnať BER s cieľom a vráti MET / NOT MET,
  2) guardrail: odpoveď bez jediného volania nástroja sa odmietne.

LLM nepočíta chybovosť sám, ale volá nástroj ber(modulation, snr_db), ktorý vracia
hodnoty z overenej OFDM simulácie (ber_results.csv z ofdm_ber.py).

Spustenie:  python agent_v2.py qwen2.5-32b
            python agent_v2.py deepseek-r1-70b
"""
import os, sys, json, math, time, csv

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-32b"
BASE = os.path.expanduser("~/kalamar")
MAX_STEPS = 8

# ---------------------------------------------------------------- nástroj
TABLE = {}
with open(os.path.join(BASE, "ber_results.csv")) as f:
    for r in csv.DictReader(f):
        TABLE.setdefault(r["modulacia"], []).append((float(r["snr_db"]), float(r["ber_sim"])))

def norm_mod(name):
    n = str(name).upper().replace(" ", "").replace("_", "").replace("-", "")
    return {"QPSK": "QPSK", "4QAM": "QPSK", "16QAM": "16-QAM", "64QAM": "64-QAM"}.get(n)

def tool_ber(modulation, snr_db, target_ber=None):
    mod = norm_mod(modulation)
    if mod is None:
        return f"ERROR: unknown modulation '{modulation}'. Available: QPSK, 16-QAM, 64-QAM."
    try:
        s = float(snr_db)
    except (TypeError, ValueError):
        return f"ERROR: snr_db must be a number, got '{snr_db}'."
    pts = TABLE[mod]
    if not pts[0][0] <= s <= pts[-1][0]:
        return f"ERROR: snr_db must be between {pts[0][0]:.0f} and {pts[-1][0]:.0f} dB."
    for (s1, b1), (s2, b2) in zip(pts, pts[1:]):
        if s1 <= s <= s2:
            w = (s - s1) / (s2 - s1)
            ber = 10 ** ((1 - w) * math.log10(b1) + w * math.log10(b2))
            res = f"ber({mod}, {s:g} dB) = {ber:.2e}"
            if target_ber is not None:
                try:
                    t = float(target_ber)
                    res += f" -> target {t:g}: {'MET' if ber <= t else 'NOT MET'}"
                except (TypeError, ValueError):
                    res += f" -> ERROR: target_ber must be a number, got '{target_ber}'"
            return res

TOOLS = {"ber": tool_ber}

INSTRUCTIONS = """You are a radio link adaptation agent for an OFDM system over a Rayleigh fading channel.
Available modulations and their bits per symbol: QPSK = 2, 16-QAM = 4, 64-QAM = 6.
Higher modulation gives a higher data rate but a higher bit error rate (BER).

You have one tool. It returns the BER measured in a verified simulation:
  ber(modulation, snr_db, target_ber)   modulation is one of QPSK, 16-QAM, 64-QAM;
      snr_db is a number from 0 to 44; target_ber is the required maximum BER.
      The result says whether the target is MET or NOT MET.

Do not guess BER values from memory. Always use the tool.

To call the tool, write one line per call in exactly this format (several lines are allowed):
TOOL: {"name": "ber", "args": {"modulation": "16-QAM", "snr_db": 30, "target_ber": 0.001}}
Then stop and wait. The results will be sent back to you.

When you have enough information, write exactly one final line in this format:
FINAL: <short answer> | <one-sentence justification>

Task: """

# ---------------------------------------------------------------- úlohy s očakávanou odpoveďou
TASKS = [
    ("The average SNR is 30 dB and the target BER is 1e-3. Which modulation gives the highest data rate while meeting the target?", "QPSK"),
    ("The average SNR is 36 dB and the target BER is 1e-3. Which modulation gives the highest data rate while meeting the target?", "16-QAM"),
    ("The average SNR is 40 dB and the target BER is 1e-3. Which modulation gives the highest data rate while meeting the target?", "64-QAM"),
    ("The average SNR is 20 dB and the target BER is 1e-2. Which modulation gives the highest data rate while meeting the target?", "QPSK"),
    ("What is the lowest SNR from the set 30, 32, 34, 36 dB at which 16-QAM reaches a BER below 1e-3?", "34"),
]

if os.environ.get("AGENT_TASKS"):                        # voliteľne: úlohy zo súboru (napr. eval_tasks.jsonl)
    with open(os.path.join(BASE, os.environ["AGENT_TASKS"]), encoding="utf8") as f:
        TASKS = [(d["task"], d["expected"]) for d in map(json.loads, f)]

# ---------------------------------------------------------------- model
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, PreTrainedTokenizerFast

t0 = time.time()
path = os.path.join(BASE, "models", MODEL)
if "deepseek" in MODEL:
    tok = PreTrainedTokenizerFast.from_pretrained(path)   # AutoTokenizer tu kazí medzery a diakritiku
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(path, quantization_config=bnb, device_map="auto")
    GEN = dict(max_new_tokens=6000, do_sample=True, temperature=0.6, top_p=0.95)
else:
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="auto")
    GEN = dict(max_new_tokens=600, do_sample=False)
print(f"Model {MODEL} načítaný za {time.time()-t0:.0f} s", flush=True)

ADAPTER = sys.argv[2] if len(sys.argv) > 2 else None     # voliteľne: adaptér LoRA z adapters/<názov>
if ADAPTER:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, os.path.join(BASE, "adapters", ADAPTER))
    print(f"Načítaný adaptér LoRA: {ADAPTER}", flush=True)

def llm(messages):
    inputs = tok.apply_chat_template(messages, add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True).to(model.device)
    out = model.generate(**inputs, **GEN)
    new = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True), len(new)

# ---------------------------------------------------------------- slučka agenta
def visible(text):
    """Časť odpovede za úvahou modelu (DeepSeek píše úvahu pred </think>)."""
    return text.split("</think>")[-1].strip()

def parse(text):
    calls, final = [], None
    for line in text.splitlines():
        line = line.strip().strip("`").strip()
        if line.startswith("TOOL:"):
            try:
                c = json.loads(line[5:].strip())
                calls.append((c.get("name"), c.get("args", {})))
            except json.JSONDecodeError:
                calls.append(("__invalid__", line))
        elif line.startswith("FINAL:"):
            final = line[6:].strip()
    return calls, final

def run_task(task):
    messages = [{"role": "user", "content": INSTRUCTIONS + task}]
    n_calls = n_tok = 0
    t = time.time()
    for step in range(1, MAX_STEPS + 1):
        raw, n = llm(messages)
        n_tok += n
        text = visible(raw)
        print(f"\n--- krok {step} ({n} tokenov) ---\n{text}", flush=True)
        calls, final = parse(text)
        if calls:
            results = []
            for name, args in calls:
                n_calls += 1
                if name == "__invalid__":
                    results.append(f"ERROR: could not parse tool call: {args}")
                elif name not in TOOLS or not isinstance(args, dict):
                    results.append(f"ERROR: unknown tool '{name}'. Use: ber")
                else:
                    try:
                        results.append(TOOLS[name](**args))
                    except TypeError as e:
                        results.append(f"ERROR: wrong arguments: {e}")
            reply = "TOOL RESULTS:\n" + "\n".join(results)
            print(f"\n>>> {reply}", flush=True)
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": reply}]
        elif final is not None and n_calls == 0:
            print("\n>>> GUARDRAIL: odpoveď bez použitia nástroja – odmietnutá", flush=True)
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": "Your answer was rejected because you did not use the tool. "
                          "Do not guess BER values. Call the tool with TOOL: lines first."}]
        elif final is not None:
            return final, step, n_calls, n_tok, time.time() - t
        else:
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": "Please either call the tool with a TOOL: line or give the FINAL: line."}]
    return None, MAX_STEPS, n_calls, n_tok, time.time() - t

def is_correct(final, expected):
    if final is None:
        return False
    short = final.split("|")[0].upper().replace(" ", "").replace("-", "")
    return expected.upper().replace("-", "") in short and not (
        expected == "QPSK" and ("16QAM" in short or "64QAM" in short))

summary = []
for i, (task, expected) in enumerate(TASKS, 1):
    print(f"\n{'='*80}\nÚLOHA {i}: {task}\nOčakávaná odpoveď: {expected}", flush=True)
    final, steps, calls, ntok, dt = run_task(task)
    ok = is_correct(final, expected)
    print(f"\nVÝSLEDOK: {final}\nSprávne: {'ÁNO' if ok else 'NIE'} | krokov {steps} | volaní nástroja {calls} | "
          f"tokenov {ntok} | {dt:.0f} s", flush=True)
    summary.append((i, expected, final, ok, steps, calls, ntok, dt))

print(f"\n{'='*80}\nSÚHRN (verzia 2) – {MODEL}" + (f" + LoRA {ADAPTER}" if ADAPTER else ""))
print(f"{'#':<3}{'očakávané':<11}{'OK':<5}{'krokov':<8}{'volaní':<8}{'tokenov':<9}{'čas [s]':<8}")
for i, exp, final, ok, steps, calls, ntok, dt in summary:
    print(f"{i:<3}{exp:<11}{'ÁNO' if ok else 'NIE':<5}{steps:<8}{calls:<8}{ntok:<9}{dt:<8.0f}")
print(f"Správne: {sum(s[3] for s in summary)}/{len(summary)}, celkový čas {time.time()-t0:.0f} s")
