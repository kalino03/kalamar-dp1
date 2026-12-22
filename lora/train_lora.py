"""QLoRA doladenie modelu na trénovacích konverzáciách agenta (lora_data/*.jsonl).
Model sa načíta v 4 bitoch (NF4), trénujú sa iba matice LoRA. Strata sa počíta len z odpovedí
asistenta (volania nástroja a riadok FINAL), nie zo zadania a výsledkov nástroja.

Spustenie:  python train_lora.py qwen2.5-1.5b            -> adapters/qwen2.5-1.5b/
            python train_lora.py qwen2.5-32b 1           (druhý argument = počet epoch, predvolene 2)
            python train_lora.py qwen2.5-1.5b 2 qwen2.5-1.5b-cmp   (tretí argument = názov adaptéra)
"""
import os, sys, json, time
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainingArguments, PreTrainedTokenizerFast)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-1.5b"
EPOCHS = float(sys.argv[2]) if len(sys.argv) > 2 else 2
BASE = os.path.expanduser("~/kalamar")
NAME = sys.argv[3] if len(sys.argv) > 3 else MODEL          # názov adaptéra (predvolene ako model)
OUT = os.path.join(BASE, "adapters", NAME)
t0 = time.time()

# ---------------------------------------------------------------- tokenizácia s maskou
DATA = os.environ.get("LORA_DATA", "lora_data")           # priečinok s dátami
DS = "deepseek" in MODEL
tok = (PreTrainedTokenizerFast if DS else AutoTokenizer).from_pretrained(os.path.join(BASE, "models", MODEL))
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

def text_of(msgs, gen=False):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen)

def encode(conv):
    """Qwen: celá konverzácia, maska na odpovediach asistenta.
    DeepSeek-R1: šablóna z histórie vyhadzuje úvahu, preto sa z každej odpovede asistenta spraví samostatný
    príklad: prompt = história (+ začiatok odpovede), cieľ = krátka úvaha + </think> + odpoveď + koniec."""
    msgs = [{"role": m["role"], "content": m["content"]} for m in conv["messages"]]
    if DS:
        out = []
        for k, m in enumerate(conv["messages"]):
            if m["role"] != "assistant":
                continue
            pre = text_of(msgs[:k], gen=True)
            target = m.get("think", "").strip() + "\n</think>\n\n" + m["content"] + tok.eos_token
            if not pre.rstrip().endswith("<think>"):
                target = "<think>\n" + target
            p = tok(pre, add_special_tokens=False)["input_ids"]
            c = tok(target, add_special_tokens=False)["input_ids"]
            out.append({"input_ids": p + c, "labels": [-100] * len(p) + c})
        return out
    ids = tok(text_of(msgs), add_special_tokens=False)["input_ids"]
    labels = [-100] * len(ids)
    for k, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        pre = text_of(msgs[:k], gen=True)
        assert text_of(msgs).startswith(pre), "šablóna chatu nie je prefixová – maska by bola nesprávna"
        a = len(tok(pre, add_special_tokens=False)["input_ids"])
        b = len(tok(text_of(msgs[:k + 1]), add_special_tokens=False)["input_ids"])
        labels[a:b] = ids[a:b]                 # učí sa iba odpoveď asistenta (vrátane ukončovacieho tokenu)
    return [{"input_ids": ids, "labels": labels}]

def load(name):
    with open(os.path.join(BASE, DATA, name), encoding="utf8") as f:
        return [e for l in f for e in encode(json.loads(l))]

train, val = load("train.jsonl"), load("val.jsonl")
n_lab = sum(sum(x != -100 for x in e["labels"]) for e in train)
print(f"Dáta: {len(train)} trénovacích, {len(val)} validačných, max. dĺžka {max(len(e['input_ids']) for e in train)} "
      f"tokenov, učených tokenov {n_lab}", flush=True)

def collate(batch):
    n = max(len(e["input_ids"]) for e in batch)
    pad = lambda seq, v: seq + [v] * (n - len(seq))
    return {"input_ids": torch.tensor([pad(e["input_ids"], tok.pad_token_id) for e in batch]),
            "labels": torch.tensor([pad(e["labels"], -100) for e in batch]),
            "attention_mask": torch.tensor([pad([1] * len(e["input_ids"]), 0) for e in batch])}

# ---------------------------------------------------------------- model + LoRA
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(os.path.join(BASE, "models", MODEL),
                                             quantization_config=bnb, device_map="auto")
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                  target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora)
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_all = sum(p.numel() for p in model.parameters())
print(f"Model načítaný za {time.time()-t0:.0f} s, trénovateľných parametrov {n_train/1e6:.1f} M "
      f"({100*n_train/n_all:.2f} % zo všetkých)", flush=True)

args = TrainingArguments(output_dir=OUT, num_train_epochs=EPOCHS, per_device_train_batch_size=4,
                         gradient_accumulation_steps=4, learning_rate=2e-4, lr_scheduler_type="cosine",
                         warmup_steps=5, logging_steps=5, eval_strategy="epoch", save_strategy="no",
                         bf16=True, report_to="none", per_device_eval_batch_size=4)
trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val, data_collator=collate)
torch.cuda.reset_peak_memory_stats()
t1 = time.time()
trainer.train()
dt = time.time() - t1
model.save_pretrained(OUT)
mem = max(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 2**30
print(f"\nTRÉNOVANIE HOTOVÉ: {dt/60:.1f} min, max. pamäť GPU {mem:.1f} GB, "
      f"adaptér uložený v {OUT} ({sum(os.path.getsize(os.path.join(OUT,f)) for f in os.listdir(OUT) if f.startswith('adapter'))/2**20:.0f} MB)",
      flush=True)
print("Validačná strata:", [round(h["eval_loss"], 4) for h in trainer.state.log_history if "eval_loss" in h])
