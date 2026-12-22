"""Test škálovania trénovania QLoRA na 1, 2 a 4 GPU (rovnaký počet trénovacích príkladov vo všetkých režimoch).
Režimy:  python scale_lora.py qwen2.5-32b mp            -> jeden proces, model rozdelený po vrstvách na všetky viditeľné GPU
         torchrun --nproc_per_node=N scale_lora.py qwen2.5-32b ddp   -> N procesov, každá GPU má celý model (dátový paralelizmus)
Efektívna veľkosť dávky je vždy 16 a trénuje sa STEPS krokov (16 * STEPS príkladov).
"""
import os, sys, json, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL, MODE = sys.argv[1], sys.argv[2]
STEPS = int(os.environ.get("STEPS", 30))
BASE = os.path.expanduser("~/kalamar")
RANK, WORLD = int(os.environ.get("LOCAL_RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
NGPU = torch.cuda.device_count() if MODE == "mp" else WORLD
t0 = time.time()

tok = AutoTokenizer.from_pretrained(os.path.join(BASE, "models", MODEL))
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
def text_of(m, gen=False): return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=gen)
def encode(conv):
    msgs = [{"role": m["role"], "content": m["content"]} for m in conv["messages"]]
    ids = tok(text_of(msgs), add_special_tokens=False)["input_ids"]
    lab = [-100] * len(ids)
    for k, m in enumerate(msgs):
        if m["role"] == "assistant":
            a = len(tok(text_of(msgs[:k], True), add_special_tokens=False)["input_ids"])
            b = len(tok(text_of(msgs[:k + 1]), add_special_tokens=False)["input_ids"])
            lab[a:b] = ids[a:b]
    return {"input_ids": ids, "labels": lab}
with open(os.path.join(BASE, "lora_data", "train.jsonl"), encoding="utf8") as f:
    train = [encode(json.loads(l)) for l in f]
def collate(b):
    n = max(len(e["input_ids"]) for e in b)
    pad = lambda s, v: s + [v] * (n - len(s))
    return {"input_ids": torch.tensor([pad(e["input_ids"], tok.pad_token_id) for e in b]),
            "labels": torch.tensor([pad(e["labels"], -100) for e in b]),
            "attention_mask": torch.tensor([pad([1] * len(e["input_ids"]), 0) for e in b])}

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
dmap = {"": RANK} if MODE == "ddp" else "auto"
model = AutoModelForCausalLM.from_pretrained(os.path.join(BASE, "models", MODEL), quantization_config=bnb, device_map=dmap)
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                        gradient_checkpointing_kwargs={"use_reentrant": False})
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
t_load = time.time() - t0

accum = max(1, 16 // (4 * WORLD))
args = TrainingArguments(output_dir=os.path.join(BASE, "scale_tmp"), max_steps=STEPS, per_device_train_batch_size=4,
                         gradient_accumulation_steps=accum, learning_rate=2e-4, warmup_steps=2, logging_steps=5,
                         save_strategy="no", bf16=True, report_to="none", ddp_find_unused_parameters=False,
                         gradient_checkpointing=False)
trainer = Trainer(model=model, args=args, train_dataset=train, data_collator=collate)
for i in range(torch.cuda.device_count()):
    torch.cuda.reset_peak_memory_stats(i)
torch.cuda.synchronize()
t1 = time.time()
trainer.train()
torch.cuda.synchronize()
dt = time.time() - t1
mem = max(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 2**30
print(f"[rank {RANK}] max. pamäť GPU {mem:.1f} GB", flush=True)
if RANK == 0:
    n = 16 * STEPS
    print(f"SCALING | {MODE} | GPU {NGPU} | načítanie {t_load:.0f} s | trénovanie {dt:.0f} s | "
          f"{n/dt:.2f} príkladov/s | {dt/STEPS:.1f} s/krok | pamäť {mem:.1f} GB", flush=True)
