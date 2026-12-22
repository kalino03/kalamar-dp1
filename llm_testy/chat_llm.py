# Dávkové otázky pre ľubovoľný model; názov modelu sa zadáva ako argument.

import os, sys, time, torch
from transformers import pipeline

model_name = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-7b"
path = os.path.expanduser(f"~/kalamar/models/{model_name}")
pipe = pipeline("text-generation", model=path,
                dtype=torch.bfloat16, device_map="auto")

prompts = [l.strip() for l in open(os.path.expanduser("~/kalamar/otazky.txt")) if l.strip()]

for p in prompts:
    t = time.time()
    out = pipe([{"role": "system", "content": "Odpovedaj po slovensky, stručne a odborne."},
                {"role": "user", "content": p}], max_new_tokens=800)
    ans = out[0]["generated_text"][-1]["content"]
    dt = time.time() - t
    ntok = len(pipe.tokenizer(ans)["input_ids"])
    print(f"\n### {p}\n{ans}\n[{ntok} tokenov za {dt:.1f} s = {ntok/dt:.1f} tok/s]")

print("\nGPU:", torch.cuda.get_device_name(0))
print(f"Max. použitá pamäť GPU: {torch.cuda.max_memory_allocated()/1e9:.1f} GB")
