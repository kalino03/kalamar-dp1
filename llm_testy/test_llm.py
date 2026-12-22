# Overenie celého reťazca (prostredie, model, GPU) na malom modeli.

import os, torch
from transformers import pipeline

model_path = os.path.expanduser("~/kalamar/models/qwen2.5-1.5b")
pipe = pipeline("text-generation", model=model_path,
                dtype=torch.bfloat16, device_map="auto")

out = pipe([{"role": "user", "content": "Vysvetli v dvoch vetách, čo je OFDM."}],
           max_new_tokens=150)
print(out[0]["generated_text"][-1]["content"])
print("GPU:", torch.cuda.get_device_name(0))
