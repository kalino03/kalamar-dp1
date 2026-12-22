# Finálna verzia s limitom 20 000 tokenov a priebežným výpisom (TextStreamer).
# Prvý beh bol s verziou deepseek_en.py upravenou na otazky_kod.txt a max_new_tokens=8000.

import os, time, torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig, PreTrainedTokenizerFast, TextStreamer

path = os.path.expanduser("~/kalamar/models/deepseek-r1-70b")
t0 = time.time()
tok = PreTrainedTokenizerFast.from_pretrained(path)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16,
                         bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(path, quantization_config=bnb, device_map="auto")
print(f"Model načítaný za {time.time()-t0:.0f} s", flush=True)

streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)
prompts = [l.strip() for l in open(os.path.expanduser("~/kalamar/otazky_kod.txt")) if l.strip()]

for q in prompts:
    print(f"\n### {q}\n", flush=True)
    msgs = [{"role": "user", "content": q}]
    inputs = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True).to(model.device)
    t = time.time()
    out = model.generate(**inputs, max_new_tokens=20000, do_sample=True,
                         temperature=0.6, top_p=0.95, streamer=streamer)
    n = out.shape[1] - inputs["input_ids"].shape[1]
    dt = time.time() - t
    print(f"\n[{n} tokenov za {dt:.0f} s = {n/dt:.1f} tok/s]", flush=True)

for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}, "
          f"max. pamäť {torch.cuda.max_memory_allocated(i)/1e9:.1f} GB")
