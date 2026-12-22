"""Kontrola trénovacieho príkladu pre DeepSeek-R1 (iba tokenizér, beží za pár sekúnd na login uzle)."""
import os, json, sys
os.environ.setdefault("LORA_DATA", "lora_data_ds")
sys.argv = ["train_lora.py", "deepseek-r1-70b"]
src = open(os.path.expanduser("~/kalamar/train_lora.py"), encoding="utf8").read()
exec(src[:src.index("def load(name):")])                  # tokenizér a funkcia encode, bez modelu
conv = json.loads(open(os.path.expanduser(f"~/kalamar/{os.environ['LORA_DATA']}/train.jsonl")).readline())
for i, e in enumerate(encode(conv), 1):
    lab = [x for x in e["labels"] if x != -100]
    print(f"===== príklad {i}: {len(e['input_ids'])} tokenov, učených {len(lab)}")
    print("KONIEC PROMPTU:", repr(tok.decode(e["input_ids"][:len(e['input_ids'])-len(lab)])[-60:]))
    print("CIEĽ:", repr(tok.decode(lab)))
