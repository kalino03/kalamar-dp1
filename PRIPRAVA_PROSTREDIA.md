# Príprava prostredia na klastri Devana

```bash
# pripojenie (kľúč ~/.ssh/id_ed25519 sa použije automaticky)
ssh -p 5522 <používateľ>@login.devana.sav.sk

# Python prostredie
mkdir ~/kalamar && cd ~/kalamar
module load Python/3.12.3-GCCcore-13.3.0
python -m venv ~/kalamar/llm-env
source ~/kalamar/llm-env/bin/activate
pip install --upgrade pip
pip install torch transformers accelerate huggingface_hub
pip install bitsandbytes matplotlib

# stiahnutie modelov (na login uzle, výpočtové uzly nemusia mať internet)
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir ~/kalamar/models/qwen2.5-1.5b
hf download Qwen/Qwen2.5-32B-Instruct  --local-dir ~/kalamar/models/qwen2.5-32b
hf download deepseek-ai/DeepSeek-R1-Distill-Llama-70B --local-dir ~/kalamar/models/deepseek-r1-70b

# prenos súborov z/na vlastný počítač (spúšťa sa v cmd na počítači)
scp -P 5522 subor.py <používateľ>@login.devana.sav.sk:~/kalamar/
scp -P 5522 "<používateľ>@login.devana.sav.sk:~/kalamar/*.png" .
```
