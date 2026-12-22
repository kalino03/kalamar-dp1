#!/bin/bash
#SBATCH -J lora-test
#SBATCH -A p1823-26-1
#SBATCH -p testing
#SBATCH -G 1
#SBATCH -t 00:30:00
#SBATCH -o lora_test_%j.txt

# Test celého reťazca LoRA na malom modeli: dáta -> agent pred -> trénovanie -> agent po
module load Python/3.12.3-GCCcore-13.3.0
source ~/kalamar/llm-env/bin/activate
cd ~/kalamar
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 10 > gpu_$SLURM_JOB_ID.csv &

python -u gen_lora_data.py
echo "=== AGENT PRED DOLADENÍM"
python -u agent.py qwen2.5-1.5b
echo "=== TRÉNOVANIE LoRA"
python -u train_lora.py qwen2.5-1.5b
echo "=== AGENT PO DOLADENÍ"
python -u agent.py qwen2.5-1.5b qwen2.5-1.5b
