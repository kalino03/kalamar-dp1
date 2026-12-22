#!/bin/bash
#SBATCH -J lora-cmp
#SBATCH -A p1823-26-1
#SBATCH -p testing
#SBATCH -G 1
#SBATCH -t 00:30:00
#SBATCH -o lora_cmp_%j.txt

# LoRA s rozpísaným porovnaním čísel pred riadkom FINAL (adaptér qwen2.5-1.5b-cmp)
module load Python/3.12.3-GCCcore-13.3.0
source ~/kalamar/llm-env/bin/activate
cd ~/kalamar
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 10 > gpu_$SLURM_JOB_ID.csv &

python -u gen_lora_data.py
echo "=== TRÉNOVANIE LoRA (s porovnaním)"
python -u train_lora.py qwen2.5-1.5b 2 qwen2.5-1.5b-cmp
echo "=== AGENT PO DOLADENÍ"
python -u agent.py qwen2.5-1.5b qwen2.5-1.5b-cmp
