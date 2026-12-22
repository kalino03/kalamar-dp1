#!/bin/bash
#SBATCH -J lora-32b
#SBATCH -A p1823-26-1
#SBATCH -p gpu
#SBATCH -G 2
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 04:00:00
#SBATCH -o lora_32b_%j.txt

# Qwen2.5-32B: agent v1 pred doladením -> QLoRA (dáta s porovnaním) -> agent v1 s adaptérom
module load Python/3.12.3-GCCcore-13.3.0
source ~/kalamar/llm-env/bin/activate
cd ~/kalamar
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 10 > gpu_$SLURM_JOB_ID.csv &

echo "=== AGENT PRED DOLADENÍM"
python -u agent.py qwen2.5-32b
echo "=== TRÉNOVANIE LoRA"
python -u train_lora.py qwen2.5-32b 2 qwen2.5-32b-cmp
echo "=== AGENT PO DOLADENÍ"
python -u agent.py qwen2.5-32b qwen2.5-32b-cmp
