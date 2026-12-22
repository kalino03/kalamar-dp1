#!/bin/bash
#SBATCH -J eval
#SBATCH -A p1823-26-1
#SBATCH -p gpu
#SBATCH -G 2
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 02:00:00
#SBATCH -o eval_%j.txt

# Vyhodnotenie agenta na 50 testovacích úlohách (eval_tasks.jsonl).
# Argumenty: model, skript agenta (agent.py / agent_v2.py), voliteľne adaptér LoRA. Príklad:
#   sbatch run_eval.sh qwen2.5-32b agent.py qwen2.5-32b-cmp
module load Python/3.12.3-GCCcore-13.3.0
source ~/kalamar/llm-env/bin/activate
cd ~/kalamar
export AGENT_TASKS=eval_tasks.jsonl
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 10 > gpu_$SLURM_JOB_ID.csv &

echo "=== $1 | $2 | LoRA: ${3:--}"
python -u "$2" "$1" $3
echo "$SLURM_JOB_ID | $1 | $2 | LoRA: ${3:--} | $(grep '^Správne: [0-9]' eval_$SLURM_JOB_ID.txt | tail -1)" >> eval_results.txt
