#!/bin/bash
#SBATCH -J lora-70b
#SBATCH -A p1823-26-1
#SBATCH -p gpu
#SBATCH -G 4
#SBATCH -c 32
#SBATCH --mem=256G
#SBATCH -t 12:00:00
#SBATCH -o lora_70b_%j.txt

# DeepSeek-R1 70B: agent v1 pred doladením -> QLoRA (krátka úvaha + porovnanie) -> agent v1 s adaptérom
module load Python/3.12.3-GCCcore-13.3.0
source ~/kalamar/llm-env/bin/activate
cd ~/kalamar
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 10 > gpu_$SLURM_JOB_ID.csv &

python -u gen_lora_data.py lora_data_ds
export LORA_DATA=lora_data_ds
echo "=== AGENT PRED DOLADENÍM"
python -u agent.py deepseek-r1-70b
echo "=== TRÉNOVANIE LoRA"
python -u train_lora.py deepseek-r1-70b 2 deepseek-r1-70b-cmp
echo "=== AGENT PO DOLADENÍ"
python -u agent.py deepseek-r1-70b deepseek-r1-70b-cmp
