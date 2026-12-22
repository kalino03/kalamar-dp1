#!/bin/bash
#SBATCH -J scale
#SBATCH -A p1823-26-1
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 01:30:00
#SBATCH -o scale_%j.txt

# Škálovanie QLoRA trénovania (Qwen2.5-32B, 30 krokov po 16 príkladov) na 1, 2 a 4 GPU
module load Python/3.12.3-GCCcore-13.3.0
source ~/kalamar/llm-env/bin/activate
cd ~/kalamar
nvidia-smi topo -m
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 5 > gpu_$SLURM_JOB_ID.csv &
IFS=, read -ra G <<< "$CUDA_VISIBLE_DEVICES"
M=qwen2.5-32b

echo "=== 1 GPU"
CUDA_VISIBLE_DEVICES=${G[0]} python -u scale_lora.py $M mp
echo "=== 4 GPU, model rozdelený po vrstvách (device_map=auto)"
python -u scale_lora.py $M mp
echo "=== 2 GPU, dátový paralelizmus (DDP)"
CUDA_VISIBLE_DEVICES=${G[0]},${G[1]} torchrun --standalone --nproc_per_node=2 scale_lora.py $M ddp
echo "=== 4 GPU, dátový paralelizmus (DDP)"
torchrun --standalone --nproc_per_node=4 scale_lora.py $M ddp
echo "=== SÚHRN"
grep "^SCALING" scale_$SLURM_JOB_ID.txt
