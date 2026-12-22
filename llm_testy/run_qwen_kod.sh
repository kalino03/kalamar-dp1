#!/bin/bash
#SBATCH -J llm-32b
#SBATCH -A p1823-26-1
#SBATCH -p gpu
#SBATCH -G 2
#SBATCH -t 00:30:00
#SBATCH -o qwen_kod_%j.txt

module load Python/3.12.3-GCCcore-13.3.0
source ~/kalamar/llm-env/bin/activate
python ~/kalamar/qwen_kod.py qwen2.5-32b
