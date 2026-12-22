#!/bin/bash
#SBATCH -J deepseek-70b
#SBATCH -A p1823-26-1
#SBATCH -p gpu
#SBATCH -G 2
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:15:00
#SBATCH -o deepseek_kod_%j.txt

module load Python/3.12.3-GCCcore-13.3.0
source ~/kalamar/llm-env/bin/activate
python -u ~/kalamar/deepseek_kod.py
