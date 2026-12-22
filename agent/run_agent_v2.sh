#!/bin/bash
#SBATCH -J agent
#SBATCH -A p1823-26-1
#SBATCH -p gpu
#SBATCH -G 2
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o agent_v2_%j.txt

module load Python/3.12.3-GCCcore-13.3.0
source ~/kalamar/llm-env/bin/activate
cd ~/kalamar
python -u agent_v2.py $1
