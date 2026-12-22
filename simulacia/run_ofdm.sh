#!/bin/bash
#SBATCH -J ofdm-ber
#SBATCH -A p1823-26-1
#SBATCH -p testing
#SBATCH -G 1
#SBATCH -t 00:20:00
#SBATCH -o ofdm_%j.txt

module load Python/3.12.3-GCCcore-13.3.0
source ~/kalamar/llm-env/bin/activate
cd ~/kalamar
python -u ofdm_ber.py
