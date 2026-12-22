#!/bin/bash
#SBATCH -J llm-test
#SBATCH -A p1823-26-1
#SBATCH -p testing
#SBATCH -G 1
#SBATCH -t 00:15:00
#SBATCH -o llm_%j.txt

module load Python/3.12.3-GCCcore-13.3.0
source ~/kalamar/llm-env/bin/activate
python ~/kalamar/test_llm.py
