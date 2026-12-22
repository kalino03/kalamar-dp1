#!/bin/bash
#SBATCH -J rag-index
#SBATCH -A p1823-26-1
#SBATCH -p testing
#SBATCH -G 1
#SBATCH -t 00:30:00
#SBATCH -o rag_index_%j.txt

# Úseky + embeddingy (BGE-M3 na GPU) + index FAISS zo všetkých súborov v rag/md
module load Python/3.12.3-GCCcore-13.3.0
source ~/kalamar/llm-env/bin/activate
cd ~/kalamar
python -u build_index.py
