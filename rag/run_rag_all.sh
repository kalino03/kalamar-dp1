#!/bin/bash
#SBATCH -J rag-all
#SBATCH -A p1823-26-1
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -G 4
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 1-00:00:00
#SBATCH -o rag_all_%j.txt

module load Python/3.12.3-GCCcore-13.3.0
cd ~/kalamar/rag

# 1) prevod všetkých PDF na Markdown: 4 pracovníci, každý na svojej GPU
source ~/kalamar/marker1-env/bin/activate
export TORCH_DEVICE=cuda
python ~/kalamar/rozdel.py 4
for g in 0 1 2 3; do
    bash ~/kalamar/spracuj.sh $g > marker_gpu$g.txt 2>&1 &
done
wait
deactivate

# 2) úseky + embeddingy + index zo všetkých Markdown súborov
source ~/kalamar/llm-env/bin/activate
python -u ~/kalamar/build_index.py
