#!/bin/bash
#SBATCH -J rag-cpu
#SBATCH -A p1823-26-1
#SBATCH -p medium
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 1-00:00:00
#SBATCH --array=0-9
#SBATCH -o rag_cpu_%A_%a.txt

# Pole 10 úloh na CPU uzloch: úloha N spracuje dokumenty zo zoznam_N.txt.
# Zoznamy treba vopred vytvoriť:  cd ~/kalamar/rag && python ~/kalamar/rozdel.py 10
module load Python/3.12.3-GCCcore-13.3.0
cd ~/kalamar/rag
source ~/kalamar/marker1-env/bin/activate
export TORCH_DEVICE=cpu
bash ~/kalamar/spracuj.sh $SLURM_ARRAY_TASK_ID
