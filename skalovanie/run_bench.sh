#!/bin/bash
#SBATCH -J bench-70b
#SBATCH -A p1823-26-1
#SBATCH -p gpu
#SBATCH -G 4
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:45:00
#SBATCH -o bench_%j.txt

# Benchmark DeepSeek-R1-Distill-Llama-70B (kap. 4.2)
# Pouzitie:  sbatch run_bench.sh bf16
#            sbatch -G 4 run_bench.sh 4bit
#            sbatch -G 2 run_bench.sh 4bit     (pocet GPU sa da zmenit pri odoslani)

module load Python/3.12.3-GCCcore-13.3.0
source ~/kalamar/llm-env/bin/activate
cd ~/kalamar

echo "=== Uzol: $(hostname) | presnost: $1 ==="
echo "=== Topologia prepojenia GPU ==="
nvidia-smi topo -m
echo

# zaznam vyuzitia GPU kazdu sekundu na pozadi
nvidia-smi dmon -s u -d 1 -o T > util_${SLURM_JOB_ID}.txt &
DMON=$!

python -u bench.py $1

kill $DMON
echo
echo "=== Vyuzitie GPU pocas behu ==="
python util_summary.py util_${SLURM_JOB_ID}.txt
