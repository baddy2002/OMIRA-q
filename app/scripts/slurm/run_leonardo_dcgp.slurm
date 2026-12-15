#!/bin/bash
#SBATCH --job-name=qgat_pulser_dcgp
#SBATCH --account=try26_benass1
#SBATCH --partition=dcgp_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --time=00:50:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# -- #SBATCH --qos=dcgp_qos_dbg

mkdir -p logs
cd /leonardo_work/try26_benass1/abenass2/omira_q || exit 1

module purge
module load python/3.11.7

# Se sul nodo DCGP serve un modulo specifico (es. gcc/cmake/ecc. per dipendenze),
# controllalo con: module avail

source /leonardo_work/try26_benass1/abenass2/venvs/omira_env/bin/activate

# Evita oversubscription dei thread BLAS/OpenMP tra i worker di multiprocessing
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TORCH_NUM_THREADS=1

# Simulazione su CPU
export PULSER_SV_GPU=0
export PULSER_WORKERS=64

srun --cpu-bind=cores python -u -m app.scripts.03_classical_train_and_compare \
    --model gatv2 \
    --seed 36 \
    --backend neutral_atom_sim \
    --infrastructure dcgp