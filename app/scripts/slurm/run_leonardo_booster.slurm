#!/bin/bash
#SBATCH --job-name=qgat_pulser
#SBATCH --account=try26_benassi       
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32                   # Tutti i 32 core Xeon del nodo
#SBATCH --gres=gpu:4                         # Tutte le 4 A100 64GB del nodo
#SBATCH --time=3:00:00                     # Max 24:00:00 su boost_usr_prod
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# --- #SBATCH --qos=boost_qos_dbg

# crea la cartella logs per i file di output e spostati nella cartella del progetto
mkdir -p logs
cd /leonardo_work/try26_benassi/abenass2/omira_q

# carica i moduli necessari
module purge
module load profile/deeplrn
module load cuda/12.2
module load python/3.11.7

# attiva il virtual environment
source /leonardo_work/try26_benassi/abenass2/venvs/omira_env/bin/activate

# blocca i thread interni per evitare contesa tra i worker
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# --- MODALITÀ A: 32 Worker CPU Xeon (6 qubit) + GATv2 su A100 ---
export PULSER_SV_GPU=0
export PULSER_WORKERS=32

# --- MODALITÀ B: Worker su 4x A100 FP64 (>=12 qubit) ---
# export PULSER_SV_GPU=1
# export PULSER_WORKERS=8   # 2 processi per ciascuna delle 4 A100

# comando di training con python del venv 
srun python -u -m app.scripts.03_classical_train_and_compare --model gatv2 --seed 6 --backend neutral_atom_sim --infrastructure leonardo
