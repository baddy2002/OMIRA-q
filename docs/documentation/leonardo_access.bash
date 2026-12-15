# accedi 
step ssh login '308794@studenti.unimore.it' --provisioner cineca-hpc
ssh abenass2@login.leonardo.cineca.it


# sincronizza i file local con quelli remoti
ssh-keygen -R login.leonardo.cineca.it
rsync -av --progress \
  --exclude '.git/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '.venv/' \
  --exclude 'venv/' \
  OMIRA-q/ \
  abenass2@login.leonardo.cineca.it:/leonardo_work/try26_benassi/abenass2/omira_q/


# avvia slurm job
sbatch ./app/scripts/slurm/run_leonardo_booster.slurm
sbatch ./app/scripts/slurm/run_leonardo_dcgp.slurm


# monitora 
squeue -u abenass2
tail -f logs/qgat_pulser_dbg_<JOB_ID>.out logs/qgat_pulser_dbg_<JOB_ID>.err
# oppure 
tail -f logs/qgat_pulser_dcgp_<JOB_ID>.out logs/qgat_pulser_dcgp_<JOB_ID>.err

# se non parte

scontrol show job <JOB_ID> | grep -E "JobState|Reason|Priority|TimeLimit|StartTime|EligibleTime"


saldo -ba try26_benass1 --dcgp
saldo -b 

