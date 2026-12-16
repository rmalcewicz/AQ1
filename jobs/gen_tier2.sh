#!/bin/bash
#SBATCH --job-name=gen_tier2
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/gen_tier2_%j.log

module purge
module use /appl/local/csc/modulefiles
module load pytorch/2.7
export PYTHONPATH=$PWD/packages:$PYTHONPATH
cd "$SLURM_SUBMIT_DIR"
python3 generate_data_iqm_full.py
