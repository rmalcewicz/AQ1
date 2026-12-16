#!/bin/bash

#SBATCH --job-name=train_aq1

#SBATCH --partition=standard-g

#SBATCH --nodes=1

#SBATCH --gpus-per-node=8

#SBATCH --ntasks-per-node=1

#SBATCH --cpus-per-task=16

#SBATCH --mem=120G

#SBATCH --time=24:00:00


#SBATCH --output=logs/train_%j.log



module purge

module use /appl/local/csc/modulefiles

module load pytorch/2.7



export PYTHONPATH=$PWD/packages:$PYTHONPATH



cd "$SLURM_SUBMIT_DIR"

python3 train.py

