
# AQ1 — AlphaQubit Decoder for IQM Emerald

Reimplementation of AQ1 (AlphaQubit) trained on d=3 rotated surface code
syndrome data and finetuned on real IQM Emerald hardware.

## Status

Training complete on LUMI supercomputer (AMD MI250X GPUs).

## Architecture

Recurrent transformer decoder: StabilizerEmbedding → SyndromeTransformer → GRU → Readout

1.1M parameters, d=3 rotated surface code Z-basis memory

## Pipeline

- Tier 1: Uniform Stim pretraining (60M samples)
- Tier 2: Emerald-calibrated Stim (10M samples)

## Hardware

- Training: LUMI supercomputer (AMD MI250X GPUs)
- QPU: IQM Emerald (54-qubit square lattice)

## Usage

**Generate training data (Tier 1 — uniform noise):**
```bash
python3 generate_data_full.py         # 60M samples, 20 round counts x 6 noise levels
```

**Generate hardware-calibrated data (Tier 2):**
```bash
# Requires emerald_metrics.json fetched via fetch_iqm_calibration.py
METRICS_PATH=data/emerald_metrics.json python3 generate_data_iqm_full.py
```

**Train:**
```bash
python3 train.py --data data/d3_zbasis_full.h5 --lr 3e-4 --epochs 50
```

**Finetune on your own hardware data:**
```bash
python3 finetune_example.py \
    --pretrained checkpoints/best_model.pt \
    --data data/your_hardware_data.h5 \
    --output checkpoints/finetuned.pt
```

**Plot training progress:**
```bash
python3 plot_progress.py logs/train_log.txt
```

## Dependencies

```
stim
torch
h5py
numpy
matplotlib
iqm-client  # for fetch_iqm_calibration.py only
```

## SLURM jobs (LUMI)

Job scripts are in `jobs/`. Submit from the repo root: `mkdir -p logs && sbatch --account=<your_project> jobs/<script>.sh`.

## Team and roles
Winner of the IQM challenge at Quantum Hack Junction 2026, team of three with equal contribution: Kavy Upadhyay, Casimir Rönnlöf and Rafał Malcewicz. The hardware pipeline, qubit placement and Emerald data collection are in [Quantum-ECC](https://github.com/ItsSypher/Quantum-ECC). This repo is the neural decoder: data generation, model, training on LUMI and fine-tuning code.

## Status and limitations
- Pretraining on Stim-simulated data (tiers 1 and 2) is reproducible with the scripts in `jobs/`.
- Fine-tuning on real Emerald shots was run but did not improve the results. Suspected cause: too little real data (untested). The real-shot dataset was kept locally and is no longer available, so this step cannot be reproduced from this repo.
- No decoder-vs-PyMatching comparison is reported here.
