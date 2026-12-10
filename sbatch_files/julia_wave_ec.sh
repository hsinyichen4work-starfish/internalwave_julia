#!/bin/bash
#SBATCH --job-name=wmf_ec
#SBATCH --account=uso102
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-29
#SBATCH --output=wmf_ec_%A_%a.out
#SBATCH --error=wmf_ec_%A_%a.err
# Steps 14-15 of wave_meanflow/wave_mean_flow.jl: EC terms (ECs.jl) and modal flux / divergence / energy (Fns.jl),
# one array task per band and window: task = 10 b + (w - 1), b = 0, 1, 2 for hp28 bp9_15 hp9 (one window of one band
# ~1 h 50 min, 6 GB). Done terms / windows are skipped. Then julia_wave_budget.sh (steps 12, 13, 16).
#   sbatch julia_wave_ec.sh                   # all bands, all windows
#   sbatch --array=10 julia_wave_ec.sh        # bp9_15, window 1 (test)

set -o pipefail   # a julia error fails the job (tee alone would hide it)
export PATH=/home/hchen54/.juliaup/bin${PATH:+:${PATH}}
BANDS=(hp28 bp9_15 hp9)
export WMF_VARS=zeta WMF_STEPS=14,15 WMF_MODAL_BANDS=${BANDS[$((SLURM_ARRAY_TASK_ID / 10))]}
export WMF_WINDOWS=${WMF_WINDOWS:-$((SLURM_ARRAY_TASK_ID % 10 + 1))}
cd /home/hchen54/internalwave_julia
LOGD=log_files/${WMF_RUN:-amazon_2700m_cmems_0801}${WMF_OUT_TAG}; mkdir -p $LOGD   # logs per run
julia --project=. --heap-size-hint=${WMF_HEAP:-13G} wave_meanflow/wave_mean_flow.jl 2>&1 | tee $LOGD/wave_meanflow_ec_${WMF_MODAL_BANDS}_win${WMF_WINDOWS}.log
