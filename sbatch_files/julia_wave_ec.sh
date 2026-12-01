#!/bin/bash
#SBATCH --job-name=wmf_ec
#SBATCH --account=uso102
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-2
#SBATCH --output=wmf_ec_%A_%a.out
#SBATCH --error=wmf_ec_%A_%a.err
# Steps 14-15 of wave_meanflow/wave_mean_flow.jl: EC terms (ECs.jl) and modal flux / divergence / energy (Fns.jl),
# one array task per band (hp28 bp9_15 hp9). Done windows are skipped. Then julia_wave_budget.sh (steps 12, 13, 16).
#   sbatch julia_wave_ec.sh                                       # all bands, all windows
#   sbatch --array=1 --export=ALL,WMF_WINDOWS=1 julia_wave_ec.sh  # bp9_15, window 1 (test)

set -o pipefail   # a julia error fails the job (tee alone would hide it)
export PATH=/home/hchen54/.juliaup/bin${PATH:+:${PATH}}
BANDS=(hp28 bp9_15 hp9)
export WMF_VARS=zeta WMF_STEPS=14,15 WMF_MODAL_BANDS=${BANDS[$SLURM_ARRAY_TASK_ID]}
cd /home/hchen54/internalwave_julia
mkdir -p log_files
julia --project=. --heap-size-hint=26G wave_meanflow/wave_mean_flow.jl 2>&1 | tee log_files/wave_meanflow_ec_${WMF_MODAL_BANDS}_win${WMF_WINDOWS:-all}.log
