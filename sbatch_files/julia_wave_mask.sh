#!/bin/bash
#SBATCH --job-name=wmf_mask
#SBATCH --account=uso102
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=wmf_mask_%j.out
#SBATCH --error=wmf_mask_%j.err
# Step 12 of wave_meanflow/wave_mean_flow.jl: mask of the An / Rn terms (edge, sponge, shelf) + masked area integrals.
#   sbatch julia_wave_mask.sh                                          # 55-point sponge, h < 200 m dropped
#   sbatch --export=ALL,WMF_SPONGE=60,WMF_HMIN=500 julia_wave_mask.sh  # another mask (own file names)

set -o pipefail   # a julia error fails the job (tee alone would hide it)
export PATH=/home/hchen54/.juliaup/bin${PATH:+:${PATH}}
export WMF_VARS=zeta WMF_STEPS=12
cd /home/hchen54/internalwave_julia
mkdir -p log_files
julia --project=. --heap-size-hint=6G wave_meanflow/wave_mean_flow.jl 2>&1 | tee log_files/wave_meanflow_mask_h${WMF_HMIN:-200}_sp${WMF_SPONGE:-55}.log
