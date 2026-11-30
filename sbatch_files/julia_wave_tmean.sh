#!/bin/bash
#SBATCH --job-name=wmf_tmean
#SBATCH --account=uso102
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=wmf_tmean_%j.out
#SBATCH --error=wmf_tmean_%j.err
# Step 13 of wave_meanflow/wave_mean_flow.jl: time mean of the An / Rn terms over windows 2-9 (+ masked area means of step 12).
#   sbatch julia_wave_tmean.sh                                  # windows 2-9, mask h200_sp55
#   sbatch --export=ALL,WMF_TMEAN_WINDOWS=3:8 julia_wave_tmean.sh  # other windows (own file names)

set -o pipefail   # a julia error fails the job (tee alone would hide it)
export PATH=/home/hchen54/.juliaup/bin${PATH:+:${PATH}}
export WMF_VARS=zeta WMF_STEPS=13
cd /home/hchen54/internalwave_julia
mkdir -p log_files
julia --project=. --heap-size-hint=6G wave_meanflow/wave_mean_flow.jl 2>&1 | tee log_files/wave_meanflow_tmean.log
