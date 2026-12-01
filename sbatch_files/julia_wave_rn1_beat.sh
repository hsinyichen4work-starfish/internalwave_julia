#!/bin/bash
#SBATCH --job-name=wmf_beat
#SBATCH --account=uso102
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=wmf_beat_%j.out
#SBATCH --error=wmf_beat_%j.err
# wave_meanflow/tests/test_rn1_beat.jl: Rn1 sym(2,1) = −2ρ0 T:S maps and the running integral along the beam.
#   sbatch julia_wave_rn1_beat.sh;  sbatch --export=ALL,WMF_PLOT_MASK=h500_sp55,WMF_BEAT_WINDOWS=4,5,9 julia_wave_rn1_beat.sh
set -o pipefail
export PATH=/home/hchen54/.juliaup/bin${PATH:+:${PATH}}
cd /home/hchen54/internalwave_julia
mkdir -p log_files
julia --project=. --heap-size-hint=20G wave_meanflow/tests/test_rn1_beat.jl 2>&1 | tee log_files/test_rn1_beat_${WMF_PLOT_MASK:-h200_sp55}.log
