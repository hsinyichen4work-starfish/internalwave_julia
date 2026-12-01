#!/bin/bash
#SBATCH --job-name=wmf_winavg
#SBATCH --account=uso102
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-1
#SBATCH --output=wmf_winavg_%A_%a.out
#SBATCH --error=wmf_winavg_%A_%a.err
# Fig 8 of wave_meanflow/wave_mean_plotting.jl: per-window maps (windows 2-9) of every An / Rn term and every mode pair
# 0..MMAX (self, sym, anti) -> figure/<run>/wave_meanflow/window_avg/<mask>/ and ~/figure_check/window_avg/<mask>/.
# Array index = mask: 0 h200_sp55, 1 h500_sp55.
#   sbatch julia_wave_plot_windowavg.sh
#   sbatch --array=1 --export=ALL,WMF_PLOT_TERMS=Rn2,Rn3 julia_wave_plot_windowavg.sh

set -o pipefail
export PATH=/home/hchen54/.juliaup/bin${PATH:+:${PATH}}
MASKS=(h200_sp55 h500_sp55)
export WMF_PLOT_MASK=${MASKS[$SLURM_ARRAY_TASK_ID]} WMF_PLOT_FIGS=windowavg
cd /home/hchen54/internalwave_julia
mkdir -p log_files
julia --project=. --heap-size-hint=12G wave_meanflow/wave_mean_plotting.jl 2>&1 | tee log_files/wave_meanflow_plot_windowavg_${WMF_PLOT_MASK}.log
