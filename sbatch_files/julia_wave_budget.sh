#!/bin/bash
#SBATCH --job-name=wmf_budget
#SBATCH --account=uso102
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=05:00:00
#SBATCH --output=wmf_budget_%j.out
#SBATCH --error=wmf_budget_%j.err
# After julia_wave_ec.sh: step 12 again (area integrals now with EC1-3, TC), step 13 (time means), step 16 (mode budget),
# for the h200_sp55 and h500_sp55 masks, all bands.
#   jid=$(sbatch --parsable julia_wave_ec.sh); sbatch --dependency=afterok:$jid julia_wave_budget.sh

set -o pipefail
export PATH=/home/hchen54/.juliaup/bin${PATH:+:${PATH}}
export WMF_VARS=zeta WMF_STEPS=${WMF_STEPS:-12,13,16}   # WMF_STEPS=12,16 for extra masks (13 writes mask-independent maps)
cd /home/hchen54/internalwave_julia
LOGD=log_files/${WMF_RUN:-amazon_2700m_cmems_0801}${WMF_OUT_TAG}; mkdir -p $LOGD   # logs per run
for HM in ${WMF_HMINS:-200 500}; do   # WMF_HMINS="0" for other masks
    WMF_HMIN=$HM julia --project=. --heap-size-hint=${WMF_HEAP:-9G} wave_meanflow/wave_mean_flow.jl 2>&1 | tee $LOGD/wave_meanflow_budget_h${HM}.log || exit 1
done
