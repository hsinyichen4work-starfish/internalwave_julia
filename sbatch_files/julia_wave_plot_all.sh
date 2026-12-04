#!/bin/bash
#SBATCH --job-name=wmf_plot
#SBATCH --account=uso102
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=wmf_plot_%j.out
#SBATCH --error=wmf_plot_%j.err
# wave_meanflow/wave_mean_plotting.jl: all figures of a run (WMF_RUN) for band WMF_PLOT_BAND (default bp9_15), for the
# masks h200 and h500 with the run's sponge (h<HMIN>_sp<N>). windowavg (200 figures) is not included.
# Figures -> figure/<run>/wave_meanflow/ and ~/figure_check/<run>/.
#   sbatch --export=ALL,WMF_RUN=design_1124_hycom_detide_2700 julia_wave_plot_all.sh
set -o pipefail
export PATH=/home/hchen54/.juliaup/bin${PATH:+:${PATH}}
export WMF_RUN=${WMF_RUN:-amazon_2700m_cmems_0801}
export WMF_PLOT_BAND=${WMF_PLOT_BAND:-bp9_15} WMF_DECOMP_VARIANTS=${WMF_DECOMP_VARIANTS:-base,anall,keape}
FIGS=${WMF_PLOT_FIGS:-bar,time,map,matrix,rnmodes,rnmodestime,rn2windows,decomp,barparts,modeamp,budgetbars,budgetwin,tcmap,tcmode1,tcmode1win,fractab}
SP=$(ls /expanse/lustre/projects/uso102/hchen54/$WMF_RUN/meanflowdata/L72h_ov0.00/mask/ | grep -oE 'mask_h200_sp[0-9]+' | head -1 | sed 's/mask_h200_//')
cd /home/hchen54/internalwave_julia
LOGD=log_files/$WMF_RUN; mkdir -p $LOGD
for HM in ${WMF_HMINS:-200 500}; do   # WMF_HMINS="0" for other masks
    WMF_PLOT_MASK=h${HM}_${SP} WMF_PLOT_FIGS=$FIGS julia --project=. --heap-size-hint=${WMF_HEAP:-20G} wave_meanflow/wave_mean_plotting.jl 2>&1 \
        | tee $LOGD/wave_meanflow_plot_${WMF_PLOT_BAND}_h${HM}.log || exit 1
done
