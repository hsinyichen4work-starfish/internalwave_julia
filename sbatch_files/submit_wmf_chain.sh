#!/bin/bash
# Submit the whole wave - mean flow chain (wave_meanflow/wave_mean_flow.jl steps 2-16) and the figures for one run,
# each stage starting when the ones it needs have finished (afterok). Run from sbatch_files/:
#   bash submit_wmf_chain.sh design_1124_hycom_detide_2700
# Resources are set for the 526 x 657 grid of the 1104 design (about 1.8x the 0801 grid, so ~2x its memory / time).
# Finished windows / files are skipped by every stage, so a failed stage can be resubmitted alone.
set -e
RUN=${1:?usage: bash submit_wmf_chain.sh <run>}
cd /home/hchen54/internalwave_julia/sbatch_files
E="--export=ALL,WMF_RUN=$RUN"   # values with commas go in the environment (WMF_STEPS=3,4 sub ...), not here
sub() { sbatch --parsable "$@"; }

# steps 2 (window means) + 5-6 (wave bands): zeta ubar vbar w temp salt rho | u v | rhoi (p_wave)
j1a=$(sub $E --array=0,1,2,5,6,7,8 --mem=16G --time=03:00:00 julia_wave_meanflow.sh)
# u, v, rhoi after the first array: their wave bands (step 5) need zeta_window
j1b=$(sub $E,WMF_HEAP=56G --array=3,4 --mem=64G --time=08:00:00 --dependency=afterok:$j1a julia_wave_meanflow.sh)
j1c=$(sub $E,WMF_HEAP=64G --array=9 --mem=72G --time=18:00:00 --dependency=afterok:$j1a julia_wave_meanflow.sh)
# steps 3-4 (B, N², modes) after the means of zeta, rho, temp, salt
j2=$(WMF_STEPS=3,4 sub $E,WMF_HEAP=28G --array=0 --mem=32G --time=06:00:00 --dependency=afterok:$j1a julia_wave_meanflow.sh)
# step 7 (barotropic part) after all bands
j3=$(sub $E,WMF_HEAP=10G --mem=12G --time=03:00:00 --dependency=afterok:$j1a:$j1b:$j1c julia_wave_bt.sh)
# step 9 (modal amplitudes) after the modes and the barotropic part
j4=$(sub $E,WMF_HEAP=20G --mem=24G --time=03:00:00 --dependency=afterok:$j2:$j3 julia_wave_modal.sh)
# steps 10 (An), 11 (Rn), 14-15 (EC, TC, flux, WI) after the modal amplitudes
j5=$(sub $E,WMF_HEAP=40G --mem=48G --time=04:00:00 --dependency=afterok:$j4 julia_wave_an.sh)
j6=$(sub $E,WMF_HEAP=26G --mem=32G --time=04:00:00 --dependency=afterok:$j4 julia_wave_rn.sh)
j7=$(sub $E,WMF_HEAP=17G --mem=20G --time=06:00:00 --dependency=afterok:$j4 julia_wave_ec.sh)
# steps 12, 13, 16 (mask + area integrals, time means, modal budget) for h200 and h500
j8=$(sub $E,WMF_HEAP=10G --mem=14G --time=10:00:00 --dependency=afterok:$j5:$j6:$j7 julia_wave_budget.sh)
# figures
j9=$(sub $E --dependency=afterok:$j8 julia_wave_plot_all.sh)

echo "run $RUN"
echo "  means+bands  $j1a (zeta ubar vbar w temp salt rho)  $j1b (u v)  $j1c (rhoi)"
echo "  B, N2, modes $j2"
echo "  barotropic   $j3"
echo "  modal        $j4"
echo "  An Rn EC     $j5  $j6  $j7"
echo "  budget       $j8"
echo "  figures      $j9"
