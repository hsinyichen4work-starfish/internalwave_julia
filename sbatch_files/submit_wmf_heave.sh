#!/bin/bash
# Rerun the wave - mean flow chain from step 9 with the heave correction of p_n (WMF_P_HEAVE=1: p_n − Kn zeta_wave,
# heave_K in baroclinic_modes.jl; test: wave_meanflow/mode1_heave.jl). Only what depends on p_n is redone:
#   step 9 p (3 bands) -> An3-5 (10), Rn3 (11), EC2 + TC (14), flux / E (15) -> 12, 13, 16 (h200, h500) -> figures.
# The old outputs are moved (not deleted) to L72h_ov0.00_noheave/ first, so the stages do not skip them. Run from sbatch_files/:
#   bash submit_wmf_heave.sh design_1124_hycom_detide_2700
set -e
RUN=${1:?usage: bash submit_wmf_heave.sh <run>}
R=/expanse/lustre/projects/uso102/hchen54/$RUN/meanflowdata/L72h_ov0.00
OLD=${R}_noheave
cd /home/hchen54/internalwave_julia/sbatch_files

# old outputs aside
[ -e "$OLD" ] && { echo "$OLD exists: move it away first"; exit 1; }
mkdir -p $OLD/mask
for d in p_n_ An3_ An4_ An5_ Rn3_ EC2_ TC_ flux_; do
    for b in hp28 bp9_15 hp9; do [ -d $R/$d$b ] && mv $R/$d$b $OLD/; done
done
for d in tmean budget; do [ -d $R/$d ] && mv $R/$d $OLD/; done
mv $R/mask/AnRn_area_*.nc $OLD/mask/ 2>/dev/null || true
echo "old outputs -> $OLD"; ls $OLD

E="--export=ALL,WMF_RUN=$RUN,WMF_P_HEAVE=1"
sub() { sbatch --parsable "$@"; }
# step 9, p only (array tasks 6-8 = p x hp28, bp9_15, hp9)
j4=$(sub $E,WMF_HEAP=20G --array=6,7,8 --mem=24G --time=03:00:00 julia_wave_modal.sh)
# the terms with p_n (values with commas go in the environment)
j5=$(WMF_AN_TERMS=An3,An4,An5 sub $E,WMF_HEAP=40G --mem=48G --time=04:00:00 --dependency=afterok:$j4 julia_wave_an.sh)
j6=$(WMF_RN_TERMS=Rn3 sub $E,WMF_HEAP=26G --mem=32G --time=04:00:00 --dependency=afterok:$j4 julia_wave_rn.sh)
j7=$(WMF_EC_TERMS=EC2,TC sub $E,WMF_HEAP=17G --mem=20G --time=06:00:00 --dependency=afterok:$j4 julia_wave_ec.sh)
# steps 12, 13, 16 for h200 and h500, then the figures
j8=$(sub $E,WMF_HEAP=10G --mem=14G --time=10:00:00 --dependency=afterok:$j5:$j6:$j7 julia_wave_budget.sh)
j9=$(sub $E --dependency=afterok:$j8 julia_wave_plot_all.sh)

echo "run $RUN, heave correction"
echo "  modal p      $j4"
echo "  An Rn EC     $j5  $j6  $j7"
echo "  budget       $j8"
echo "  figures      $j9"
