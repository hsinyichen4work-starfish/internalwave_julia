#!/bin/bash
# Rerun of everything that depends on p_n with the locally referenced heave correction (heave_K with ρ1 =
# rho_window, WMF_HEAVE_Q=local), output to <run>_q_correct next to the run folder (WMF_OUT_TAG). The folder holds
# symlinks to the outputs that do not depend on p_n (window means, B, N², modes, wave bands, bt parts, u_n, v_n,
# An1-2, Rn1-2, EC1, EC3) and copies of the mask files; p_n, An3-5, Rn3, EC2, TC, flux, AnRn_area, tmean, budget new.
# Chain: modal p (3 bands) -> An3-5, Rn3, EC2+TC+flux (30) -> budget (steps 12, 13, 16; h200, h500).
#   bash julia_wave_qcorrect.sh       (from sbatch_files/)
set -e
export WMF_RUN=design_1124_hycom_detide_2700 WMF_OUT_TAG=_q_correct WMF_P_HEAVE=1 WMF_HEAVE_Q=local
# term lists go in the environment, not in --export=ALL,X=a,b: sbatch splits --export on commas (only "a" arrives)
cd /home/hchen54/internalwave_julia/sbatch_files
j9=$(sbatch --parsable --array=6-8 --export=ALL julia_wave_modal.sh)
ja=$(WMF_AN_TERMS=An3,An4,An5 sbatch --parsable --mem=48G --dependency=afterok:$j9 --export=ALL julia_wave_an.sh)
jr=$(WMF_RN_TERMS=Rn3 sbatch --parsable --dependency=afterok:$j9 --export=ALL julia_wave_rn.sh)
je=$(WMF_EC_TERMS=EC2,TC sbatch --parsable --dependency=afterok:$j9 --export=ALL julia_wave_ec.sh)
jb=$(sbatch --parsable --dependency=afterok:$ja:$jr:$je --export=ALL julia_wave_budget.sh)
echo "modal p $j9, An $ja, Rn $jr, EC+flux $je, budget $jb"
