#= wave_mean_flow.jl
Hsin-Yi Chen, USM DMS
Wave - mean flow interaction in the ROMS runs.
Step 1 (this file so far): directory setup; next: read the variables and separate the background (mean / sub-tidal)
flow from the waves (tidal / internal-wave band).

Run picked with WMF_RUN (keys of RUNS below); default amazon_2700m_cmems_0801:
  amazon_2700m_cmems_0801   2700 m, CMEMS ini/bry + ERA5 + TPXO10 tides, 55-point sponge, 2022-08-01 -> 11-30
                            378 x 509 rho points, 128 s-levels (theta_s 6, theta_b 3, hc 250)
  design_1124_hycom_detide_2700   2700 m new design 1104 (526 x 657), HYCOM ini + detided bry, ERA5, TPXO10, rivers;
                            open W, N, E (south closed), 37-point sponge written as sponge_wrt (meanflowdata/sponge_wrt.nc,
                            joined from roms_rnd), 2022-08-02 -> 11-30

Input  (run_dir/after_joint, joined files; the per-tile files sit in run_dir itself):
  roms_his.*.nc   hourly snapshots (dt 3600 s), 4 records per file: zeta, ubar, vbar, u, v, w, omega, temp, salt,
                  rho, Akv, Akt, hbls   <- the only input used here
  (roms_avg.*.nc daily averages and roms_ext.*.done markers are not used)
Background / wave split in time windows:
  SPAN_START, SPAN_END   analysis span [start, end) (default 2022-09-15 -> 10-15, 30 days)
  VARS            his variables averaged (default zeta (ssh), ubar, vbar, u, v, w, temp, salt, rho)
  WINDOW_LENGTH   window length [h] (default 24*3 = 3 days)
  WINDOW_OVERLAP  fraction of a window shared with the next one, 0 <= overlap < 1:
                  0 = no overlap (step = window length), 0.5 = half (2-day window moves by 1 day);
                  1 = full overlap, taken as a running window that moves by one his record (1 h)
Output (out_dir):  run_dir/meanflowdata/L<len>h_ov<overlap>/<var>/<var>_win<NNN>_<t0>.nc   one window mean per file
Figures (fig_dir): figure/<run>/wave_meanflow
Small helper functions for this analysis live in this folder (wave_meanflow/), e.g. meanflow_window.jl.

Usage:
  julia --project=/home/hchen54/internalwave_julia wave_meanflow/wave_mean_flow.jl
  WMF_RUN=amazon_2700m_cmems_0801 julia --project=. --heap-size-hint=3G wave_meanflow/wave_mean_flow.jl
=#

using NCDatasets, Printf, Statistics, Dates, GibbsSeaWater, DSP

ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"   # lustre: don't lock files that other jobs may be reading
include("/home/hchen54/internalwave_julia/function/butter_filters.jl")   # bandpass_butter, lowhighpass_butter (Butterworth filtfilt)
include("/home/hchen54/internalwave_julia/function/load_all_hpc.jl")   # time_dir, records_by_file, data_load, zlevs3, uvp_masks, rho2u/v, ...
include("/home/hchen54/internalwave_julia/wave_meanflow/insitu_rho.jl")       # rhoi: in-situ density of the split EOS
include("/home/hchen54/internalwave_julia/wave_meanflow/meanflow_window.jl")   # helpers of this analysis (background / wave split)
include("/home/hchen54/internalwave_julia/wave_meanflow/buoyancy_n2.jl")       # buoyancy, n2_rho, n2_gsw, window_bn2
include("/home/hchen54/internalwave_julia/wave_meanflow/getting_modes.jl")     # column_modes, all_modes, window_modes
include("/home/hchen54/internalwave_julia/wave_meanflow/wave_perturb.jl")      # wave_owner; window_wave (3-D wave parts, checks only)
include("/home/hchen54/internalwave_julia/wave_meanflow/mode_projection.jl")   # s_stretch; window_project (later step: mode projections)
include("/home/hchen54/internalwave_julia/wave_meanflow/wave_bands.jl")        # steps 5-6: rho/u/v/zeta_wave -> hp28, bp9_15, hp9 bands
include("/home/hchen54/internalwave_julia/wave_meanflow/barotropic.jl")        # step 7: u_bt, v_bt, p_bt per band
include("/home/hchen54/internalwave_julia/wave_meanflow/baroclinic_modes.jl")  # steps 8-9: u_bc = u_wave − u_bt -> u_n, v_n, p_n
include("/home/hchen54/internalwave_julia/wave_meanflow/mode_check.jl")        # step 9.5: checks of steps 8-9 (bc depth mean, flux closure)
include("/home/hchen54/internalwave_julia/wave_meanflow/gradients.jl")         # prep for An / Rn: rho_spacing, hor_deriv, ddz_*, grad2d, mode0
include("/home/hchen54/internalwave_julia/wave_meanflow/Ans.jl")               # step 10: An terms (An1 .. An5)
include("/home/hchen54/internalwave_julia/wave_meanflow/Rns.jl")               # step 11: Rn terms (Rn1 ..)
include("/home/hchen54/internalwave_julia/wave_meanflow/ECs.jl")               # step 14: EC terms (EC1, EC2, EC3, TC)
include("/home/hchen54/internalwave_julia/wave_meanflow/Fns.jl")               # steps 15-16: flux, divergence, energy; modal budget
include("/home/hchen54/internalwave_julia/wave_meanflow/mask_terms.jl")        # step 12: mask (edge, sponge, shelf) + masked area integrals
include("/home/hchen54/internalwave_julia/wave_meanflow/time_mean_terms.jl")   # step 13: time mean of the An / Rn terms (windows 2-9)

# ============================================================================
# (0) directories
# ============================================================================
const BASE = "/expanse/lustre/projects/uso102/hchen54/"
const RUNS = Dict(
    "amazon_2700m_cmems_0801" => (fold = "amazon_2700m_cmems_0801",
                                  grid = BASE * "input/grid/roms_cmems_grd_2700m.nc",
                                  moor = BASE * "input/grid/roms_cmems_grd_2700m_mor_edata.nc",
                                  frc  = BASE * "input_cmems/frc_era5", frc_prefix = "roms_era5_frc_2700m_",   # surface forcing (τ for WI)
                                  sponge = 55, sponge_file = nothing),          # fixed 55-point band on all 4 sides
    "design_1124_hycom_detide_2700" => (fold = "design_1124_hycom_detide_2700",
                                  grid = BASE * "new_design_fix/roms_grd_2700m_1104.nc",
                                  moor = BASE * "new_design_fix/roms_grd_2700m_1104_mor_edata.nc",
                                  frc  = BASE * "new_design_fix/frc_era5", frc_prefix = "roms_era5_frc_2700m_1104_",
                                  sponge = 37, sponge_file = BASE * "design_1124_hycom_detide_2700/meanflowdata/sponge_wrt.nc"),
)

const RUN = get(ENV, "WMF_RUN", "amazon_2700m_cmems_0801")
haskey(RUNS, RUN) || error("WMF_RUN = $RUN, not one of $(sort(collect(keys(RUNS))))")
const cfg = RUNS[RUN]

const run_dir     = BASE * cfg.fold                        # run folder (per-tile output + logs)
const data_folder = joinpath(run_dir, "after_joint") * "/"  # joined roms_his / roms_avg files (input)
const grid_file   = cfg.grid                               # model grid (grid_file attribute of the output)
const moor_file   = cfg.moor                               # mooring locations
# WMF_OUT_TAG (default ""): output to <run>_<tag> next to the run folder (input still from the run folder), e.g.
# "_q_correct" for the locally referenced heave correction; shared inputs linked there by hand (see sbatch_files/
# julia_wave_qcorrect.sh)
const OUT_TAG     = get(ENV, "WMF_OUT_TAG", "")
const out_dir     = joinpath(BASE * cfg.fold * OUT_TAG, "meanflowdata")   # window means (background) of this analysis
const fig_dir     = BASE * "figure/$RUN$OUT_TAG/wave_meanflow"  # figures
const CHECK_DIR   = expanduser("~/figure_check/$RUN$OUT_TAG")   # copy of figures for checking; nothing = no copy

# input files and time axis (his only)
const HIS_PREFIX = "roms_his."   # hourly snapshots: waves + background
const DT_HIS     = 3600          # [s]
const t_ref      = DateTime(1994, 1, 1)   # ocean_time reference ("Time since 1994/01/01")
const SPAN_START = DateTime(2022, 9, 15)    # analysis span [SPAN_START, SPAN_END): 30 days
const SPAN_END   = DateTime(2022, 10, 15)

# background / wave split window
# his variables to average, in one run (the windows are found once); WMF_VARS="u,v" runs only those
# rhoi = in-situ density anomaly of the model's split EOS (insitu_rho.jl), computed from rho, temp, salt, zeta
const VARS = String.(split(get(ENV, "WMF_VARS", "zeta,ubar,vbar,u,v,w,temp,salt,rho,rhoi"), ","))
# density behind p_wave (steps 5b-9): WMF_RHO = "insitu" (default: rhoi, what the model's pressure gradient uses) or
# "rho1" (his rho alone, no compressible part: modal flux ~14% low in deep water, tests/test_insitu_rho.jl).
# B, N2rho (step 3) always use rho1 (rho_window); N2 is TEOS-10.
const RHO_EOS = get(ENV, "WMF_RHO", "insitu")
RHO_EOS in ("insitu", "rho1") || error("WMF_RHO = $RHO_EOS: use insitu or rho1")
const P_FROM = RHO_EOS == "insitu" ? "rhoi" : "rho"
const WINDOW_LENGTH  = 24 * 3     # [h] window length (3 days)
const WINDOW_OVERLAP = 0.0        # 0 = no overlap, 0.5 = half (2-day window moves 1 day), 1 = moves by one record

for (name, p) in (("run_dir", run_dir), ("data_folder", data_folder))
    isdir(p) || error("$name: no directory $p")
end
for (name, p) in (("grid_file", grid_file), ("moor_file", moor_file))
    isfile(p) || error("$name: no file $p")
end
mkpath(out_dir); mkpath(fig_dir)
CHECK_DIR === nothing || mkpath(CHECK_DIR)

println("run      ", RUN)
println("input    ", data_folder)
println("grid     ", grid_file)
println("output   ", out_dir)
println("figures  ", fig_dir)
println("density  ", RHO_EOS, " (p_wave from ", P_FROM, ")")

# ============================================================================
# (1) windows in the analysis span
# ============================================================================
win = window_setup(data_folder, VARS[1]; tstart = SPAN_START, tend = SPAN_END, window_length = WINDOW_LENGTH,
                   window_overlap = WINDOW_OVERLAP, prefix = HIS_PREFIX, dt = DT_HIS, t_ref)
println("$(win.nwin) windows")

# ============================================================================
# (2) window means (background), one file per window
# ============================================================================
# WMF_WINDOWS = "1:3" or "5" runs only those windows (e.g. split between jobs); default all
const WINDOWS  = haskey(ENV, "WMF_WINDOWS") ? vec(collect(eval(Meta.parse(ENV["WMF_WINDOWS"])))) : collect(1:win.nwin)
const mean_root = joinpath(out_dir, @sprintf("L%gh_ov%.2f", WINDOW_LENGTH, WINDOW_OVERLAP))   # one folder per variable
# WMF_STEPS = "2,5" runs only those sections (2 means, 3 B/N², 4 modes, 5-6 wave parts + bands, 7 barotropic part,
# 8-9 baroclinic part -> modal amplitudes, 9.5 mode checks, 10 An terms, 11 Rn terms, 12 mask + masked area integrals, 13 time mean);
# default all.
# Batch: the per-variable array runs "2" (each task its own variable), then "3,4" and "5" (per variable) after it.
const STEPS = parse.(Float64, split(get(ENV, "WMF_STEPS", "2,3,4,5,7,9"), ","))   # 9.5 (checks) only when asked
2 in STEPS && (mean_files = window_means(win, data_folder, mean_root, VARS; windows = WINDOWS, grid_file))   # done windows skipped

# ============================================================================
# (3) buoyancy B = -g rho / rho0 and N² of the window means (buoyancy_n2.jl)
# ============================================================================
# from the means of rho, temp, salt, zeta (section 2); B on rho points, N2 (TEOS-10) and N2rho (ROMS rho) on w points
# -> mean_root/B/, mean_root/N2/, mean_root/N2rho/, one file per window; done windows skipped
3 in STEPS && (bn2_files = window_bn2(win, mean_root; windows = WINDOWS, grid_file, his_file = joinpath(data_folder, win.td.files[1])))

# ============================================================================
# (4) vertical modes of each window from its N² (getting_modes.jl)
# ============================================================================
# W'' + (N²/c²) W = 0, W = 0 at bottom and surface, N² = TEOS-10 N2 of section 3, levels of the window mean zeta
# -> mean_root/modes<NMODE>/: c (cn), phi (φn: p, u, v on rho levels), Phi (Φn: w, displacement on w levels)
const NMODE = parse(Int, get(ENV, "WMF_NMODE", "10"))  # number of modes kept (WMF_NMODE=3 for the 3-mode set)
4 in STEPS && (mode_files = window_modes(win, mean_root; windows = WINDOWS, grid_file, his_file = joinpath(data_folder, win.td.files[1]),
                          nmode = NMODE))

# ============================================================================
# (5) wave parts at a fixed depth  +  (6) three frequency bands of them (wave_bands.jl)
# ============================================================================
# (5) var_wave = var − background at the record's depths (fixed z), every hourly record: rho_wave, u_wave, v_wave,
#     zeta_wave; no depth mean removed yet. Not saved: kept in memory one horizontal tile at a time.
# (6) each var_wave through a 4th-order Butterworth filtfilt over the whole span: hp28 (28 h high-pass),
#     bp9_15 (9-15 h band-pass), hp9 (9 h high-pass). Saved: mean_root/<var>_wave_<band>/, one file per window.
# Always the whole span (the filter needs the whole time series): WMF_WINDOWS does not apply here.
# WMF_BACKGROUND = "interp" (default: linear in time between the window means at the window centres, no steps at window
# edges) or "window" (the plain window mean U / V / rho_window / zeta_window; its steps every 3 days leak into the bands:
# tile test, within 12 h of a window edge the error was ~35% of the hp9 rms, ~21% hp28, ~10% bp9_15)
# rho / rhoi: the one named by WMF_RHO also gives p_wave (5b); the default runs only that one (rhoi_wave + p_wave)
const BAND_VARS  = haskey(ENV, "WMF_BAND_VARS") ? String.(split(ENV["WMF_BAND_VARS"], ",")) :
                   filter(v -> v in ("zeta", "u", "v") || v == P_FROM, VARS)
const BACKGROUND = get(ENV, "WMF_BACKGROUND", "interp")
const FILT_ORDER = 4
if 5 in STEPS || 6 in STEPS
    band_files = Dict(v => window_wave_bands(win, data_folder, mean_root; var = v, grid_file, order = FILT_ORDER,
                                             background = BACKGROUND, p_from = P_FROM) for v in BAND_VARS)
end

# ============================================================================
# (7) barotropic part (depth mean, mode 0) of each band (barotropic.jl)
# ============================================================================
# u_bt = (1/H) ∫ u_wave dz, v_bt alike, p_bt = ρ0 g zeta_wave + (1/H) ∫ p_wave dz, with Hz, H of each record, per band
# -> mean_root/<field>_bt_<band>/ (2-D per record). Baroclinic part not saved: u_bc = u_wave − u_bt when needed.
# WMF_BT_FIELDS = "u,v,p" (default) or a subset (batch: one field per task)
const BT_FIELDS = String.(split(get(ENV, "WMF_BT_FIELDS", "u,v,p"), ","))
if 7 in STEPS
    bt_files = Dict(f => window_bt(win, data_folder, mean_root; field = f, grid_file) for f in BT_FIELDS)
end

# ============================================================================
# (8) baroclinic part of each band: u_bc = u_wave − u_bt, v_bc = v_wave − v_bt,
#     p_bc = (p_wave + ρ0 g zeta_wave) − p_bt = p_wave − depth mean of p_wave (baroclinic_modes.jl)
# ============================================================================
# bc_record!: computed record by record inside step 9, not saved (would be ~630 GB). (1/H) ∫ u_bc dz = 0.
# The total wave pressure is p_wave + ρ0 g zeta_wave; p_bt is its depth mean, so the surface term cancels in p_bc.

# ============================================================================
# (9) projection of the baroclinic part on the modes of step 4 (baroclinic_modes.jl)
# ============================================================================
# u_n, v_n, p_n = (1/H) ∫ (u, v, p)_bc φn dz, n = 1..NMODE, every hourly record, per band, with the window's φn and
# the record's Hz, H; u_bc, v_bc moved to rho points first. -> mean_root/<f>_n_<band>/ (xi_rho, eta_rho, mode, time)
# plus <f>_nvar / <f>_bcvar: share of the baroclinic variance held by each mode. Flux of mode n = H p_n u_n.
# WMF_MODAL_FIELDS = "u,v,p" and WMF_MODAL_BANDS = "hp28,bp9_15,hp9" (defaults; batch: one field x band per task)
const MODAL_FIELDS = String.(split(get(ENV, "WMF_MODAL_FIELDS", "u,v,p"), ","))
const MODAL_BANDS  = [b for b in BANDS if b.name in split(get(ENV, "WMF_MODAL_BANDS", "hp28,bp9_15,hp9"), ",")]
# WMF_P_HEAVE = "1": p_n − Kn zeta_wave, the mode-n part of the barotropic heave of the mean density (heave_K,
# baroclinic_modes.jl; test: mode1_heave.jl). "0" (default): no correction, as the first runs.
const P_HEAVE = get(ENV, "WMF_P_HEAVE", "0") == "1" ? mean_name(P_FROM) : nothing
# WMF_HEAVE_Q = "insitu" (default, as the first heave runs): K from −∂z of the in-situ ρ̄; "local": the parcel's
# decompression removed (−∂zρ̄ − ∂ρ_is/∂dpth|TS, ≈ ρ0 N²/g; heave_compress.jl), needs WMF_RHO = insitu
const HEAVE_LOCAL = get(ENV, "WMF_HEAVE_Q", "insitu") == "local"
9 in STEPS && println("heave    ", P_HEAVE === nothing ? "none" : "$P_HEAVE, q $(HEAVE_LOCAL ? "local (decompression removed)" : "in-situ gradient")")
if 9 in STEPS
    modal_files = Dict("$(f)_n_$(b.name)" => window_modal(win, data_folder, mean_root; field = f, band = b, grid_file,
                                                         nmode = NMODE, windows = WINDOWS, heave = P_HEAVE, heave_local = HEAVE_LOCAL)
                       for f in MODAL_FIELDS for b in MODAL_BANDS)
end

# ============================================================================
# (9.5) mode checks (mode_check.jl), not in the default steps: WMF_STEPS=9.5 (reads all 3-D bands again)
# ============================================================================
# (1) |(1/H) ∫ f_bc dz| / rms(f_bc) ~ 0 for f = p, u, v, every column and record
# (2) energy flux ⟨∫ p_bc u_bc dz⟩ (and v) vs Σn H⟨p_n u_n⟩: differ only by the flux in modes > NMODE
# -> mean_root/modecheck_<band>/: flux maps per window + modecheck_<band>_summary.txt. WMF_MODAL_BANDS picks bands.
if 9.5 in STEPS
    check_files = Dict(b.name => window_mode_check(win, data_folder, mean_root; band = b, grid_file, nmode = NMODE,
                                                   windows = WINDOWS) for b in MODAL_BANDS)
end

# ============================================================================
# (10) wave - mean flow energy terms between modes m, n = 0..NMODE (Ans.jl; tools in gradients.jl)
# ============================================================================
# An1 = −ρ0 ⟨∫ un φn (U·∇)(um φm) dz⟩: advection of wave KE by the background U, V (anrn_matlab/An1.m)
# An2 = ρ0 ⟨um un + vm vn⟩ (1/cm²) ∫ N² W Φm φn dz: vertical advection by the background W (An2.m)
# An3 = −1/(ρ0 cm² cn²) ⟨pn (U·∇) pm⟩ ∫ N² Φm Φn dz: advection of wave APE by the background U, V (An3.m)
# An4 = −1/(ρ0 cm² cn²) ⟨pm pn⟩ ∫ W ∂z(N² Φm) Φn dz: vertical advection of wave APE by the background W (An4.m)
# An5 = 2⟨pm pn⟩/(ρ0 cm³ cn²) (∇cm·∫ U N² Φm Φn dz): APE advection through the horizontal change of cm (An5.m)
# per window mean, mode 0 = barotropic (u_bt, v_bt). -> mean_root/<term>_<band>/ (xi_rho, eta_rho, mode_m, mode_n) [W m-2]
# WMF_AN_TERMS = "An1,An2,An3,An4,An5" (default), WMF_MODAL_BANDS the bands, WMF_WINDOWS the windows. Needs steps 2, 3, 4, 7, 9.
const AN_TERM_LIST = String.(split(get(ENV, "WMF_AN_TERMS", "An1,An2,An3,An4,An5"), ","))
if 10 in STEPS
    an_files = Dict(b.name => window_An(win, data_folder, mean_root; band = b, terms = AN_TERM_LIST, grid_file,
                                        nmode = NMODE, windows = WINDOWS) for b in MODAL_BANDS)
end

# ============================================================================
# (11) wave - mean flow production terms between modes m, n = 0..NMODE (Rns.jl; driver window_An of Ans.jl)
# ============================================================================
# Rn1 = −ρ0 ⟨∫ u'·(u'·∇)U dz⟩: horizontal shear production by the background U, V (anrn_matlab/Rn1.m)
# Rn2 = −ρ0 ⟨∫ (u' Uz + v' Vz) w' dz⟩, w' = −Σ Φm ∇·(H um)/H: vertical shear production (Rn2.m)
# Rn3 = −(ρ0/N²) ⟨∫ b' u'·∇B dz⟩: buoyancy production by the background buoyancy gradient (Rn3.m)
# per window mean, mode 0 = barotropic. -> mean_root/<term>_<band>/ (xi_rho, eta_rho, mode_m, mode_n) [W m-2]
# WMF_RN_TERMS = "Rn1,Rn2,Rn3" (default), WMF_MODAL_BANDS the bands, WMF_WINDOWS the windows. Needs steps 2, 3, 4, 7, 9.
const RN_TERM_LIST = String.(split(get(ENV, "WMF_RN_TERMS", "Rn1,Rn2,Rn3"), ","))
if 11 in STEPS
    rn_files = Dict(b.name => window_Rn(win, data_folder, mean_root; band = b, terms = RN_TERM_LIST, grid_file,
                                        nmode = NMODE, windows = WINDOWS) for b in MODAL_BANDS)
end

# ============================================================================
# (12) mask of the An / Rn terms and their masked area integrals (mask_terms.jl)
# ============================================================================
# dropped: the outer edge (NaN already), the WMF_SPONGE-point sponge on the 4 open boundaries (55), the shelf h < WMF_HMIN
# (200 m, where 1/c^k blows up An3 - An5, Rn3). -> mean_root/mask/mask_h200_sp55.nc (mask, edge, sponge, shelf, h, dA) and
# mean_root/mask/AnRn_area_h200_sp55.nc (<term>_<band>_int [W], _mean [W m-2]; mode_m, mode_n, window). Needs steps 10, 11.
# terms of steps 12, 13 (term folders not present are skipped); the EC terms come from step 14
const MASK_TERMS = String.(split(get(ENV, "WMF_MASK_TERMS", "An1,An2,An3,An4,An5,Rn1,Rn2,Rn3,EC1,EC2,EC3,TC"), ","))
const SPONGE_PTS = parse(Int, get(ENV, "WMF_SPONGE", string(cfg.sponge)))   # run's sponge width (mask tag h<HMIN>_sp<SPONGE>)
const SPONGE_FILE = haskey(ENV, "WMF_SPONGE") && ENV["WMF_SPONGE"] != string(cfg.sponge) ? nothing : cfg.sponge_file   # sponge_wrt map, if the run wrote one
const HMIN_MASK  = parse(Float64, get(ENV, "WMF_HMIN", "200"))
if 12 in STEPS
    mask_files = window_mask_terms(win, mean_root; grid_file, sponge = SPONGE_PTS, sponge_file = SPONGE_FILE, hmin = HMIN_MASK, nmode = NMODE, terms = MASK_TERMS,
                                   bands = [b.name for b in MODAL_BANDS], windows = WINDOWS)
end

# ============================================================================
# (13) time mean of the An / Rn terms (time_mean_terms.jl)
# ============================================================================
# mean over WMF_TMEAN_WINDOWS (default 2:nwin-1 = windows 2-9; 1 and 10 dropped, filter edges of the 30-day span):
# mean maps -> mean_root/tmean/<term>_<band>_tmean_win02-09.nc (xi_rho, eta_rho, mode_m, mode_n), not masked, and
# the time mean ± std of step 12's masked area means -> mean_root/tmean/AnRn_area_tmean_win02-09_h200_sp55.nc.
# Needs steps 10, 11 (and 12 for the area means).
const TMEAN_WINDOWS = haskey(ENV, "WMF_TMEAN_WINDOWS") ? vec(collect(eval(Meta.parse(ENV["WMF_TMEAN_WINDOWS"])))) : collect(2:win.nwin-1)
if 13 in STEPS
    tmean_files = time_mean_terms(win, mean_root; windows = TMEAN_WINDOWS, nmode = NMODE, terms = MASK_TERMS, bands = [b.name for b in MODAL_BANDS],
                                  mask_tag = mask_tag(SPONGE_PTS, HMIN_MASK))
end

# ============================================================================
# (14) energy conversion terms between modes m, n = 0..NMODE (ECs.jl; driver window_An of Ans.jl)
# ============================================================================
# EC1 = −ρ0 C_nm ⟨um·un⟩ (KE coupling), EC2 = −Cp_nm ⟨pm pn⟩/(ρ0 cn²) (APE coupling), EC3 = −ρ0 ⟨qm un⟩·Uz_nm (three-way),
# TC = ⟨pn um⟩·T_nm − ⟨pm un⟩·T_mn (topographic conversion, antisymmetric; row 0 = generation). Siyanbola et al. Eq. 14.
# -> mean_root/<term>_<band>/ (xi_rho, eta_rho, mode_m, mode_n) [W m-2]. WMF_EC_TERMS, WMF_MODAL_BANDS, WMF_WINDOWS.
# Needs steps 2, 3, 4, 7, 9. Then step 12 again (MASK_TERMS has the EC terms) for their area integrals.
const EC_TERM_LIST = String.(split(get(ENV, "WMF_EC_TERMS", "EC1,EC2,EC3,TC"), ","))
if 14 in STEPS
    ec_files = Dict(b.name => window_EC(win, data_folder, mean_root; band = b, terms = EC_TERM_LIST, grid_file, nmode = NMODE,
                                        windows = WINDOWS) for b in MODAL_BANDS)
end

# ============================================================================
# (15) modal energy flux Fn = H⟨pn un⟩, its divergence (flux form) and the energy En (Fns.jl)
# ============================================================================
# -> mean_root/flux_<band>/flux_<band>_win<NNN>_<t0>.nc: Fx, Fy, divF, E, dEdt, WI (xi_rho, eta_rho, mode). Needs steps 2, 7, 9.
const WIND_WORK = get(ENV, "WMF_WIND", "1") == "1"   # WIn = <un τ> φn(0) in step 15 (0: left out)
if 15 in STEPS
    flux_files = Dict(b.name => window_flux(win, data_folder, mean_root; band = b, grid_file, nmode = NMODE,
                                            windows = WINDOWS, t_ref, frc_dir = WIND_WORK ? cfg.frc : nothing,
                                            frc_prefix = cfg.frc_prefix) for b in MODAL_BANDS)
end

# ============================================================================
# (16) mode-n budget over the mask: dEn/dt = −∇·Fn + An + Rn + ECn + WIn + Dn (Fns.jl)
# ============================================================================
# Σ_{m ≤ WMF_MRES} X[m, n] of every term from step 12's AnRn_area (run step 12 after step 14 so it has the EC terms);
# dE/dt within each window (step 15) -> mean_root/budget/budget_<band>_<mask>_M<M>.txt. Needs all windows of step 15.
const MRES = parse(Int, get(ENV, "WMF_MRES", "4"))
if 16 in STEPS
    budgets = Dict(b.name => modal_budget(win, mean_root; band = b, nmode = NMODE, mres = MRES,
                                          mask_tag = mask_tag(SPONGE_PTS, HMIN_MASK)) for b in MODAL_BANDS)
end
