#= ke_spectrum_area.jl
Area-averaged surface KE frequency spectra by depth class, from a SUB-subsampled grid (every SUB-th rho point in i, j).
Per point, as ke_spectrum_check.jl:
  - hourly u, v of roms_his.* at the top sigma level, averaged to the rho point, rotated to east / north with the grid angle
  - 2022-08-24 (after spin-up) to the last record of the run
  - record mean and linear trend removed
  - Welch: Hann, WMF_KE_SEG-day segments (default 15), 50 % overlap; and the whole record as one Hann segment
  - KE(f) = (S_u + S_v) / 2, one-sided [m² s⁻² / cpd]
Points kept: the point and its 4 neighbours wet (mask_rho, so the u, v points used are wet), not in the sponge or
on the outer edge (flags of meanflowdata/L72h_ov0.00/mask/mask_h200_sp<N>.nc).
Classes by h at the point: shelf h < 150 m, slope 150-3000 m, deep basin h > 3000 m.
Class spectrum: area-weighted (dA = 1/(pm pn)) mean of the point spectra; band: 25-75 % of the points (unweighted).
Parseval per class: ∫KE df vs the area-weighted mean of (var u + var v)/2.
Stage 1 (slow, reads every his file) writes the point spectra to
  BASE/<run>/meanflowdata/ke_spectrum/ke_spectrum_area_sub<SUB>.nc; stage 2 (plots) reads it.
Stage 1 is skipped when that file exists, unless WMF_KE_RECOMPUTE=1.
  WMF_RUN=design_1124_hycom_detide_2700 julia --project=. wave_meanflow/ke_spectrum_area.jl
  WMF_KE_SUB=10 WMF_KE_SEG=15 WMF_KE_RECOMPUTE=1 ...
Figure -> BASE/figure/<run>/wave_meanflow/ke_spectrum_area_sub<SUB>.png (+ .txt, + ~/figure_check).
=#
using NCDatasets, CairoMakie, Printf, Statistics, Dates, DSP
include("/home/hchen54/internalwave_julia/function/fig_setup.jl")        # figkw, figsave
include("/home/hchen54/internalwave_julia/function/plotting_fun.jl")     # topdown_axis, plot_curvilinear!
include("/home/hchen54/internalwave_julia/function/time_dir.jl")         # time_dir, records_by_file
ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"

const RUN       = get(ENV, "WMF_RUN", "design_1124_hycom_detide_2700")
const BASE      = "/expanse/lustre/projects/uso102/hchen54/"
const RUN_FILES = Dict(
    "amazon_2700m_cmems_0801" => (grid = BASE * "input/grid/roms_cmems_grd_2700m.nc", sponge = 55),
    "design_1124_hycom_detide_2700" => (grid = BASE * "new_design_fix/roms_grd_2700m_1104.nc", sponge = 37))
const GRID      = RUN_FILES[RUN].grid
const DATA      = BASE * "$RUN/after_joint/"
const MASK      = BASE * "$RUN/meanflowdata/L72h_ov0.00/mask/mask_h200_sp$(RUN_FILES[RUN].sponge).nc"
const OUT_DIR   = BASE * "$RUN/meanflowdata/ke_spectrum"
const fig_dir   = BASE * "figure/$RUN/wave_meanflow"
const CHECK_DIR = expanduser("~/figure_check/$RUN")
const TSTART    = DateTime(2022, 8, 24)                  # after spin-up
const SUB       = parse(Int, get(ENV, "WMF_KE_SUB", "10"))
const SEG_DAYS  = parse(Float64, get(ENV, "WMF_KE_SEG", "15"))
const RECOMPUTE = get(ENV, "WMF_KE_RECOMPUTE", "0") == "1"
const OUT_FILE  = joinpath(OUT_DIR, "ke_spectrum_area_sub$SUB.nc")
const CLASSES   = [("shelf", "shelf, h < 150 m", 0.0, 150.0), ("slope", "shelf break / slope, 150–3000 m", 150.0, 3000.0),
                   ("deep", "deep basin, h > 3000 m", 3000.0, Inf)]
const INK, INK2 = colorant"#1a1a1a", colorant"#6b6b6b"
const C_CL      = [colorant"#257de0", colorant"#f47230", colorant"#00b894"]   # categorical slots 1-3
const Ω         = 7.2921e-5
const SUP       = Dict(zip("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
const POW10     = (10.0 .^ (-9:1), ["10" * map(c -> SUP[c], string(k)) for k in -9:1])   # log-axis ticks 10⁻⁹ .. 10¹
const fs        = 24.0                                   # samples per day -> frequency in cpd

lon, lat, h, ang, mr, pm, pn = NCDataset(g -> (g["lon_rho"][:, :], g["lat_rho"][:, :], g["h"][:, :], g["angle"][:, :],
                                               g["mask_rho"][:, :], g["pm"][:, :], g["pn"][:, :]), GRID)
nx, ny = size(h)

function detrend(x)
    t = collect(1.0:length(x)); t .-= mean(t)
    x .- mean(x) .- t .* (sum(t .* (x .- mean(x))) / sum(t .^ 2))
end

# ---------------------------------------------------------------- stage 1: point spectra
function compute_points()
    sp, ed = NCDataset(d -> (d["sponge"].var[:, :] .== 1, d["edge"].var[:, :] .== 1), MASK)
    size(sp) == (nx, ny) || error("mask $(size(sp)) vs grid $((nx, ny))")
    wet(i, j) = all(==(1), mr[i-1:i+1, j]) && all(==(1), mr[i, j-1:j+1])
    P = [(i, j) for j in 1+SUB÷2:SUB:ny-1, i in 1+SUB÷2:SUB:nx-1 if i > 1 && j > 1 && wet(i, j) && !sp[i, j] && !ed[i, j]]
    np = length(P); ip = first.(P); jp = last.(P)
    @printf("sub %d: %d points (of %d on the subsampled grid)\n", SUB, np, length(1+SUB÷2:SUB:nx-1) * length(1+SUB÷2:SUB:ny-1))

    td = time_dir(DATA; tstart = TSTART)
    any(>(1), diff(td.steps)) && error("gaps in the record; the spectrum needs an even hourly series")
    N  = NCDataset(ds -> ds.dim["s_rho"], DATA * td.files[1])
    uE = Matrix{Float64}(undef, td.nt, np); vN = similar(uE)
    ca = [cos(ang[i, j]) for (i, j) in P]; sa = [sin(ang[i, j]) for (i, j) in P]
    t0 = time()
    for (c, (fi, recs)) in enumerate(records_by_file(td))
        u, v = NCDataset(ds -> (ds["u"].var[:, :, N, :], ds["v"].var[:, :, N, :]), DATA * td.files[fi])   # raw, whole top level
        for (k, n) in recs, p in 1:np
            i, j = ip[p], jp[p]
            ur = (u[i-1, j, k] + u[i, j, k]) / 2; vr = (v[i, j-1, k] + v[i, j, k]) / 2
            uE[n, p] = ur * ca[p] - vr * sa[p]
            vN[n, p] = ur * sa[p] + vr * ca[p]
        end
        c % 100 == 0 && @printf("  %d files read, %.0f s\n", c, time() - t0)
    end
    any(x -> abs(x) > 10, uE) && error("|u| > 10 m/s: fill or land values read")

    nseg = round(Int, SEG_DAYS * fs)
    fw = freq(welch_pgram(zeros(td.nt), nseg, nseg ÷ 2; fs, window = hanning))
    fp = freq(periodogram(zeros(td.nt); fs, window = hanning))
    EW = zeros(length(fw), np); EP = zeros(length(fp), np); KV = zeros(np); um = zeros(np); vm = zeros(np)
    Threads.@threads for p in 1:np
        ud = detrend(uE[:, p]); vd = detrend(vN[:, p])
        EW[:, p] = (power(welch_pgram(ud, nseg, nseg ÷ 2; fs, window = hanning)) .+ power(welch_pgram(vd, nseg, nseg ÷ 2; fs, window = hanning))) ./ 2
        EP[:, p] = (power(periodogram(ud; fs, window = hanning)) .+ power(periodogram(vd; fs, window = hanning))) ./ 2
        KV[p] = (var(ud) + var(vd)) / 2; um[p] = mean(uE[:, p]); vm[p] = mean(vN[:, p])
    end

    mkpath(OUT_DIR); isfile(OUT_FILE) && rm(OUT_FILE)
    NCDataset(OUT_FILE, "c"; attrib = ["title" => "surface KE spectra at subsampled points (ke_spectrum_area.jl)",
            "run" => RUN, "record" => "$(td.tdate[1]) .. $(td.tdate[end]), $(td.nt) hourly records", "level" => "s_rho = $N (top)",
            "method" => "u, v rotated to east/north; mean and linear trend removed; KE = (S_u + S_v)/2 one-sided [m2 s-2 / cpd]",
            "welch" => "Hann, $SEG_DAYS-day segments, 50% overlap", "subsample" => SUB, "created" => string(now())]) do ds
        defVar(ds, "i", ip, ("point",)); defVar(ds, "j", jp, ("point",))
        defVar(ds, "lon", [lon[q...] for q in P], ("point",)); defVar(ds, "lat", [lat[q...] for q in P], ("point",))
        defVar(ds, "h", [h[q...] for q in P], ("point",)); defVar(ds, "dA", [1 / (pm[q...] * pn[q...]) for q in P], ("point",))
        defVar(ds, "f_welch", fw, ("f_welch",); attrib = ["units" => "cpd"])
        defVar(ds, "f_rec", fp, ("f_rec",); attrib = ["units" => "cpd"])
        defVar(ds, "KE_welch", Float32.(EW), ("f_welch", "point"); attrib = ["units" => "m2 s-2 cpd-1"])
        defVar(ds, "KE_rec", Float32.(EP), ("f_rec", "point"); attrib = ["units" => "m2 s-2 cpd-1", "long_name" => "whole record, one Hann segment"])
        defVar(ds, "KE_var", KV, ("point",); attrib = ["units" => "m2 s-2", "long_name" => "(var u + var v)/2 of the detrended series"])
        defVar(ds, "u_mean", um, ("point",)); defVar(ds, "v_mean", vm, ("point",))
    end
    println("wrote ", OUT_FILE)
end
(RECOMPUTE || !isfile(OUT_FILE)) && compute_points()

# ---------------------------------------------------------------- stage 2: class averages
D = NCDataset(OUT_FILE) do ds
    (; i = ds["i"][:], j = ds["j"][:], lon = ds["lon"][:], lat = ds["lat"][:], h = ds["h"][:], dA = ds["dA"][:],
       fw = ds["f_welch"][:], fp = ds["f_rec"][:], EW = Float64.(ds["KE_welch"][:, :]), EP = Float64.(ds["KE_rec"][:, :]),
       KV = ds["KE_var"][:], record = ds.attrib["record"])
end
cls = [findfirst(c -> c[3] <= hh < c[4], CLASSES) for hh in D.h]
wmean(E, w) = E * w ./ sum(w)
S = map(eachindex(CLASSES)) do c
    k = findall(==(c), cls); w = D.dA[k]
    (n = length(k), k = k, W = wmean(D.EW[:, k], w), P = wmean(D.EP[:, k], w), KV = sum(D.KV[k] .* w) / sum(w),
     lo = [quantile(D.EW[f, k], 0.25) for f in eachindex(D.fw)], hi = [quantile(D.EW[f, k], 0.75) for f in eachindex(D.fw)],
     lat = sum(D.lat[k] .* w) / sum(w))
end

CONST  = [("O1", 24 / 25.819), ("K1", 24 / 23.934), ("M2", 24 / 12.4206), ("S2", 2.0), ("M4", 2 * 24 / 12.4206)]
finert(lat0) = 2Ω * sind(abs(lat0)) * 86400 / 2π
BANDS  = [("< 0.5 cpd", 0.0, 0.5), ("diurnal 0.8–1.2", 0.8, 1.2), ("semidiurnal 1.7–2.2", 1.7, 2.2), ("> 2.2 cpd", 2.2, 12.1)]
bandKE(f, E, f1, f2) = sum(E[(f .>= f1) .& (f .< f2)]) * (f[2] - f[1])
intE(f, E) = sum(E) * (f[2] - f[1])

mkpath(fig_dir); CHECK_DIR === nothing || mkpath(CHECK_DIR)
name = "ke_spectrum_area_sub$SUB"
open(joinpath(fig_dir, name * ".txt"), "w") do io
    for out in (stdout, io)
        @printf(out, "%s: surface KE spectra, every %d-th rho point, %s; Welch %.0f-day Hann (df %.4f cpd)\n",
                RUN, SUB, D.record, SEG_DAYS, D.fw[2] - D.fw[1])
        @printf(out, "%d points; area-weighted class means\n", length(D.h))
        for (c, cl) in enumerate(CLASSES)
            s = S[c]
            @printf(out, "\n%s (%s): %d points, mean lat %.2f N (f = %.3f cpd)\n", cl[1], cl[2], s.n, s.lat, finert(s.lat))
            @printf(out, "  Parseval: mean (var u + var v)/2 = %.5f m²/s²; ∫KE df Welch %.5f (%.1f %%), whole record %.5f (%.1f %%)\n",
                    s.KV, intE(D.fw, s.W), 100 * intE(D.fw, s.W) / s.KV, intE(D.fp, s.P), 100 * intE(D.fp, s.P) / s.KV)
            for (bn, f1, f2) in BANDS
                b = bandKE(D.fw, s.W, f1, f2); @printf(out, "  %-22s %.5f m²/s²  (%.1f %% of ∫KE df)\n", bn, b, 100 * b / intE(D.fw, s.W))
            end
            for (cn, fc) in CONST
                @printf(out, "  %-3s %.3f cpd: KE %.3e m²s⁻²/cpd\n", cn, fc, s.W[argmin(abs.(D.fw .- fc))])
            end
        end
    end
end

# ---------------------------------------------------------------- figure
fig = Figure(; figkw(18, 15)..., backgroundcolor = :white)
Label(fig[0, 1:3], "Area-averaged surface KE frequency spectra by depth class"; halign = :left, font = :bold, fontsize = 11)
Label(fig[1, 1:3], @sprintf("%s; hourly top σ-level u, v (east/north), %s\n", RUN, replace(D.record, "T00:00:00" => "")) *
      @sprintf("every %d-th rho point (%d points, sponge excluded); per point: mean and linear trend removed, KE = (S_u + S_v)/2\n", SUB, length(D.h)) *
      @sprintf("Welch, Hann, %.0f-day segments, 50%% overlap\nline: area-weighted class mean;  band: 25–75 %% of the points;  dotted: f at the class mean latitude", SEG_DAYS);
      halign = :left, justification = :left, fontsize = 8, color = INK2)

axE = Axis(fig[2, 1:2]; title = "(a) KE spectrum", titlealign = :left, titlesize = 10, xscale = log10, yscale = log10,
           xlabel = "frequency [cpd]", ylabel = "KE [m² s⁻² / cpd]", xgridcolor = (:black, 0.06), ygridcolor = (:black, 0.06),
           rightspinevisible = false, topspinevisible = false, leftspinecolor = INK2, bottomspinecolor = INK2,
           xticks = [0.1, 0.2, 0.5, 1, 2, 4, 8], xtickformat = v -> string.(v), yticks = POW10)
kf = D.fw .> 0
for (c, cl) in enumerate(CLASSES)
    band!(axE, D.fw[kf], S[c].lo[kf], S[c].hi[kf]; color = (C_CL[c], 0.15))
end
for (c, cl) in enumerate(CLASSES)
    lines!(axE, D.fw[kf], S[c].W[kf]; color = C_CL[c], linewidth = 1.6, label = "$(cl[2]) ($(S[c].n))")
    vlines!(axE, [finert(S[c].lat)]; color = (C_CL[c], 0.6), linewidth = 0.8, linestyle = :dot)
end
ymax = maximum(maximum(S[c].hi[kf]) for c in eachindex(CLASSES))
for (cn, fc) in CONST
    vlines!(axE, [fc]; color = (:black, 0.25), linewidth = 0.6, linestyle = :dash)
end
for (lab, fc, al) in (("O1", CONST[1][2], :right), ("K1", CONST[2][2], :left), ("M2", CONST[3][2], :right),
                      ("S2", CONST[4][2], :left), ("M4", CONST[5][2], :center))
    text!(axE, fc, ymax * 3; text = lab, align = (al, :bottom), fontsize = 7, color = INK2, offset = (al == :right ? -1 : al == :left ? 1 : 0, 0))
end
xlims!(axE, 1 / SEG_DAYS, 12); ylims!(axE, nothing, ymax * 12)
axislegend(axE; position = :lb, framevisible = false, labelsize = 8, patchsize = (16, 6))

axm = topdown_axis(fig[2, 3]; title = "(b) points by class", titlealign = :left, titlesize = 10, xticklabelsize = 7.5,
                   yticklabelsize = 7.5, xlabel = "", ylabel = "")
plot_curvilinear!(axm, lon, lat, ifelse.(mr .== 1, -h, NaN); colormap = cgrad([colorant"#9a9a9a", colorant"#f2f2f2"]),
                  colorrange = (-5000, 0), nan_color = colorant"#d8cfc0")
contour!(axm, lon, lat, h; levels = [150, 3000], color = (:black, 0.5), linewidth = 0.5)
for (c, cl) in enumerate(CLASSES)
    scatter!(axm, D.lon[S[c].k], D.lat[S[c].k]; color = C_CL[c], markersize = 3.5, strokewidth = 0)
end

axb = Axis(fig[3, 1:3]; title = "(c) KE per frequency band (∫KE df, class mean)", titlealign = :left, titlesize = 10,
           yscale = log10, yticks = POW10, ylabel = "m² s⁻²", xticks = (1:length(BANDS), first.(BANDS)), xgridvisible = false,
           ygridcolor = (:black, 0.06), rightspinevisible = false, topspinevisible = false, leftspinecolor = INK2, bottomspinecolor = INK2)
nb, ncl = length(BANDS), length(CLASSES); wbar = 0.8 / ncl
vals = [bandKE(D.fw, S[c].W, b[2], b[3]) for b in BANDS, c in 1:ncl]
for c in 1:ncl
    xb = (1:nb) .+ (c - (ncl + 1) / 2) * wbar
    barplot!(axb, xb, vals[:, c]; width = wbar, color = C_CL[c], fillto = 1e-5, strokecolor = :white, strokewidth = 1)
    text!(axb, xb, vals[:, c]; text = [@sprintf("%.1e", v) for v in vals[:, c]], align = (:center, :bottom), fontsize = 6.5,
          color = INK2, offset = (0, 2))
end
ylims!(axb, 1e-5, 3 * maximum(vals))
colsize!(fig.layout, 3, Relative(0.32)); rowsize!(fig.layout, 2, Relative(0.55)); rowgap!(fig.layout, 4); colgap!(fig.layout, 8)

figsave(joinpath(fig_dir, name * ".png"), fig)
CHECK_DIR === nothing || cp(joinpath(fig_dir, name * ".png"), joinpath(CHECK_DIR, name * ".png"); force = true)
println("saved ", joinpath(fig_dir, name * ".png"))
