#= ke_spectrum_check.jl
Surface KE frequency spectrum at single points (a first look before doing maps).
  - hourly u, v of roms_his.* at the top sigma level (s_rho = N), averaged to the rho point
  - rotated from grid (xi, eta) to true east / north with the grid angle:
        u_E = u cos(a) - v sin(a),   v_N = u sin(a) + v cos(a)
  - longest clean record: 2022-08-24 (after spin-up) to the last record of the run
  1. remove the record mean and linear trend of u_E, v_N (the mean NBC would dominate the lowest frequencies)
  2. Welch: Hann, WMF_KE_SEG-day segments (default 15, df ~ 0.07 cpd), 50 % overlap: smooth, separates D1 / D2 / higher
     bands but not M2 from S2; the whole record as one Hann segment (faint) resolves the constituents, noisier
  3. KE(f) = (S_u + S_v) / 2, one-sided [m² s⁻² / cpd]
  4. Parseval check: ∫KE df vs (var u + var v) / 2 of the detrended series, printed for both estimates
  - rotary spectra of w = u_E + i v_N (CW: f < 0, CCW: f > 0) are written to the .txt as well
Points (fixed here):
  french  the French mooring of the mooring file (45.13 W, 3.95 N)
  slope   the SSH point of plot_ssh_windows.jl (312.35 E, 3.02 N, h ~ 950 m)
  WMF_RUN=design_1124_hycom_detide_2700 julia --project=. wave_meanflow/ke_spectrum_check.jl
Figure -> BASE/figure/<run>/wave_meanflow/ke_spectrum_check.png (+ .txt, + ~/figure_check).
=#
using NCDatasets, CairoMakie, Printf, Statistics, Dates, DSP
include("/home/hchen54/internalwave_julia/function/fig_setup.jl")        # figkw, figsave
include("/home/hchen54/internalwave_julia/function/plotting_fun.jl")     # topdown_axis, plot_curvilinear!
include("/home/hchen54/internalwave_julia/function/time_dir.jl")         # time_dir, records_by_file
include("/home/hchen54/internalwave_julia/function/mooring_transect.jl") # read_moorings
ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"

const RUN       = get(ENV, "WMF_RUN", "design_1124_hycom_detide_2700")
const BASE      = "/expanse/lustre/projects/uso102/hchen54/"
const RUN_FILES = Dict(
    "amazon_2700m_cmems_0801" => (grid = BASE * "input/grid/roms_cmems_grd_2700m.nc", moor = BASE * "input/grid/roms_cmems_grd_2700m_mor_edata.nc"),
    "design_1124_hycom_detide_2700" => (grid = BASE * "new_design_fix/roms_grd_2700m_1104.nc", moor = BASE * "new_design_fix/roms_grd_2700m_1104_mor_edata.nc"))
const GRID      = RUN_FILES[RUN].grid
const DATA      = BASE * "$RUN/after_joint/"
const fig_dir   = BASE * "figure/$RUN/wave_meanflow"
const CHECK_DIR = expanduser("~/figure_check/$RUN")
const TSTART    = DateTime(2022, 8, 24)                  # after spin-up
const SEG_DAYS  = parse(Float64, get(ENV, "WMF_KE_SEG", "15"))
const INK, INK2 = colorant"#1a1a1a", colorant"#6b6b6b"
const C_PT      = [colorant"#257de0", colorant"#f47230"]  # categorical slots 1, 2
const Ω         = 7.2921e-5

# ---------------------------------------------------------------- points
mn, mx, my = read_moorings(RUN_FILES[RUN].moor)
kf = findfirst(==("french"), mn); kf === nothing && error("no french mooring in $(RUN_FILES[RUN].moor)")
PTS = [(name = "french", lon = mod(mx[kf], 360), lat = my[kf], txt = "French mooring"),
       (name = "slope",  lon = 312.35,           lat = 3.02,   txt = "slope SSH point")]

lon, lat, h, ang, mr = NCDataset(g -> (g["lon_rho"][:, :], g["lat_rho"][:, :], g["h"][:, :], g["angle"][:, :], g["mask_rho"][:, :]), GRID)
function nearest(lon0, lat0)
    d2 = ((lon .- lon0) .* cosd(lat0)) .^ 2 .+ (lat .- lat0) .^ 2
    Tuple(argmin(d2))
end
IJ = [nearest(p.lon, p.lat) for p in PTS]
for ((i, j), p) in zip(IJ, PTS)        # rho i is between u[i-1] and u[i], rho j between v[j-1] and v[j]: those are wet
    all(==(1), mr[i-1:i+1, j]) && all(==(1), mr[i, j-1:j+1]) || error("$(p.name): rho ($i, $j) or a neighbour is land")
end

td = time_dir(DATA; tstart = TSTART)
any(>(1), diff(td.steps)) && error("gaps in the record; the spectrum needs an even hourly series")
N  = NCDataset(ds -> ds.dim["s_rho"], DATA * td.files[1])

# ---------------------------------------------------------------- hourly surface u, v at the points
uE = fill(NaN, td.nt, length(PTS)); vN = fill(NaN, td.nt, length(PTS))
for (fi, recs) in records_by_file(td)
    NCDataset(DATA * td.files[fi]) do ds
        for (p, (i, j)) in enumerate(IJ)
            u = ds["u"].var[i-1:i, j, N, :]; v = ds["v"].var[i, j-1:j, N, :]        # raw (no fill decoding)
            for (k, n) in recs
                ur = (u[1, k] + u[2, k]) / 2; vr = (v[1, k] + v[2, k]) / 2
                a  = ang[i, j]
                uE[n, p] = ur * cos(a) - vr * sin(a)
                vN[n, p] = ur * sin(a) + vr * cos(a)
            end
        end
    end
end
any(isnan, uE) && error("$(count(isnan, uE)) records missing")
any(x -> abs(x) > 10, uE) && error("|u| > 10 m/s: fill values read")

# ---------------------------------------------------------------- spectra (frequency in cpd)
fs   = 24.0                                                     # samples per day
nseg = round(Int, SEG_DAYS * fs)
# 1. mean and linear trend (least squares over the record)
function detrend(x)
    t = collect(1.0:length(x)); t .-= mean(t)
    x .- mean(x) .- t .* (sum(t .* (x .- mean(x))) / sum(t .^ 2))
end
uD = mapslices(detrend, uE; dims = 1); vD = mapslices(detrend, vN; dims = 1)
# 2-3. Welch (15-day Hann segments) and whole-record Hann periodogram; KE = (S_u + S_v) / 2
spec(x)  = welch_pgram(x, nseg, nseg ÷ 2; fs, window = hanning)
pgram(x) = periodogram(x; fs, window = hanning)
W  = [let su = spec(uD[:, p]), sv = spec(vD[:, p]); (f = freq(su), E = (power(su) .+ power(sv)) ./ 2) end for p in eachindex(PTS)]
P  = [let su = pgram(uD[:, p]), sv = pgram(vD[:, p]); (f = freq(su), E = (power(su) .+ power(sv)) ./ 2) end for p in eachindex(PTS)]
R  = [let s = spec(complex.(uD[:, p], vD[:, p])); (f = freq(s), S = power(s)) end for p in eachindex(PTS)]   # rotary, two-sided
# 4. Parseval: ∫KE df vs (var u + var v) / 2
intE(s) = sum(s.E) * (s.f[2] - s.f[1])
KEvar   = [(var(uD[:, p]) + var(vD[:, p])) / 2 for p in eachindex(PTS)]
# a Hann estimate integrates to the Hann-WEIGHTED variance Σw²x²/Σw² (= the plain variance only if the series is stationary);
# the rectangular whole-record periodogram integrates to the plain variance exactly (the normalisation check)
wvar(x, w) = sum(w .^ 2 .* x .^ 2) / sum(w .^ 2)
segs    = 1:(nseg ÷ 2):(td.nt - nseg + 1)
KEwel   = [mean((wvar(uD[r, p], hanning(nseg)) + wvar(vD[r, p], hanning(nseg))) / 2 for r in (k:k+nseg-1 for k in segs)) for p in eachindex(PTS)]
KEhann  = [(wvar(uD[:, p], hanning(td.nt)) + wvar(vD[:, p], hanning(td.nt))) / 2 for p in eachindex(PTS)]
KErect  = [let su = periodogram(uD[:, p]; fs), sv = periodogram(vD[:, p]; fs)
               sum(power(su) .+ power(sv)) / 2 * (freq(su)[2] - freq(su)[1]) end for p in eachindex(PTS)]

# constituents and f at each point [cpd]
CONST = [("O1", 24 / 25.819), ("K1", 24 / 23.934), ("M2", 24 / 12.4206), ("S2", 2.0), ("M4", 2 * 24 / 12.4206)]
finert(lat0) = 2Ω * sind(abs(lat0)) * 86400 / 2π

# band KE [m² s⁻²] from the Welch spectrum: ∫E df over a band
bandKE(s, f1, f2) = (df = s.f[2] - s.f[1]; sum(s.E[(s.f .>= f1) .& (s.f .< f2)]) * df)
BANDS = [("subinertial-ish < 0.5 cpd", 0.0, 0.5), ("diurnal 0.8-1.2", 0.8, 1.2), ("semidiurnal 1.7-2.2", 1.7, 2.2),
         ("supertidal > 2.2", 2.2, 12.0)]

mkpath(fig_dir); CHECK_DIR === nothing || mkpath(CHECK_DIR)
open(joinpath(fig_dir, "ke_spectrum_check.txt"), "w") do io
    for out in (stdout, io)
        @printf(out, "%s: hourly top-level (s_rho = %d) u, v rotated to east/north, %s .. %s (%d h, %.1f days)\n",
                RUN, N, td.tdate[1], td.tdate[end], td.nt, td.nt / 24)
        @printf(out, "Welch: Hann, %.0f-day segments, 50%% overlap (df = %.4f cpd)\n", SEG_DAYS, W[1].f[2] - W[1].f[1])
        for (p, ((i, j), pt)) in enumerate(zip(IJ, PTS))
            @printf(out, "\n%s (%s): grid i %d j %d, %.3f E %.3f N, h %.0f m, angle %.1f deg, f = %.3f cpd (%.1f days)\n",
                    pt.name, pt.txt, i, j, lon[i, j], lat[i, j], h[i, j], rad2deg(ang[i, j]), finert(lat[i, j]), 1 / finert(lat[i, j]))
            @printf(out, "  mean u_E %.3f, v_N %.3f m/s; trend u_E %+.4f, v_N %+.4f m/s per 30 days\n", mean(uE[:, p]), mean(vN[:, p]),
                    (uE[end, p] - uD[end, p] - uE[1, p] + uD[1, p]) / (td.nt - 1) * 720, (vN[end, p] - vD[end, p] - vN[1, p] + vD[1, p]) / (td.nt - 1) * 720)
            @printf(out, "  Parseval: (var u + var v)/2 = %.5f m²/s²; rectangular whole-record ∫KE df = %.5f (%.1f %%: normalisation)\n",
                    KEvar[p], KErect[p], 100 * KErect[p] / KEvar[p])
            @printf(out, "            Welch ∫KE df %.5f = %.1f %% of the variance, %.1f %% of its Hann-weighted variance %.5f\n",
                    intE(W[p]), 100 * intE(W[p]) / KEvar[p], 100 * intE(W[p]) / KEwel[p], KEwel[p])
            @printf(out, "            whole-record Hann ∫KE df %.5f = %.1f %% of the variance, %.1f %% of its Hann-weighted variance %.5f\n",
                    intE(P[p]), 100 * intE(P[p]) / KEvar[p], 100 * intE(P[p]) / KEhann[p], KEhann[p])
            for (bn, f1, f2) in BANDS; @printf(out, "  %-28s %.4f m²/s²\n", bn, bandKE(W[p], f1, f2)); end
            for (cn, fc) in CONST
                k = argmin(abs.(R[p].f .- fc)); km = argmin(abs.(R[p].f .+ fc))
                @printf(out, "  %-3s %.3f cpd: E %.3e, rotary CCW %.3e, CW %.3e m²s⁻²/cpd\n", cn, fc,
                        W[p].E[argmin(abs.(W[p].f .- fc))], R[p].S[k], R[p].S[km])
            end
        end
    end
end

# ---------------------------------------------------------------- figure
x = Dates.value.(td.tdate .- td.tdate[1]) ./ 86_400_000
fig = Figure(; figkw(18, 16)..., backgroundcolor = :white)
Label(fig[0, 1:2], "Surface KE frequency spectrum at two points"; halign = :left, font = :bold, fontsize = 11)
Label(fig[1, 1:2], @sprintf("%s; hourly roms_his u, v at the top σ-level, rotated to east/north;\n%s – %s (%.0f days); ",
                            RUN, Dates.format(td.tdate[1], "yyyy-mm-dd"), Dates.format(td.tdate[end], "yyyy-mm-dd"), td.nt / 24) *
      @sprintf("KE = (S_u + S_v)/2, mean and linear trend removed\nWelch, Hann, %.0f-day segments, 50%% overlap (faint: whole record as one Hann segment); dotted: f at each point", SEG_DAYS);
      halign = :left, justification = :left, fontsize = 8, color = INK2)

Legend(fig[2, 1:2], [LineElement(color = C_PT[1]), LineElement(color = C_PT[2])], ["u (east)", "v (north)"];
       orientation = :horizontal, halign = :right, tellwidth = false, framevisible = false, labelsize = 8, patchsize = (16, 6), padding = (0, 0, 0, 0))
axs = [Axis(fig[2 + p, 1:2]; title = "($('a' + p - 1)) $(PTS[p].txt): surface velocity", titlealign = :left, titlesize = 10,
            ylabel = "m/s", xlabel = p == length(PTS) ? "days since $(Dates.format(td.tdate[1], "yyyy-mm-dd"))" : "",
            xgridvisible = false, ygridcolor = (:black, 0.08), rightspinevisible = false, topspinevisible = false,
            leftspinecolor = INK2, bottomspinecolor = INK2) for p in eachindex(PTS)]
for (p, ax) in enumerate(axs)
    lines!(ax, x, uE[:, p]; color = C_PT[1], linewidth = 0.6, label = "u (east)")
    lines!(ax, x, vN[:, p]; color = C_PT[2], linewidth = 0.6, label = "v (north)")
    xlims!(ax, 0, x[end])
end
linkxaxes!(axs...)

np = length(PTS) + 3
axE = Axis(fig[np, 1]; title = "($('a' + np - 3)) KE spectrum", titlealign = :left, titlesize = 10, xscale = log10, yscale = log10,
           xlabel = "frequency [cpd]", ylabel = "KE [m² s⁻² / cpd]", xgridcolor = (:black, 0.06), ygridcolor = (:black, 0.06),
           rightspinevisible = false, topspinevisible = false, leftspinecolor = INK2, bottomspinecolor = INK2,
           xticks = [0.1, 0.2, 0.5, 1, 2, 4, 8], xtickformat = v -> string.(v))
for p in eachindex(PTS)
    k = P[p].f .> 0; lines!(axE, P[p].f[k], P[p].E[k]; color = (C_PT[p], 0.3), linewidth = 0.5)
end
for p in eachindex(PTS)
    k = W[p].f .> 0; lines!(axE, W[p].f[k], W[p].E[k]; color = C_PT[p], linewidth = 1.5, label = PTS[p].txt)
end
ymax = maximum(maximum(W[p].E[2:end]) for p in eachindex(PTS))
for (cn, fc) in CONST
    vlines!(axE, [fc]; color = (:black, 0.25), linewidth = 0.6, linestyle = :dash)
end
for (lab, fc, al) in (("O1", CONST[1][2], :right), ("K1", CONST[2][2], :left), ("M2", CONST[3][2], :right),
                      ("S2", CONST[4][2], :left), ("M4", CONST[5][2], :center))       # pairs pushed apart
    text!(axE, fc, ymax * 3; text = lab, align = (al, :bottom), fontsize = 7, color = INK2,
          offset = (al == :right ? -1 : al == :left ? 1 : 0, 0))
end
for (p, pt) in enumerate(PTS)
    vlines!(axE, [finert(lat[IJ[p]...])]; color = (C_PT[p], 0.6), linewidth = 0.8, linestyle = :dot)
end
text!(axE, finert(lat[IJ[1]...]), ymax * 3; text = "f", align = (:center, :bottom), fontsize = 7, color = INK2)
xlims!(axE, 1 / SEG_DAYS, 12); ylims!(axE, nothing, ymax * 12)
axislegend(axE; position = :lb, framevisible = false, labelsize = 8, patchsize = (16, 6))

axc = topdown_axis(fig[np, 2]; title = "($('a' + np - 2)) location", titlealign = :left, titlesize = 10,
                   xticklabelsize = 7.5, yticklabelsize = 7.5, xlabel = "", ylabel = "")
hm = plot_curvilinear!(axc, lon, lat, -h; colormap = Reverse(:deep), colorrange = (-5000, 0))
contour!(axc, lon, lat, h; levels = [200, 500, 1000, 3000], color = (:black, 0.45), linewidth = 0.5)
for (p, (i, j)) in enumerate(IJ)
    scatter!(axc, [lon[i, j]], [lat[i, j]]; color = C_PT[p], markersize = 10, strokecolor = :white, strokewidth = 1.5)
end
Colorbar(fig[np, 3], hm; label = "−h [m]", labelsize = 8, ticklabelsize = 7, width = 6)
colsize!(fig.layout, 1, Relative(0.6)); colgap!(fig.layout, 6); rowsize!(fig.layout, np, Relative(0.45)); rowgap!(fig.layout, 4)

name = "ke_spectrum_check.png"
figsave(joinpath(fig_dir, name), fig)
CHECK_DIR === nothing || cp(joinpath(fig_dir, name), joinpath(CHECK_DIR, name); force = true)
println("saved ", joinpath(fig_dir, name))
