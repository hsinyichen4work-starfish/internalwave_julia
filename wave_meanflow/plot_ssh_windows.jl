#= plot_ssh_windows.jl
Tide strength in each 3-day window of wave_mean_flow.jl: hourly SSH (zeta of roms_his.*) at one point over the
analysis span (2022-09-15 .. 10-15, 30 days), with the windows (window_setup, 72 h, no overlap) marked.
  (a) hourly zeta (grey) and its 9-15 h band-pass (bp9_15, the semidiurnal band of step 6: 4th-order Butterworth,
      filtfilt over the span), windows shaded, windows 1 and 10 (filter edges, not in the time mean) hatched grey
  (b) per window: range max - min of zeta, and the semidiurnal amplitude sqrt(2) rms(bp9_15)
  (c) where the point is (h, mask h >= 200 m)
Point: nearest rho point to WMF_SSH_LON, WMF_SSH_LAT (default 312.35 E, 3.02 N: the slope off the Amazon shelf, h ~ 950 m).
  julia --project=. wave_meanflow/plot_ssh_windows.jl
  WMF_SSH_LON=316 WMF_SSH_LAT=5 julia --project=. wave_meanflow/plot_ssh_windows.jl     # e.g. the seamount
Figure -> BASE/figure/<run>/wave_meanflow/ssh_windows_<lon>E_<lat>N.png (+ ~/figure_check).
=#
using NCDatasets, CairoMakie, Printf, Statistics, Dates, DSP
include("/home/hchen54/internalwave_julia/function/fig_setup.jl")        # figkw, figsave
include("/home/hchen54/internalwave_julia/function/plotting_fun.jl")     # topdown_axis, plot_curvilinear!
include("/home/hchen54/internalwave_julia/function/time_dir.jl")         # time_dir, records_by_file
include("/home/hchen54/internalwave_julia/function/butter_filters.jl")   # bandpass_butter
include("/home/hchen54/internalwave_julia/wave_meanflow/meanflow_window.jl")   # window_setup
ENV["HDF5_USE_FILE_LOCKING"] = "FALSE"
his_name(var) = var == "rhoi" ? "rho" : var   # as insitu_rho.jl (needed by window_setup)

const RUN       = get(ENV, "WMF_RUN", "amazon_2700m_cmems_0801")
const BASE      = "/expanse/lustre/projects/uso102/hchen54/"
const RUN_GRID  = Dict("amazon_2700m_cmems_0801" => (BASE * "input/grid/roms_cmems_grd_2700m.nc", 55),
                       "design_1124_hycom_detide_2700" => (BASE * "new_design_fix/roms_grd_2700m_1104.nc", 37))   # grid, sponge (mask tag)
const GRID      = RUN_GRID[RUN][1]
const DATA      = BASE * "$RUN/after_joint/"
const MASK      = BASE * "$RUN/meanflowdata/L72h_ov0.00/mask/mask_h200_sp$(RUN_GRID[RUN][2]).nc"
const fig_dir   = BASE * "figure/$RUN/wave_meanflow"
const CHECK_DIR = expanduser("~/figure_check/$RUN")
const LON0      = parse(Float64, get(ENV, "WMF_SSH_LON", "312.35"))
const LAT0      = parse(Float64, get(ENV, "WMF_SSH_LAT", "3.02"))
const TWIN      = 2:9                                    # windows of the time mean
const INK, INK2 = colorant"#1a1a1a", colorant"#6b6b6b"
const C_RAW, C_BP = colorant"#257de0", colorant"#f47230"   # categorical slots 1, 2

# windows exactly as in wave_mean_flow.jl
win = window_setup(DATA, "zeta"; tstart = DateTime(2022, 9, 15), tend = DateTime(2022, 10, 15), window_length = 72,
                   window_overlap = 0.0, prefix = "roms_his.", dt = 3600, t_ref = DateTime(1994, 1, 1), verbose = false)
td = win.td

# nearest rho point (distance in km on the sphere, small-angle)
lon, lat, h = NCDataset(g -> (g["lon_rho"][:, :], g["lat_rho"][:, :], g["h"][:, :]), GRID)
mk = NCDataset(d -> d["mask"][:, :] .== 1, MASK)
d2 = ((lon .- LON0) .* cosd(LAT0)) .^ 2 .+ (lat .- LAT0) .^ 2
I0 = argmin(d2); i0, j0 = Tuple(I0)
@printf("point i %d j %d: %.3f E %.3f N, h %.0f m, %s the h >= 200 m mask; %d windows, %d records\n",
        i0, j0, lon[I0], lat[I0], h[I0], mk[I0] ? "inside" : "OUTSIDE", win.nwin, td.nt)

# hourly zeta at the point
z = fill(NaN, td.nt)
for (fi, recs) in records_by_file(td)
    zz = NCDataset(ds -> ds["zeta"].var[i0, j0, :], DATA * td.files[fi])
    for (k, n) in recs; z[n] = zz[k]; end
end
any(isnan, z) && error("$(count(isnan, z)) records missing")
zb = bandpass_butter(z, 9.0, 15.0, 1.0, 4)              # bp9_15, as step 6

t0 = td.tdate[1]; x = Dates.value.(td.tdate .- t0) ./ 86_400_000      # days since span start
rng = [maximum(z[r]) - minimum(z[r]) for r in win.idx]
amp = [sqrt(2) * sqrt(mean(zb[r] .^ 2)) for r in win.idx]
println("window  dates                   range [m]  semidiurnal amp [m]")
for w in 1:win.nwin
    @printf("  %2d   %s - %s   %6.3f     %6.3f%s\n", w, Dates.format(win.t0[w], "mm-dd HH:MM"), Dates.format(win.t1[w], "mm-dd HH:MM"),
            rng[w], amp[w], w in TWIN ? "" : "   (not in the time mean)")
end
@printf("windows %d-%d: amp mean %.3f m, min %.3f (win %d), max %.3f (win %d)\n", first(TWIN), last(TWIN), mean(amp[TWIN]),
        minimum(amp[TWIN]), TWIN[argmin(amp[TWIN])], maximum(amp[TWIN]), TWIN[argmax(amp[TWIN])])

# ---------------------------------------------------------------- figure
xs = [Dates.value(win.t0[w] - t0) / 86_400_000 for w in 1:win.nwin]          # window start / end [days]
xe = [Dates.value(win.t1[w] - t0) / 86_400_000 + 1 / 24 for w in 1:win.nwin]
xm = (xs .+ xe) ./ 2
fig = Figure(; figkw(18, 13)..., backgroundcolor = :white)
Label(fig[0, 1:2], "SSH at the slope point per 3-day window, $(Dates.format(t0, "yyyy-mm-dd")) + 30 days"; halign = :left, font = :bold, fontsize = 11)
Label(fig[1, 1:2], @sprintf("%.2f°E, %.2f°N, h = %.0f m (grid i %d, j %d); hourly roms_his zeta; bp9_15: 9–15 h Butterworth band-pass (filtfilt), as step 6\n", lon[I0], lat[I0], h[I0], i0, j0) *
      "shaded: the windows (alternate tints); grey: windows 1, 10 (filter edges, not in the time mean)";
      halign = :left, justification = :left, fontsize = 8, color = INK2)
axa = Axis(fig[2, 1:2]; title = "(a) SSH", titlealign = :left, titlesize = 10, ylabel = "zeta [m]",
           xlabel = "days since $(Dates.format(t0, "yyyy-mm-dd"))", xticks = 0:3:30, xgridvisible = false, ygridcolor = (:black, 0.08),
           rightspinevisible = false, topspinevisible = false, leftspinecolor = INK2, bottomspinecolor = INK2)
ytop = 1.15 * maximum(abs, z)
for w in 1:win.nwin
    c = w in TWIN ? (isodd(w) ? (C_RAW, 0.07) : (C_RAW, 0.15)) : (:black, 0.12)
    vspan!(axa, xs[w], xe[w]; color = c)
    text!(axa, xm[w], ytop; text = "win $w", align = (:center, :top), fontsize = 8, color = INK2)
end
hlines!(axa, [0]; color = INK2, linewidth = 0.6)
lines!(axa, x, z; color = C_RAW, linewidth = 1, label = "zeta (hourly)")
lines!(axa, x, zb; color = C_BP, linewidth = 1, label = "bp9_15 (semidiurnal)")
xlims!(axa, 0, 30); ylims!(axa, -ytop, ytop)
axislegend(axa; position = :lb, framevisible = false, labelsize = 8, patchsize = (16, 6), orientation = :horizontal)

axb = Axis(fig[3, 1]; title = "(b) tide size per window", titlealign = :left, titlesize = 10, ylabel = "m", xlabel = "window",
           xticks = 1:win.nwin, xgridvisible = false, ygridcolor = (:black, 0.08),
           rightspinevisible = false, topspinevisible = false, leftspinecolor = INK2, bottomspinecolor = INK2)
vspan!(axb, [0.5, win.nwin - 0.5], [1.5, win.nwin + 0.5]; color = (:black, 0.08))
barplot!(axb, (1:win.nwin) .- 0.19, rng; width = 0.36, color = C_RAW, label = "range max − min")
barplot!(axb, (1:win.nwin) .+ 0.19, amp; width = 0.36, color = C_BP, label = "semidiurnal amp. √2·rms(bp9_15)")
xlims!(axb, 0.5, win.nwin + 0.5); ylims!(axb, 0, 1.6 * maximum(rng))
axislegend(axb; position = :ct, framevisible = false, labelsize = 8, patchsize = (10, 8), orientation = :horizontal, backgroundcolor = :white)

axc = topdown_axis(fig[3, 2]; title = "(c) location", titlealign = :left, titlesize = 10, xticklabelsize = 7.5, yticklabelsize = 7.5,
                   xlabel = "", ylabel = "")
hm = plot_curvilinear!(axc, lon, lat, ifelse.(mk, -h, NaN); colormap = Reverse(:deep), colorrange = (-5000, 0), nan_color = RGBf(0.86, 0.86, 0.86))
contour!(axc, lon, lat, h; levels = [200, 500, 1000, 3000], color = (:black, 0.45), linewidth = 0.5)
scatter!(axc, [lon[I0]], [lat[I0]]; color = C_BP, markersize = 11, strokecolor = :white, strokewidth = 1.5)
Colorbar(fig[3, 3], hm; label = "−h [m]", labelsize = 8, ticklabelsize = 7, width = 6)
colsize!(fig.layout, 1, Relative(0.6)); colgap!(fig.layout, 6); rowsize!(fig.layout, 2, Relative(0.45)); rowgap!(fig.layout, 4)

mkpath(fig_dir); name = @sprintf("ssh_windows_%.2fE_%.2fN.png", lon[I0], lat[I0])
figsave(joinpath(fig_dir, name), fig)
CHECK_DIR === nothing || cp(joinpath(fig_dir, name), joinpath(CHECK_DIR, name); force = true)
println("saved ", joinpath(fig_dir, name))
