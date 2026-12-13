#= wave_mean_plotting.jl
Figures of the wave - mean flow energy terms (An1-An5 of step 10, Rn1-Rn3 of step 11). Stand-alone: it only reads
the outputs of steps 12 (mask/AnRn_area_<mask>.nc: masked area integrals per window, mode_m, mode_n) and 13 (tmean/),
it never reruns the pipeline.
  julia --project=. wave_meanflow/wave_mean_plotting.jl                       # bp9_15, modes 0-4
  WMF_PLOT_BAND=hp28 WMF_PLOT_MMAX=10 julia --project=. wave_meanflow/wave_mean_plotting.jl
Figures -> BASE/figure/<run>/wave_meanflow/ (and a copy in ~/figure_check).

Fig 1, bar_terms: the area integral of each term over the mask WMF_PLOT_MASK (h200_sp55: h >= 200 m outside the 55-point sponge; h500_sp55), summed over
  the mode pairs m, n = 0..MMAX, in GW (dA = 1/(pm pn)); bar = mean over windows TMEAN_WINDOWS (2-9), whisker = ±1 std
  between those windows, dots = the single windows. Positive = the waves gain energy.
Fig 2, terms_time: the same area integrals (GW, modes 0..MMAX) for every window 1-10 at the window centre; Rn1-Rn3 and
  An1-An5 in two panels on one y scale; windows 1, 10 (filter edges, not in the time mean) shaded.
Fig 3, map_rn23: time-mean maps (windows 2-9, tmean/ of step 13) of Rn2, Rn3 and Rn2 + Rn3 at each point, summed over
  m, n = 0..MMAX [mW m-2], on one colour scale; outside the mask grey. Point-by-point cancellation of Rn2 and Rn3 is
  what thermal wind (f ∂z U = ∂y B, f ∂z V = −∂x B) gives for near-inertial / sub-inertial polarisations; the
  subtitle gives their area-weighted correlation and rms(Rn2 + Rn3) / rms(Rn2) over the mask.
Fig 4, matrix_terms: the integrated matrices A[m, n] (GW, masked area integral of the time mean, m, n = 0..MMAX) of all
  eight terms, m (dim 3 of the term files) down, n (dim 4) across, each panel on its own symmetric colour scale with
  the values written in the cells. Parts: diag = Σ A[m, m]; sym = Σ_{m≠n} (A[m, n] + A[n, m]) / 2 (diag + sym = the
  bar of Fig 1); anti = Σ_{m<n} |A[m, n] − A[n, m]| / 2, the size of the antisymmetric part, which sums to zero and
  only moves energy between modes.
Fig 5, map_rn_modes: time-mean maps [mW m-2] of the leading mode parts (X[m, n] = map of the term for the mode pair):
  left: Rn3 X[1,1] (mode-1 buoyancy production), Rn1 X[1,1] (mode 1, horizontal shear); middle / right: Rn2 pairs
  (1, 0) and (2, 1), top symmetric X[m,n] + X[n,m] (the pair's share of the total, joint exchange with the background),
  bottom antisymmetric (X[m,n] − X[n,m]) / 2 (cancels in the total, moves energy between the two modes; > 0 where
  X[m,n] > X[n,m]). One colour scale; area integral over the mask [GW] in each panel title.
Fig 6, rn_modes_time: the six parts of Fig 5 per window 1-10: (a) area integral over the mask [GW] (from step 12's
  per-window mode-pair integrals: sym = I[m,n] + I[n,m], anti = (I[m,n] − I[n,m]) / 2); (b) area-weighted pattern
  correlation of each window's map with the mean map of the other windows of 2-9 (leave one out) over the mask (near 1: the pattern stays in place;
  near 0: it moves or changes between windows). Colour = source (Rn3 X[1,1], Rn1 X[1,1], Rn2 (1,0), Rn2 (2,1)),
  solid = sym / self term, dashed = anti. Windows 1, 10 shaded (filter edges).
Fig 7, rn2_pair_windows_<part>: maps of one Rn2 pair part per window 2-9 (8 panels: the window's own map, not a mean):
  sym (1,0), anti (1,0), sym (2,1), anti (2,1), four figures on one shared colour scale; the panel title gives the
  window dates and the area integral over the mask [GW].
Fig 8, window_avg/<mask>/<term>_<part><m><n>_<band>_<mask>.png: the same 8-window figure for every term An1-An5, Rn1-Rn3
  (WMF_PLOT_TERMS, comma list) and every mode pair of 0..MMAX: self X[m,m], and sym / anti for m > n (25 figures per
  term for MMAX = 4); each figure on its own colour scale (98th percentile of |value| over its 8 panels). Not in the
  default list (200 figures): WMF_PLOT_FIGS=windowavg, best as a batch job (sbatch_files/julia_wave_plot_windowavg.sh).
Choose figures with WMF_PLOT_FIGS = "bar,time,map,matrix,rnmodes,rnmodestime,rn2windows" (default) or windowavg.
=#

using NCDatasets, CairoMakie, Printf, Statistics, Dates, Serialization
include("/home/hchen54/internalwave_julia/function/fig_setup.jl")      # figkw, figsave
include("/home/hchen54/internalwave_julia/function/plotting_fun.jl")   # topdown_axis, plot_curvilinear!
include("/home/hchen54/internalwave_julia/function/mooring_transect.jl")   # read_moorings

# ---------------------------------------------------------------- settings
const RUN       = get(ENV, "WMF_RUN", "amazon_2700m_cmems_0801")
const BASE      = "/expanse/lustre/projects/uso102/hchen54/"
const RUN_FILES = Dict(                                             # grid, moorings, sponge width of each run (as wave_mean_flow.jl)
    "amazon_2700m_cmems_0801" => (grid = BASE * "input/grid/roms_cmems_grd_2700m.nc", moor = BASE * "input/grid/roms_cmems_grd_2700m_mor_edata.nc", sponge = 55),
    "design_1124_hycom_detide_2700" => (grid = BASE * "new_design_fix/roms_grd_2700m_1104.nc", moor = BASE * "new_design_fix/roms_grd_2700m_1104_mor_edata.nc", sponge = 37))
const GRID      = RUN_FILES[RUN].grid
const OUT_TAG   = get(ENV, "WMF_OUT_TAG", "")                      # "_q_correct": the run's outputs in <run>_q_correct (wave_mean_flow.jl)
const mean_root = BASE * "$RUN$OUT_TAG/meanflowdata/L72h_ov0.00"
const fig_dir   = BASE * "figure/$RUN$OUT_TAG/wave_meanflow"
const CHECK_DIR = expanduser("~/figure_check/$RUN$OUT_TAG")         # nothing = no copy
const BAND      = get(ENV, "WMF_PLOT_BAND", "bp9_15")               # hp28, bp9_15 (semidiurnal), hp9
const MMAX      = parse(Int, get(ENV, "WMF_PLOT_MMAX", "4"))        # modes 0..MMAX (resolved set M = 4)
const MASK_TAG  = get(ENV, "WMF_PLOT_MASK", "h200_sp$(RUN_FILES[RUN].sponge)")   # h500_sp<N>: the deep-water mask
const MASK_H, MASK_SP = NCDataset(d -> (d.attrib["hmin"], d.attrib["sponge_points"]), mean_root * "/mask/mask_$MASK_TAG.nc")
const MASK_TXT  = @sprintf("h ≥ %g m outside the %d-pt sponge", MASK_H, MASK_SP)
const TWIN      = 2:9                                               # windows of the time mean (1, 10: filter edges)
const TERMS     = ["An1", "An2", "An3", "An4", "An5", "Rn1", "Rn2", "Rn3"]
const TERM_TXT  = Dict("An1" => "KE adv.\nby U, V", "An2" => "KE adv.\nby W", "An3" => "APE adv.\nby U, V",
                       "An4" => "APE adv.\nby W", "An5" => "APE adv.\nvia ∇c", "Rn1" => "horiz.\nshear",
                       "Rn2" => "vert.\nshear", "Rn3" => "buoyancy\ngradient")
const C_AN, C_RN = colorant"#257de0", colorant"#f47230"            # categorical slots 1, 2 (An, Rn)
const C_TERM    = Dict("Rn1" => colorant"#257de0", "Rn2" => colorant"#f47230", "Rn3" => colorant"#00b894",   # slots 1-3
                       "An1" => colorant"#257de0", "An2" => colorant"#f47230", "An3" => colorant"#00b894",   # slots 1-5
                       "An4" => colorant"#f2a600", "An5" => colorant"#ee7fac")
const FIGS      = split(get(ENV, "WMF_PLOT_FIGS", "bar,time,map,matrix,rnmodes,rnmodestime,rn2windows,decomp"), ",")
const INK, INK2  = colorant"#1a1a1a", colorant"#6b6b6b"              # text, secondary text / dots
mkpath(fig_dir); CHECK_DIR === nothing || mkpath(CHECK_DIR)

# moorings (M1-M4, french: ●) and CPIES 1-9 (▲) from the mooring file of the run, lon to 0..360 as the grid
const MOOR = let (n, x, y) = read_moorings(RUN_FILES[RUN].moor); (; name = n, lon = mod.(x, 360), lat = y) end
const MOOR_TXT = "● moorings, ▲ CPIES"
function add_moorings!(ax; ms = 6, alpha = 1)
    c = startswith.(MOOR.name, "CPIES")
    scatter!(ax, MOOR.lon[.!c], MOOR.lat[.!c]; marker = :circle, color = (:black, alpha), markersize = ms, strokecolor = (:white, alpha), strokewidth = 0.8)
    scatter!(ax, MOOR.lon[c], MOOR.lat[c]; marker = :utriangle, color = (:black, alpha), markersize = ms, strokecolor = (:white, alpha), strokewidth = 0.8)
end

function savefig(name, fig)
    f = joinpath(fig_dir, name); figsave(f, fig)
    CHECK_DIR === nothing || cp(f, joinpath(CHECK_DIR, name); force = true)
    println("saved $f")
end

# area integral [W] of each term over the mask, summed over m, n = 0..mmax, per window: Dict term => (windows),
# the kept area [m2] and the window centres (DateTime)
function term_integrals(band; mmax = MMAX, windows = TWIN, mask_tag = MASK_TAG)
    fa = joinpath(mean_root, "mask", "AnRn_area_$mask_tag.nc")
    NCDataset(fa) do d
        wk = Int.(d["window"][:]); iw = [findfirst(==(w), wk) for w in windows]
        k = 1:mmax+1
        tc = [DateTime(1994, 1, 1) + Millisecond(round(Int64, 500 * (d["t_start"].var[i] + d["t_end"].var[i]))) for i in iw]
        Dict(t => [sum(d["$(t)_$(band)_int"][k, k, i]) for i in iw] for t in TERMS), d.attrib["kept_area_m2"], tc
    end
end

# summed advection and production into mode n, over ALL source modes m = 0..10, per window [W]:
#   A[n+1, w] = Σ_m (An1 + An2 + An3 + An4 + An5)[m, n],   R[n+1, w] = Σ_m (Rn1 + Rn2 + Rn3)[m, n]
# e.g. A1 = sum(An1[:,2] .+ An2[:,2] .+ ... .+ An5[:,2]) (column n = 1 = index 2). mmax < 10 restricts the sum to m ≤ mmax
# (the budget uses m ≤ 4). Returns A, R (n = 0..10, window) and the window numbers.
function adv_prod_sums(band = BAND; mask_tag = MASK_TAG, windows = TWIN, mmax = 10)
    NCDataset(joinpath(mean_root, "mask", "AnRn_area_$mask_tag.nc")) do d
        wk = Int.(d["window"][:]); iw = [findfirst(==(w), wk) for w in windows]
        colsum(ts) = sum(dropdims(sum(d["$(t)_$(band)_int"][1:mmax+1, :, iw]; dims = 1); dims = 1) for t in ts)   # (n, window)
        colsum(["An1", "An2", "An3", "An4", "An5"]), colsum(["Rn1", "Rn2", "Rn3"]), windows
    end
end
function write_adv_prod_table(band = BAND; mask_tag = MASK_TAG)
    A, R, W = adv_prod_sums(band; mask_tag); A4, R4, _ = adv_prod_sums(band; mask_tag, mmax = MMAX)
    name = "adv_prod_sums_$(band)_$(mask_tag).txt"; fo = joinpath(fig_dir, name)
    open(fo, "w") do io
        println(io, "# $RUN, band $band, mask $mask_tag, windows $(first(W))-$(last(W)); area integrals [GW]")
        println(io, "# A_n = Σ_m (An1+An2+An3+An4+An5)[m,n] (advection),  R_n = Σ_m (Rn1+Rn2+Rn3)[m,n] (production);  > 0: mode n gains")
        println(io, "# m = 0..10 (all modes); A_n(m≤$MMAX), R_n(m≤$MMAX): the budget's sum. Mean ± std over windows.")
        @printf(io, "# %-4s %18s %18s %18s %14s %14s\n", "n", "A_n", "R_n", "A_n + R_n", "A_n(m≤$MMAX)", "R_n(m≤$MMAX)")
        for n in 0:size(A, 1)-1
            a = A[n+1, :] ./ 1e9; r = R[n+1, :] ./ 1e9
            @printf(io, "  %-4d %9.4f ± %6.4f %9.4f ± %6.4f %9.4f ± %6.4f %14.4f %14.4f\n", n, mean(a), std(a), mean(r), std(r),
                    mean(a .+ r), std(a .+ r), mean(A4[n+1, :]) / 1e9, mean(R4[n+1, :]) / 1e9)
        end
        @printf(io, "  %-4s %9.4f %18.4f\n", "Σ1-$MMAX", mean(sum(A[2:MMAX+1, :]; dims = 1)) / 1e9, mean(sum(R[2:MMAX+1, :]; dims = 1)) / 1e9)
        println(io, "\n# per window [GW]")
        @printf(io, "# %-4s %s\n", "n", join([@sprintf("%9s", "A w$w") for w in W]) * join([@sprintf("%9s", "R w$w") for w in W]))
        for n in 0:size(A, 1)-1
            @printf(io, "  %-4d %s\n", n, join([@sprintf("%9.4f", v / 1e9) for v in A[n+1, :]]) * join([@sprintf("%9.4f", v / 1e9) for v in R[n+1, :]]))
        end
    end
    CHECK_DIR === nothing || cp(fo, joinpath(CHECK_DIR, name); force = true)
    print(read(fo, String)); println("saved $fo")
end
"anrnsum" in FIGS && write_adv_prod_table()

# ---------------------------------------------------------------- Fig 1: bar chart of the eight terms
function fig_bar_terms(band = BAND; mmax = MMAX)
    I, Akept, _ = term_integrals(band; mmax)
    G = Dict(t => I[t] ./ 1e9 for t in TERMS)                         # GW
    μ = [mean(G[t]) for t in TERMS]; σ = [std(G[t]) for t in TERMS]
    # check against the time-mean file of step 13 (mean of the window integrals)
    ft = joinpath(mean_root, "tmean", "AnRn_area_tmean_win$(@sprintf("%02d-%02d", first(TWIN), last(TWIN)))_$MASK_TAG.nc")
    isfile(ft) && NCDataset(ft) do d
        μt = [sum(d["$(t)_$(band)_int"][1:mmax+1, 1:mmax+1]) / 1e9 for t in TERMS]
        maximum(abs.(μt .- μ)) <= 1e-6 * maximum(abs.(μ)) || @warn "bar heights differ from $ft" μ μt
    end
    println("$band, modes 0-$mmax, mask $MASK_TAG, windows $(first(TWIN))-$(last(TWIN)): area integral [GW] mean ± std")
    for (t, m, s) in zip(TERMS, μ, σ); @printf("  %s  %8.4f ± %.4f\n", t, m, s); end
    @printf("  ΣAn %8.4f   ΣRn %8.4f   Σall %8.4f GW (kept area %.3e m2)\n", sum(μ[1:5]), sum(μ[6:8]), sum(μ), Akept)

    fig = Figure(; figkw(18, 10)..., backgroundcolor = :white)
    x = 1:length(TERMS); col = [startswith(t, "An") ? C_AN : C_RN for t in TERMS]
    ax = Axis(fig[1, 1]; ylabel = "area integral (GW)",
              xticks = (x, ["$t\n$(TERM_TXT[t])" for t in TERMS]), xticklabelsize = 8.5,
              title = "Wave–mean flow terms, $band, modes 0–$mmax", titlealign = :left, titlesize = 11,
              subtitle = "mean of windows $(first(TWIN))–$(last(TWIN)) (±1 std, dots = single windows); $MASK_TXT; > 0: waves gain",
              subtitlesize = 8, subtitlecolor = INK2,
              xgridvisible = false, ygridcolor = (:black, 0.08), leftspinevisible = false, rightspinevisible = false,
              topspinevisible = false, bottomspinecolor = INK2, ytickcolor = INK2, xtickcolor = INK2, xticksvisible = false)
    hlines!(ax, [0]; color = INK, linewidth = 1)
    barplot!(ax, x, μ; color = col, gap = 0.35, strokewidth = 0)
    errorbars!(ax, x, μ, σ; color = INK, whiskerwidth = 6, linewidth = 1)
    for (i, t) in enumerate(TERMS)                                     # single windows, small horizontal jitter
        n = length(G[t]); scatter!(ax, i .+ range(-0.12, 0.12; length = n), G[t]; color = INK2, markersize = 4)
    end
    for (i, (t, m, s)) in enumerate(zip(TERMS, μ, σ))                 # value label beyond the whisker and the dots
        y = m >= 0 ? max(m + s, maximum(G[t])) : min(m - s, minimum(G[t]))
        text!(ax, i, y; text = @sprintf("%.3f", m), align = (:center, m >= 0 ? :bottom : :top),
              offset = (0, m >= 0 ? 3 : -3), fontsize = 8, color = INK)
    end
    Legend(fig[2, 1], [PolyElement(color = C_AN), PolyElement(color = C_RN)], ["An: advection", "Rn: production"];
           orientation = :horizontal, framevisible = false, labelsize = 9, tellheight = true)
    lo = minimum(minimum(G[t]) for t in TERMS); hi = maximum(maximum(G[t]) for t in TERMS)
    ylims!(ax, min(lo, 0) - 0.15 * (hi - lo), max(hi, 0) + 0.15 * (hi - lo))   # room for the value labels
    rowgap!(fig.layout, 4)
    savefig("bar_terms_$(band)_m0-$(mmax)_$MASK_TAG.png", fig)
    return fig
end

# ---------------------------------------------------------------- Fig 2: each term against the window
function fig_terms_time(band = BAND; mmax = MMAX)
    wall = 1:10
    I, _, tc = term_integrals(band; mmax, windows = wall)
    t0 = round(tc[1] - Hour(36), Day)                                 # span start (window 1 starts at 00:00)
    x = Dates.value.(tc .- t0) ./ 86_400_000                          # days since the span start (window centres)
    fig = Figure(; figkw(18, 13)..., backgroundcolor = :white)
    Label(fig[0, 1:2], "Wave–mean flow terms per 3-day window, $band, modes 0–$mmax"; halign = :left, font = :bold, fontsize = 11)
    Label(fig[1, 1:2], "area integral over $MASK_TXT; > 0: waves gain\nshaded: windows 1 and 10 (filter edges, not in the time mean)";
          halign = :left, justification = :left, fontsize = 8, color = INK2)
    axs = Axis[]
    for (k, (grp, ts)) in enumerate((("Rn: production", TERMS[6:8]), ("An: advection", TERMS[1:5])))
        ax = Axis(fig[2, k]; title = grp, titlealign = :left, titlesize = 10, xlabel = "days since $(Dates.format(t0, "yyyy-mm-dd"))",
                  ylabel = k == 1 ? "area integral (GW)" : "", xticks = 0:6:30, xgridvisible = false, ygridcolor = (:black, 0.08),
                  rightspinevisible = false, topspinevisible = false, leftspinecolor = INK2, bottomspinecolor = INK2)
        vspan!(ax, [0, 27], [3, 30]; color = (:black, 0.06))
        hlines!(ax, [0]; color = INK, linewidth = 1)
        for t in ts
            y = I[t] ./ 1e9
            lines!(ax, x, y; color = C_TERM[t], linewidth = 2, label = t)
            scatter!(ax, x, y; color = C_TERM[t], markersize = 8, strokecolor = :white, strokewidth = 1.5)
            length(ts) <= 4 && text!(ax, x[end], y[end]; text = " $t", align = (:left, :center), fontsize = 9, color = INK)
        end
        xlims!(ax, 0, 33); push!(axs, ax)
        axislegend(ax; position = :lb, framevisible = false, labelsize = 8, patchsize = (14, 8), nbanks = length(ts) > 4 ? 2 : 1)
    end
    linkyaxes!(axs...)
    rowgap!(fig.layout, 2)
    savefig("terms_time_$(band)_m0-$(mmax)_$MASK_TAG.png", fig)
    return fig
end

# ---------------------------------------------------------------- Fig 3: maps of Rn2, Rn3, Rn2 + Rn3
# time-mean map of term t, summed over m, n = 0..mmax [W m-2]
function term_map(t, band; mmax = MMAX)
    v = "$(t)_$band"; f = joinpath(mean_root, "tmean", "$(v)_tmean_win$(@sprintf("%02d-%02d", first(TWIN), last(TWIN))).nc")
    NCDataset(d -> dropdims(sum(Float64.(d[v].var[:, :, 1:mmax+1, 1:mmax+1]), dims = (3, 4)), dims = (3, 4)), f)
end

function fig_map_rn23(band = BAND; mmax = MMAX)
    lon, lat, h = NCDataset(g -> (g["lon_rho"][:, :], g["lat_rho"][:, :], g["h"][:, :]), GRID)
    mk, dA = NCDataset(d -> (d["mask"][:, :] .== 1, d["dA"][:, :]), joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    R2 = term_map("Rn2", band; mmax); R3 = term_map("Rn3", band; mmax); S = R2 .+ R3
    # area-weighted statistics over the mask
    w = dA[mk] ./ sum(dA[mk]); a, b = R2[mk], R3[mk]
    wm(x) = sum(w .* x); wrms(x) = sqrt(wm(x .^ 2))
    r = wm((a .- wm(a)) .* (b .- wm(b))) / sqrt(wm((a .- wm(a)) .^ 2) * wm((b .- wm(b)) .^ 2))
    ratio = wrms(a .+ b) / wrms(a)
    @printf("%s modes 0-%d, mask %s: area-weighted corr(Rn2, Rn3) = %.3f; rms Rn2 %.3f, Rn3 %.3f, Rn2+Rn3 %.3f mW/m2 (ratio %.2f); means %.4f %.4f %.4f
",
            band, mmax, MASK_TAG, r, 1e3wrms(a), 1e3wrms(b), 1e3wrms(a .+ b), ratio, 1e3wm(a), 1e3wm(b), 1e3wm(a .+ b))
    lim = 1e3 * quantile(abs.(vcat(a, b)), 0.98)
    lim = round(lim; sigdigits = 1)
    fig = Figure(; figkw(18, 9.5)..., backgroundcolor = :white)
    Label(fig[0, 1:3], "Rn2, Rn3 and their sum, $band, modes 0–$mmax, mean of windows $(first(TWIN))–$(last(TWIN))";
          halign = :left, font = :bold, fontsize = 11)
    Label(fig[1, 1:3], @sprintf("over the mask: area-weighted corr(Rn2, Rn3) = %.2f,  rms(Rn2 + Rn3) / rms(Rn2) = %.2f\ngrey: h < %g m and %d-pt sponge;  contours: h = 200, 500, 1000, 3000 m; %s", r, ratio, MASK_H, MASK_SP, MOOR_TXT);
          halign = :left, justification = :left, fontsize = 8, color = INK2)
    hm = nothing
    for (k, (ttl, F)) in enumerate((("Rn2  vertical shear", R2), ("Rn3  buoyancy gradient", R3), ("Rn2 + Rn3", S)))
        ax = topdown_axis(fig[2, k]; title = ttl, titlealign = :left, titlesize = 10,
                          xlabel = "Longitude", ylabel = k == 1 ? "Latitude" : "", yticklabelsvisible = k == 1)
        hm = plot_curvilinear!(ax, lon, lat, ifelse.(mk, 1e3 .* F, NaN); colormap = Reverse(:RdBu), colorrange = (-lim, lim),
                               nan_color = RGBf(0.86, 0.86, 0.86), highclip = colorant"#67001f", lowclip = colorant"#053061")
        contour!(ax, lon, lat, h; levels = [200, 500, 1000, 3000], color = (:black, 0.45), linewidth = 0.6)
        add_moorings!(ax)
    end
    Colorbar(fig[2, 4], hm; label = "mW m⁻²  (> 0: waves gain)", labelsize = 9, ticklabelsize = 8, width = 8)
    colgap!(fig.layout, 6); rowgap!(fig.layout, 2)
    savefig("map_rn23_$(band)_m0-$(mmax)_$MASK_TAG.png", fig)
    return fig
end

"bar" in FIGS && fig_bar_terms()
"time" in FIGS && fig_terms_time()
"map" in FIGS && fig_map_rn23()

# ---------------------------------------------------------------- Fig 4: integrated matrices of the eight terms
# time-mean masked area integral A[m, n] (GW) of each term, m, n = 0..mmax
function term_matrices(band; mmax = MMAX)
    ft = joinpath(mean_root, "tmean", "AnRn_area_tmean_win$(@sprintf("%02d-%02d", first(TWIN), last(TWIN)))_$MASK_TAG.nc")
    NCDataset(d -> Dict(t => Float64.(d["$(t)_$(band)_int"][1:mmax+1, 1:mmax+1]) ./ 1e9 for t in TERMS), ft)
end

# diagonal, symmetric off-diagonal (both add to the total), size of the antisymmetric part (sums to zero)
function matrix_parts(A)
    n = size(A, 1); off = [(i, j) for i in 1:n, j in 1:n if i < j]
    dg = sum(A[i, i] for i in 1:n)
    sy = sum(A[i, j] + A[j, i] for (i, j) in off)                    # = Σ_{m≠n} (A[m,n] + A[n,m]) / 2
    an = sum(abs(A[i, j] - A[j, i]) / 2 for (i, j) in off)
    return dg, sy, an
end

function fig_matrix_terms(band = BAND; mmax = MMAX)
    M = term_matrices(band; mmax)
    println("$band, modes 0-$mmax, mask $MASK_TAG, windows $(first(TWIN))-$(last(TWIN)): integrated matrices [GW]")
    @printf("  %-4s %9s %9s %9s %9s   %s\n", "term", "total", "diag", "sym off", "|anti|", "largest |A[m,n]| (m,n)")
    for t in TERMS
        A = M[t]; dg, sy, an = matrix_parts(A); k = argmax(abs.(A))
        @printf("  %-4s %9.4f %9.4f %9.4f %9.4f   %.4f (%d,%d)\n", t, sum(A), dg, sy, an, A[k], k[1] - 1, k[2] - 1)
    end
    fig = Figure(; figkw(18, 11.5)..., backgroundcolor = :white)
    Label(fig[0, 1:4], "Integrated matrices A[m, n] (GW), $band, modes 0–$mmax, mean of windows $(first(TWIN))–$(last(TWIN))";
          halign = :left, font = :bold, fontsize = 11)
    Label(fig[1, 1:4], "$MASK_TXT; each panel on its own colour scale (red > 0: waves gain); m down, n across\n" *
          "Σ = diag + sym (Fig 1 bar); anti = Σ_{m<n} |A[m,n] − A[n,m]|/2 moves energy between modes, sums to zero";
          halign = :left, justification = :left, fontsize = 8, color = INK2)
    nm = mmax + 1
    for (k, t) in enumerate(TERMS)
        A = M[t]; dg, sy, an = matrix_parts(A); lim = maximum(abs.(A))
        r, c = 2 + (k - 1) ÷ 4, 1 + (k - 1) % 4
        ax = Axis(fig[r, c]; title = t, titlealign = :left, titlesize = 10,
                  subtitle = @sprintf("Σ %.3f  diag %.3f\nsym %.3f  |anti| %.3f", sum(A), dg, sy, an), subtitlesize = 7.5, subtitlecolor = INK2,
                  xticks = (1:nm, string.(0:mmax)), yticks = (1:nm, string.(0:mmax)), yreversed = true, aspect = DataAspect(),
                  xlabel = r == 3 ? "n" : "", ylabel = c == 1 ? "m" : "", xticklabelsize = 8, yticklabelsize = 8,
                  xaxisposition = :bottom, xticksvisible = false, yticksvisible = false, xgridvisible = false, ygridvisible = false)
        heatmap!(ax, 1:nm, 1:nm, permutedims(A); colormap = Reverse(:RdBu), colorrange = (-lim, lim))   # heatmap x = n, y = m
        for i in 1:nm, j in 1:nm
            v = A[i, j]; txt = abs(v) >= 0.0995 ? @sprintf("%.2f", v) : @sprintf("%.3f", v)
            text!(ax, j, i; text = replace(txt, "0." => "."), align = (:center, :center), fontsize = 6,
                  color = abs(v) > 0.6 * lim ? :white : INK)
        end
    end
    colgap!(fig.layout, 8); rowgap!(fig.layout, 4)
    savefig("matrix_terms_$(band)_m0-$(mmax)_$MASK_TAG.png", fig)
    return fig
end

"matrix" in FIGS && fig_matrix_terms()

# ---------------------------------------------------------------- Fig 5: maps of the leading mode parts of Rn1-Rn3
# time-mean map of term t for the mode pair (m, n) (modes from 0) [W m-2]
function pair_map(t, band, m, n)
    v = "$(t)_$band"; f = joinpath(mean_root, "tmean", "$(v)_tmean_win$(@sprintf("%02d-%02d", first(TWIN), last(TWIN))).nc")
    NCDataset(d -> Float64.(d[v].var[:, :, m+1, n+1]), f)
end

function fig_map_rn_modes(band = BAND)
    lon, lat, h = NCDataset(g -> (g["lon_rho"][:, :], g["lat_rho"][:, :], g["h"][:, :]), GRID)
    mk, dA = NCDataset(d -> (d["mask"][:, :] .== 1, d["dA"][:, :]), joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    R2_10, R2_01 = pair_map("Rn2", band, 1, 0), pair_map("Rn2", band, 0, 1)
    R2_21, R2_12 = pair_map("Rn2", band, 2, 1), pair_map("Rn2", band, 1, 2)
    P = [("Rn3  X[1,1]", "mode-1 buoyancy production", pair_map("Rn3", band, 1, 1)),        # (row, col) = (1, 1)
         ("Rn1  X[1,1]", "mode 1, horizontal shear", pair_map("Rn1", band, 1, 1)),          # (2, 1)
         ("Rn2  sym (1,0)", "X[1,0] + X[0,1]: joint exchange", R2_10 .+ R2_01),              # (1, 2)
         ("Rn2  anti (1,0)", "(X[1,0] − X[0,1])/2: mode 0 ↔ 1", (R2_10 .- R2_01) ./ 2),      # (2, 2)
         ("Rn2  sym (2,1)", "X[2,1] + X[1,2]: joint exchange", R2_21 .+ R2_12),              # (1, 3)
         ("Rn2  anti (2,1)", "(X[2,1] − X[1,2])/2: mode 1 ↔ 2", (R2_21 .- R2_12) ./ 2)]      # (2, 3)
    I = [sum(F[mk] .* dA[mk]) / 1e9 for (_, _, F) in P]
    lim = round(1e3 * quantile(abs.(vcat([F[mk] for (_, _, F) in P]...)), 0.98); sigdigits = 1)
    println("$band, mask $MASK_TAG, windows $(first(TWIN))-$(last(TWIN)): area integrals [GW], colour limit ±$lim mW/m2")
    for ((ttl, _, F), g) in zip(P, I); @printf("  %-16s %8.4f GW   rms %.3f mW/m2\n", ttl, g, 1e3 * sqrt(sum(F[mk] .^ 2 .* dA[mk]) / sum(dA[mk]))); end
    fig = Figure(; figkw(18, 15)..., backgroundcolor = :white)
    Label(fig[0, 1:3], "Leading mode parts of Rn1–Rn3, $band, mean of windows $(first(TWIN))–$(last(TWIN))"; halign = :left, font = :bold, fontsize = 11)
    Label(fig[1, 1:3], "X[m,n]: term map for modes m, n;  sym: the pair's share of the total;  anti: cancels in the total, moves energy between the modes\n" *
          "$MASK_TXT (grey outside); contours: h = 200, 500, 1000, 3000 m\n$MOOR_TXT; GW = area integral over the mask";
          halign = :left, justification = :left, fontsize = 8, color = INK2)
    hm = nothing
    for (k, ((ttl, sub, F), g)) in enumerate(zip(P, I))
        r, c = 2 + (k - 1) % 2, 1 + (k - 1) ÷ 2
        ax = topdown_axis(fig[r, c]; title = @sprintf("%s   %+.3f GW", ttl, g), titlealign = :left, titlesize = 9.5,
                          subtitle = sub, subtitlesize = 8, subtitlecolor = INK2,
                          xlabel = r == 3 ? "Longitude" : "", ylabel = c == 1 ? "Latitude" : "",
                          xticklabelsvisible = r == 3, yticklabelsvisible = c == 1)
        hm = plot_curvilinear!(ax, lon, lat, ifelse.(mk, 1e3 .* F, NaN); colormap = Reverse(:RdBu), colorrange = (-lim, lim),
                               nan_color = RGBf(0.86, 0.86, 0.86), highclip = colorant"#67001f", lowclip = colorant"#053061")
        contour!(ax, lon, lat, h; levels = [200, 500, 1000, 3000], color = (:black, 0.45), linewidth = 0.6)
        add_moorings!(ax)
    end
    Colorbar(fig[2:3, 4], hm; label = "mW m⁻²  (> 0: waves gain)", labelsize = 9, ticklabelsize = 8, width = 8)
    colgap!(fig.layout, 6); rowgap!(fig.layout, 4)
    savefig("map_rn_modes_$(band)_$MASK_TAG.png", fig)
    return fig
end

"rnmodes" in FIGS && fig_map_rn_modes()

# ---------------------------------------------------------------- Fig 6: the six parts of Fig 5 per window
# the six parts: (label, term, m, n, kind) with kind :self (X[m,m]), :sym (X[m,n] + X[n,m]), :anti ((X[m,n] − X[n,m]) / 2)
const RN_PARTS = [("Rn3 X[1,1]", "Rn3", 1, 1, :self), ("Rn1 X[1,1]", "Rn1", 1, 1, :self),
                  ("Rn2 sym (1,0)", "Rn2", 1, 0, :sym), ("Rn2 anti (1,0)", "Rn2", 1, 0, :anti),
                  ("Rn2 sym (2,1)", "Rn2", 2, 1, :sym), ("Rn2 anti (2,1)", "Rn2", 2, 1, :anti)]
const C_PART = Dict("Rn3" => colorant"#00b894", "Rn1" => colorant"#257de0", (1, 0) => colorant"#f47230", (2, 1) => colorant"#6a4ce2")
part_color(t, m, n) = t == "Rn2" ? C_PART[(m, n)] : C_PART[t]
combine(kind, a, b) = kind == :self ? a : kind == :sym ? a .+ b : (a .- b) ./ 2

function fig_rn_modes_time(band = BAND)
    wall = 1:10
    mk, dA = NCDataset(d -> (d["mask"][:, :] .== 1, d["dA"][:, :]), joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    w = dA[mk] ./ sum(dA[mk])
    _, _, tc = term_integrals(band; windows = wall)
    t0 = round(tc[1] - Hour(36), Day); x = Dates.value.(tc .- t0) ./ 86_400_000
    # (a) area integrals per window from step 12
    G = NCDataset(joinpath(mean_root, "mask", "AnRn_area_$MASK_TAG.nc")) do d
        iw = [findfirst(==(k), Int.(d["window"][:])) for k in wall]
        Dict(l => [combine(kind, d["$(t)_$(band)_int"][m+1, n+1, i], d["$(t)_$(band)_int"][n+1, m+1, i]) / 1e9 for i in iw]
             for (l, t, m, n, kind) in RN_PARTS)
    end
    # (b) pattern correlation of each window's map with the windows 2-9 mean map
    function wmap(t, w0, m, n, kind)
        v = "$(t)_$band"; f = filter(x -> occursin(@sprintf("_win%03d_", w0), x), readdir(joinpath(mean_root, v)))[1]
        NCDataset(joinpath(mean_root, v, f)) do d
            combine(kind, Float64.(d[v].var[:, :, m+1, n+1]), Float64.(d[v].var[:, :, n+1, m+1]))[mk]
        end
    end
    wcor(a, b) = (a = a .- sum(w .* a); b = b .- sum(w .* b); sum(w .* a .* b) / sqrt(sum(w .* a .^ 2) * sum(w .* b .^ 2)))
    C = Dict{String, Vector{Float64}}()
    for (l, t, m, n, kind) in RN_PARTS
        maps = [wmap(t, k, m, n, kind) for k in wall]
        loo(k) = (ks = [j for j in TWIN if j != k]; sum(maps[j] for j in ks) ./ length(ks))   # mean of the other windows
        C[l] = [wcor(maps[k], loo(k)) for k in wall]
    end
    println("$band, mask $MASK_TAG: per window 1-10, area integral [GW] | pattern corr with the mean of the other windows 2-9")
    for (l, _, _, _, _) in RN_PARTS
        @printf("  %-15s %s | %s\n", l, join([@sprintf("%7.3f", g) for g in G[l]], ""), join([@sprintf("%5.2f", c) for c in C[l]], ""))
    end
    fig = Figure(; figkw(18, 14)..., backgroundcolor = :white)
    Label(fig[0, 1:2], "Leading mode parts of Rn1–Rn3 per 3-day window, $band"; halign = :left, font = :bold, fontsize = 11)
    Label(fig[1, 1:2], "$MASK_TXT; solid: self / symmetric part, dashed: antisymmetric part\n(b): each window vs the mean map of the other windows of 2–9;  shaded: windows 1, 10 (filter edges)";
          halign = :left, justification = :left, fontsize = 8, color = INK2)
    axa = Axis(fig[2, 1]; title = "(a) area integral", titlealign = :left, titlesize = 10, ylabel = "GW",
               xlabel = "days since $(Dates.format(t0, "yyyy-mm-dd"))", xticks = 0:6:30, xgridvisible = false, ygridcolor = (:black, 0.08),
               rightspinevisible = false, topspinevisible = false, leftspinecolor = INK2, bottomspinecolor = INK2)
    axb = Axis(fig[2, 2]; title = "(b) pattern corr. with the mean map", titlealign = :left, titlesize = 10,
               xlabel = "days since $(Dates.format(t0, "yyyy-mm-dd"))", xticks = 0:6:30, xgridvisible = false, ygridcolor = (:black, 0.08),
               rightspinevisible = false, topspinevisible = false, leftspinecolor = INK2, bottomspinecolor = INK2)
    for ax in (axa, axb)
        vspan!(ax, [0, 27], [3, 30]; color = (:black, 0.06)); hlines!(ax, [0]; color = INK, linewidth = 1); xlims!(ax, 0, 30)
    end
    ylims!(axb, -0.2, 1)
    for (l, t, m, n, kind) in RN_PARTS
        c = part_color(t, m, n); ls = kind == :anti ? :dash : :solid
        for (ax, y) in ((axa, G[l]), (axb, C[l]))
            lines!(ax, x, y; color = c, linewidth = 2, linestyle = ls, label = l)
            scatter!(ax, x, y; color = c, markersize = 7, strokecolor = :white, strokewidth = 1.2)
        end
    end
    Legend(fig[3, 1:2], axa; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 8.5, patchsize = (22, 8))
    rowgap!(fig.layout, 4)
    savefig("rn_modes_time_$(band)_$MASK_TAG.png", fig)
    return fig
end

"rnmodestime" in FIGS && fig_rn_modes_time()

# ---------------------------------------------------------------- Fig 7 / 8: mode-pair parts, one panel per window 2-9
# window maps [W m-2] of term t for the parts p = (name, m, n, kind): Dict p => [map per window], read once per window file
function pair_window_maps(t, band, parts; windows = TWIN)
    v = "$(t)_$band"; fs = readdir(joinpath(mean_root, v))
    Mp = Dict(p => Matrix{Float64}[] for p in parts)
    for w0 in windows
        f = filter(x -> occursin(@sprintf("_win%03d_", w0), x), fs)[1]
        NCDataset(joinpath(mean_root, v, f)) do d
            X = Float64.(d[v].var[:, :, 1:MMAX+1, 1:MMAX+1])
            for p in parts
                (_, m, n, kind) = p
                push!(Mp[p], combine(kind, X[:, :, m+1, n+1], X[:, :, n+1, m+1]))
            end
        end
    end
    return Mp
end

part_what(kind, m, n) = kind == :self ? "X[$m,$m]: mode $m with itself" :
                        kind == :sym  ? "X[$m,$n] + X[$n,$m]: the pair's share of the total" :
                                        "(X[$m,$n] − X[$n,$m])/2: cancels in the total, mode $n ↔ $m"

# one figure: 8 panels (windows) of one part p of term t, colour range ±lim; geo = (lon, lat, h, mk, dA)
function draw_pair_windows(t, band, p, maps, lim, tc, windows, geo, file; scale_note)
    (lon, lat, h, mk, dA) = geo; (nm, m, n, kind) = p
    G = [sum(F[mk] .* dA[mk]) / 1e9 for F in maps]
    pair = kind == :self ? "($m,$m)" : "($m,$n)"
    fig = Figure(; figkw(18, 12)..., backgroundcolor = :white)
    Label(fig[0, 1:4], "$t $nm $pair per 3-day window, $band"; halign = :left, font = :bold, fontsize = 11)
    Label(fig[1, 1:4], @sprintf("%s;  windows %d–%d mean %+.4f GW\n%s (grey outside); contours h = 500, 1000, 3000 m; %s; %s",
                                part_what(kind, m, n), first(windows), last(windows), mean(G), MASK_TXT, MOOR_TXT, scale_note);
          halign = :left, justification = :left, fontsize = 8, color = INK2)
    hm = nothing
    for (k, (w0, F, g)) in enumerate(zip(windows, maps, G))
        r, c = 2 + (k - 1) ÷ 4, 1 + (k - 1) % 4
        t1 = tc[k] - Minute(2130); t2 = tc[k] + Minute(2130)          # window start / end (00:00 .. 23:00 of day 3)
        ax = topdown_axis(fig[r, c]; title = @sprintf("win %d  %+.4f GW", w0, g), titlealign = :left, titlesize = 9,
                          subtitle = Dates.format(t1, "mm-dd") * " – " * Dates.format(t2, "mm-dd"), subtitlesize = 7.5, subtitlecolor = INK2,
                          xlabel = "", ylabel = "", xticklabelsvisible = r == 3, yticklabelsvisible = c == 1,
                          xticklabelsize = 7.5, yticklabelsize = 7.5)
        hm = plot_curvilinear!(ax, lon, lat, ifelse.(mk, 1e3 .* F, NaN); colormap = Reverse(:RdBu), colorrange = (-lim, lim),
                               nan_color = RGBf(0.86, 0.86, 0.86), highclip = colorant"#67001f", lowclip = colorant"#053061")
        contour!(ax, lon, lat, h; levels = [500, 1000, 3000], color = (:black, 0.4), linewidth = 0.5)
        add_moorings!(ax; ms = 5)
    end
    Colorbar(fig[2:3, 5], hm; label = "mW m⁻²  (> 0: waves gain)", labelsize = 9, ticklabelsize = 8, width = 8)
    colgap!(fig.layout, 5); rowgap!(fig.layout, 3)
    savefig(file, fig)
    return G
end

pair_geo() = (NCDataset(g -> (g["lon_rho"][:, :], g["lat_rho"][:, :], g["h"][:, :]), GRID)...,
              NCDataset(d -> (d["mask"][:, :] .== 1, d["dA"][:, :]), joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))...)
sig_lim(maps, mk) = round(1e3 * quantile(abs.(vcat([F[mk] for F in maps]...)), 0.98); sigdigits = 1)

# Fig 7: Rn2 sym / anti (1,0), (2,1), one shared colour scale
function fig_rn2_pair_windows(band = BAND; windows = TWIN)
    geo = pair_geo(); _, _, tc = term_integrals(band; windows)
    parts = [("sym", 1, 0, :sym), ("anti", 1, 0, :anti), ("sym", 2, 1, :sym), ("anti", 2, 1, :anti)]
    Mp = pair_window_maps("Rn2", band, parts; windows)
    lim = sig_lim([F for p in parts for F in Mp[p]], geo[4])
    println("$band, mask $MASK_TAG: Rn2 pair parts per window $(first(windows))-$(last(windows)), shared colour limit ±$lim mW/m2")
    for p in parts
        (nm, m, n, _) = p
        G = draw_pair_windows("Rn2", band, p, Mp[p], lim, tc, windows, geo, "rn2_pair_windows_$(nm)$(m)$(n)_$(band)_$MASK_TAG.png";
                              scale_note = "same colour scale in all four Rn2 pair figures")
        @printf("  %-4s (%d,%d) GW: %s  (mean %.3f)\n", nm, m, n, join([@sprintf("%7.3f", g) for g in G]), mean(G))
    end
end

"rn2windows" in FIGS && fig_rn2_pair_windows()

# Fig 8 (window_avg/<mask>/): every term (WMF_PLOT_TERMS, default all eight) and every mode pair of 0..MMAX:
# self X[m,m] (m = 0..MMAX) and sym / anti for m > n, 8 window panels each, colour scale per figure
function fig_pair_windows_all(band = BAND; terms = TERMS, windows = TWIN)
    geo = pair_geo(); _, _, tc = term_integrals(band; windows)
    sub = joinpath("window_avg", MASK_TAG)
    mkpath(joinpath(fig_dir, sub)); CHECK_DIR === nothing || mkpath(joinpath(CHECK_DIR, sub))
    parts = vcat([("self", m, m, :self) for m in 0:MMAX], [(k, m, n, kd) for m in 1:MMAX for n in 0:m-1 for (k, kd) in (("sym", :sym), ("anti", :anti))])
    for t in terms
        Mp = pair_window_maps(t, band, parts; windows)
        println("$t $band, mask $MASK_TAG, windows $(first(windows))-$(last(windows)): GW per window | colour limit")
        for p in parts
            (nm, m, n, _) = p
            lim = sig_lim(Mp[p], geo[4]); lim > 0 || (lim = 1e-6)
            G = draw_pair_windows(t, band, p, Mp[p], lim, tc, windows, geo, joinpath(sub, "$(t)_$(nm)$(m)$(n)_$(band)_$MASK_TAG.png");
                                  scale_note = "colour scale of this figure (98th pct of |value|)")
            @printf("  %-4s %-4s (%d,%d) %s | ±%g mW/m2\n", t, nm, m, n, join([@sprintf("%8.4f", g) for g in G]), lim)
        end
        empty!(Mp); GC.gc()
    end
end

"windowavg" in FIGS && fig_pair_windows_all(; terms = split(get(ENV, "WMF_PLOT_TERMS", join(TERMS, ",")), ","))

# ---------------------------------------------------------------- Fig 9: self / symmetric / scattering per window
# Per window 1-10, from step 12's mode-pair area integrals I[m, n] (m, n = 0..MMAX) over the mask:
#   self    = Σ_m I[m, m];  offdiag = Σ_{m≠n} I[m, n] (the symmetric part; the antisymmetric part cancels in the sum)
#   Π_k     = Σ_{m≤k} Σ_{n>k} X^A[m, n],  X^A[m, n] = (I[m, n] − I[n, m]) / 2: energy moved from modes ≤ k to modes > k
#             (> 0 forward, toward higher modes), reading X[m, n] as the transfer into mode n
# and the semidiurnal energy of modes 0..MMAX over the mask per window [J]:
#   mode 0:  ½ ρ0 H ⟨u_bt² + v_bt²⟩ + ½ ⟨p_bt²⟩ / (ρ0 g);   mode n ≥ 1:  ½ ρ0 (⟨H u_n²⟩ + ⟨H v_n²⟩) + ½ ⟨H p_n²⟩ / (ρ0 c_n²)
# Version "norm" divides every term by that energy (% of E per day): removes the spring-neap cycle.
function band_energy(band; windows = 1:10, mmax = MMAX)
    his = let d = BASE * "$RUN/after_joint/"; d * first(filter(startswith("roms_his."), readdir(d))) end
    rho0 = NCDataset(d -> Float64(d.attrib["rho0"]), his); g = 9.81
    h = NCDataset(g_ -> Float64.(g_["h"].var[:, :]), GRID)
    mk, dA = NCDataset(d -> (d["mask"][:, :] .== 1, Float64.(d["dA"][:, :])), joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    wf(v, w) = (d = joinpath(mean_root, v); joinpath(d, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d)))))
    E = zeros(mmax + 1, length(windows))
    for (k, w) in enumerate(windows)
        H = h .+ NCDataset(d -> Float64.(d["zeta_window"].var[:, :, 1]), wf("zeta_window", w))
        ub = NCDataset(d -> d["u_bt_$band"].var[:, :, :], wf("u_bt_$band", w)); vb = NCDataset(d -> d["v_bt_$band"].var[:, :, :], wf("v_bt_$band", w))
        u2 = dropdims(mean(Float64.(ub) .^ 2, dims = 3), dims = 3); v2 = dropdims(mean(Float64.(vb) .^ 2, dims = 3), dims = 3); ub = vb = nothing
        nx, ny = size(H); ur2 = zeros(nx, ny); vr2 = zeros(nx, ny)                     # u², v² moved to rho points
        ur2[2:nx-1, :] .= (u2[1:nx-2, :] .+ u2[2:nx-1, :]) ./ 2; vr2[:, 2:ny-1] .= (v2[:, 1:ny-2] .+ v2[:, 2:ny-1]) ./ 2
        pb2 = NCDataset(d -> dropdims(mean(Float64.(d["p_bt_$band"].var[:, :, :]) .^ 2, dims = 3), dims = 3), wf("p_bt_$band", w))
        e0 = 0.5rho0 .* H .* (ur2 .+ vr2) .+ 0.5 .* pb2 ./ (rho0 * g)
        E[1, k] = sum(e0[mk] .* dA[mk])
        Hu = NCDataset(d -> Float64.(d["u_nvar"].var[:, :, 1:mmax]), wf("u_n_$band", w))
        Hv = NCDataset(d -> Float64.(d["v_nvar"].var[:, :, 1:mmax]), wf("v_n_$band", w))
        Hp = NCDataset(d -> Float64.(d["p_nvar"].var[:, :, 1:mmax]), wf("p_n_$band", w))
        c = NCDataset(d -> Float64.(d["c"].var[:, :, 1:mmax]), wf("modes10", w))
        for n in 1:mmax
            en = 0.5rho0 .* (Hu[:, :, n] .+ Hv[:, :, n]) .+ 0.5 .* Hp[:, :, n] ./ (rho0 .* c[:, :, n] .^ 2)
            E[n+1, k] = sum(en[mk] .* dA[mk])
        end
    end
    return E
end

# Π groups per variant: (label, terms, color). base: An1+An3 vs Rn1+Rn2;  anall: all An vs Rn1+Rn2;
# keape: Rn1+Rn2 vs KE advection (An1+An2) vs APE advection (An3+An4+An5).  WMF_DECOMP_VARIANTS=base,anall,keape
const PI_GROUPS = Dict(
    "base"  => [("An1 + An3 (advective)", ["An1", "An3"], C_AN), ("Rn1 + Rn2 (refractive)", ["Rn1", "Rn2"], C_RN)],
    "anall" => [("An1–An5 (advective)", ["An1", "An2", "An3", "An4", "An5"], C_AN), ("Rn1 + Rn2 (refractive)", ["Rn1", "Rn2"], C_RN)],
    "keape" => [("Rn1 + Rn2 (refractive)", ["Rn1", "Rn2"], C_RN), ("An1+An2 (KE adv.)", ["An1", "An2"], C_AN),
                ("An3+An4+An5 (APE adv.)", ["An3", "An4", "An5"], colorant"#00b894")])
function fig_decomp_time(band = BAND; mmax = MMAX, variants = split(get(ENV, "WMF_DECOMP_VARIANTS", "base"), ","))
    wall = 1:10; k = 1:mmax+1
    _, _, tc = term_integrals(band; windows = wall)
    t0 = round(tc[1] - Hour(36), Day); x = Dates.value.(tc .- t0) ./ 86_400_000
    I = NCDataset(joinpath(mean_root, "mask", "AnRn_area_$MASK_TAG.nc")) do d
        iw = [findfirst(==(w), Int.(d["window"][:])) for w in wall]
        Dict(t => Float64.(d["$(t)_$(band)_int"][k, k, iw]) for t in TERMS)
    end
    selfp(A) = [sum(A[m, m, i] for m in k) for i in wall]
    offd(A)  = [sum(A[:, :, i]) - sum(A[m, m, i] for m in k) for i in wall]
    Π(A, kk) = [sum((A[m+1, n+1, i] - A[n+1, m+1, i]) / 2 for m in 0:kk for n in kk+1:mmax) for i in wall]
    E = band_energy(band; windows = wall, mmax); Et = vec(sum(E, dims = 1))
    S = Dict{String, Vector{Float64}}()
    for t in ("Rn1", "Rn2", "Rn3"); S["$t self"] = selfp(I[t]); S["$t offdiag"] = offd(I[t]); end
    for v in variants, (lab, ts, _) in PI_GROUPS[v], kk in (0, 1); S["Π$kk $(join(ts, "+"))"] = sum(Π(I[t], kk) for t in ts); end
    for t in ("An1", "An2", "An3", "An4", "An5"); S["$t total"] = [sum(I[t][:, :, i]) for i in wall]; end
    println("$band, mask $MASK_TAG, modes 0-$mmax, per window 1-10 [GW]; energy [PJ]")
    for l in sort(collect(keys(S))); @printf("  %-12s %s\n", l, join([@sprintf("%8.3f", v / 1e9) for v in S[l]])); end
    @printf("  %-12s %s\n  %-12s %s\n", "E0", join([@sprintf("%8.2f", v / 1e15) for v in E[1, :]]), "E1-$mmax", join([@sprintf("%8.2f", v / 1e15) for v in vec(sum(E[2:end, :], dims = 1))]))
    for v in variants, (ver, sc, unit) in (("gw", fill(1e-9, 10), "GW"), ("norm", 100 * 86400 ./ Et, "% of E per day"))
        G = PI_GROUPS[v]
        fig = Figure(; figkw(19, 18)..., backgroundcolor = :white)
        Label(fig[0, 1:3], "Background exchange and scattering per window, $band, modes 0–$mmax" * (ver == "norm" ? ", ÷ D2 energy" : "");
              halign = :left, font = :bold, fontsize = 11)
        Label(fig[1, 1:3], "area integral over $MASK_TAG ($MASK_TXT)" * (ver == "norm" ? "; ÷ the window's semidiurnal energy, modes 0–$mmax, over the mask (g)" : "") *
              "\nrow 1: Rn exchange with the background, self Σ X[m,m] (solid), symmetric off-diagonal Σ_{m≠n} X[m,n] (dashed), > 0 waves gain\n" *
              "row 2: scattering Πₖ = Σ_{m≤k<n} (X[m,n] − X[n,m])/2, > 0 forward (to higher modes), X[m,n] read as into mode n\n" *
              "row 3: An total, transport by the mean flow = flux through the mask edge (depends on the mask);  shaded: windows 1, 10 (filter edges)";
              halign = :left, justification = :left, fontsize = 7.5, color = INK2)
        axk = (; xgridvisible = false, ygridcolor = (:black, 0.08), rightspinevisible = false, topspinevisible = false, leftspinecolor = INK2,
               bottomspinecolor = INK2, titlealign = :left, titlesize = 9.5, xticks = 0:6:30, xticklabelsize = 8, yticklabelsize = 8)
        function deco!(ax); vspan!(ax, [0, 27], [3, 30]; color = (:black, 0.06)); hlines!(ax, [0]; color = INK, linewidth = 0.8); xlims!(ax, 0, 30); end
        pl!(ax, y, c; ls = :solid, label = nothing) = (lines!(ax, x, y; color = c, linewidth = 1.8, linestyle = ls, label = label);
                                                       scatter!(ax, x, y; color = c, markersize = 6, strokecolor = :white, strokewidth = 1))
        xl = "days since $(Dates.format(t0, "yyyy-mm-dd"))"
        # row 1: Rn1, Rn2, Rn3 self / offdiag
        ax1 = [Axis(fig[2, c]; title = "($('a' + c - 1)) $t", ylabel = c == 1 ? unit : "", axk...) for (c, t) in enumerate(("Rn1", "Rn2", "Rn3"))]
        for (c, t) in enumerate(("Rn1", "Rn2", "Rn3"))
            deco!(ax1[c]); col = C_TERM[t]
            lines!(ax1[c], x, (S["$t self"] .+ S["$t offdiag"]) .* sc; color = (:black, 0.3), linewidth = 1, label = "total (self + sym)")
            pl!(ax1[c], S["$t self"] .* sc, col; label = "self")
            pl!(ax1[c], S["$t offdiag"] .* sc, col; ls = :dash, label = "sym off-diag")
        end
        linkyaxes!(ax1...)
        # row 2: Π0, Π1
        ax2 = [Axis(fig[3, c]; title = c == 1 ? "(d) Π₀: barotropic → baroclinic" : "(e) Π₁: mode 1 → modes 2–$mmax", ylabel = c == 1 ? unit : "", axk...) for c in 1:2]
        for (c, kk) in enumerate((0, 1))
            deco!(ax2[c])
            for (lab, ts, col) in G; pl!(ax2[c], S["Π$kk $(join(ts, "+"))"] .* sc, col; label = lab); end
        end
        linkyaxes!(ax2...)
        Legend(fig[3, 3], [[LineElement(color = INK2, linewidth = 1.8)], [LineElement(color = INK2, linewidth = 1.8, linestyle = :dash)],
                           [LineElement(color = (:black, 0.3), linewidth = 1)], [[LineElement(color = col, linewidth = 1.8)] for (_, _, col) in G]...],
               ["self", "sym off-diagonal", "total (self + sym)", first.(G)...];
               framevisible = false, labelsize = 8.5, patchsize = (18, 6), tellwidth = false, halign = :left)
        # row 3: An totals, energy
        ax3 = Axis(fig[4, 1:2]; title = "(f) An total: transport / boundary flux", ylabel = unit, xlabel = xl, axk...)
        deco!(ax3)
        for t in ("An1", "An2", "An3", "An4", "An5"); pl!(ax3, S["$t total"] .* sc, C_TERM[t]; label = t); end
        Legend(fig[5, 1:2], ax3; orientation = :horizontal, framevisible = false, labelsize = 8, patchsize = (16, 6))
        ax4 = Axis(fig[4, 3]; title = "(g) semidiurnal energy", ylabel = "PJ", xlabel = xl, axk...)
        vspan!(ax4, [0, 27], [3, 30]; color = (:black, 0.06)); xlims!(ax4, 0, 30)
        pl!(ax4, E[1, :] ./ 1e15, colorant"#6a4ce2"; label = "mode 0")
        pl!(ax4, vec(sum(E[2:end, :], dims = 1)) ./ 1e15, colorant"#00b894"; label = "modes 1–$mmax")
        lines!(ax4, x, Et ./ 1e15; color = INK, linewidth = 1.2, label = "total")
        ylims!(ax4, 0, 1.15 * maximum(Et) / 1e15)
        Legend(fig[5, 3], ax4; orientation = :horizontal, nbanks = 2, framevisible = false, labelsize = 8, patchsize = (14, 6))
        for a in vcat(ax1, ax2); a.xticklabelsvisible = true; end
        rowgap!(fig.layout, 6); colgap!(fig.layout, 10)
        savefig("decomp_time_$(ver)_$(band)_m0-$(mmax)_$MASK_TAG" * (v == "base" ? "" : "_$v") * ".png", fig)
    end
end

"decomp" in FIGS && fig_decomp_time()

# ---------------------------------------------------------------- Fig 10: bars split by mode and by matrix part
# From the per-window area matrices X[m, n] (X[m,n] read as into mode n), mean of windows TWIN ± std:
#   mode n gain = Σ_m X[m,n] = self X[n,n] + sym Σ_{m≠n} (X[m,n]+X[n,m])/2 + anti Σ_{m≠n} (X[m,n]−X[n,m])/2
#   all modes:    self Σ X[m,m], sym Σ_{m≠n} X[m,n], anti as forward scattering Σ_{m<n} (X[m,n]−X[n,m])/2
#                 (the anti part summed over the receiving mode is exactly zero)
const C_MODE = [colorant"#9ecae1", colorant"#4a98d0", colorant"#1f63b0", colorant"#5a3aa8", colorant"#2a124f"]   # modes 0-4, light→dark
const C_PARTS = Dict("self" => colorant"#257de0", "sym" => colorant"#f2a600", "anti" => colorant"#6a4ce2")
function fig_bar_parts(band = BAND; mmax = MMAX)
    k = 1:mmax+1; nm = length(k); nw = length(TWIN)
    X = NCDataset(joinpath(mean_root, "mask", "AnRn_area_$MASK_TAG.nc")) do d
        iw = [findfirst(==(w), Int.(d["window"][:])) for w in TWIN]
        Dict(t => Float64.(d["$(t)_$(band)_int"][k, k, iw]) ./ 1e9 for t in TERMS)          # GW
    end
    # per term: modes (nm × nw) for self / sym / anti / total; all-mode parts (nw)
    P = Dict{Tuple{String, String}, Matrix{Float64}}(); A = Dict{Tuple{String, String}, Vector{Float64}}()
    for t in TERMS
        x = X[t]; xs = (x .+ permutedims(x, (2, 1, 3))) ./ 2; xa = (x .- permutedims(x, (2, 1, 3))) ./ 2
        P[(t, "self")] = hcat([[x[n, n, i] for n in k] for i in 1:nw]...)
        P[(t, "sym")]  = hcat([[sum(xs[m, n, i] for m in k if m != n) for n in k] for i in 1:nw]...)
        P[(t, "anti")] = hcat([[sum(xa[m, n, i] for m in k if m != n) for n in k] for i in 1:nw]...)
        P[(t, "total")] = hcat([[sum(x[m, n, i] for m in k) for n in k] for i in 1:nw]...)
        maximum(abs.(P[(t, "self")] .+ P[(t, "sym")] .+ P[(t, "anti")] .- P[(t, "total")])) < 1e-9 || @warn "parts do not add up" t
        A[(t, "self")] = vec(sum(P[(t, "self")], dims = 1)); A[(t, "sym")] = vec(sum(P[(t, "sym")], dims = 1))
        A[(t, "anti")] = [sum(xa[m, n, i] for m in k for n in k if m < n) for i in 1:nw]
    end
    println("$band, modes 0-$mmax, mask $MASK_TAG, windows $(first(TWIN))-$(last(TWIN)): mean [GW]")
    @printf("  %-4s %8s %8s %8s   %s\n", "term", "self", "sym", "fwd-anti", join(["mode $(n-1)" for n in k], "  "))
    for t in TERMS
        @printf("  %-4s %8.4f %8.4f %8.4f   %s\n", t, mean(A[(t, "self")]), mean(A[(t, "sym")]), mean(A[(t, "anti")]),
                join([@sprintf("%7.4f", mean(P[(t, "total")][n, :])) for n in k], " "))
    end
    axk = (; xgridvisible = false, ygridcolor = (:black, 0.08), leftspinevisible = false, rightspinevisible = false, topspinevisible = false,
           bottomspinecolor = INK2, ytickcolor = INK2, xticksvisible = false, titlealign = :left, titlesize = 10, yticklabelsize = 8)
    xt = (1:length(TERMS), ["$t\n$(TERM_TXT[t])" for t in TERMS])
    sub = "mean of windows $(first(TWIN))–$(last(TWIN)), ±1 std; $MASK_TXT; > 0: waves gain"
    # grouped bars: vals[g][term] = vector over windows
    function groups!(ax, vals, cols; w = 0.8, labels = false)
        G = length(vals); bw = w / G
        hlines!(ax, [0]; color = INK, linewidth = 1)
        for g in 1:G
            xs = (1:length(TERMS)) .+ (g - (G + 1) / 2) * bw
            μ = [mean(v) for v in vals[g]]; σ = [std(v) for v in vals[g]]
            barplot!(ax, xs, μ; width = bw * 0.88, color = cols[g], strokewidth = 0)
            errorbars!(ax, xs, μ, σ; color = INK, whiskerwidth = 3, linewidth = 0.8)
            labels && for (x_, m, s) in zip(xs, μ, σ)
                text!(ax, x_, m >= 0 ? m + s : m - s; text = @sprintf("%.3f", m), align = (m >= 0 ? :left : :right, :center),
                      offset = (0, m >= 0 ? 3 : -3), fontsize = 6.5, color = INK, rotation = π / 2)
            end
        end
        vlines!(ax, 1.5:1:length(TERMS)-0.5; color = (:black, 0.06), linewidth = 0.8)
        vlines!(ax, [5.5]; color = (:black, 0.25), linewidth = 0.8)                 # An | Rn
    end
    modevals(part) = [[P[(t, part)][n, :] for t in TERMS] for n in k]
    modeleg(f) = Legend(f, [PolyElement(color = C_MODE[n]) for n in k], ["mode $(n-1)" for n in k];
                        orientation = :horizontal, framevisible = false, labelsize = 9, patchsize = (12, 8))
    # (1) by mode
    fig = Figure(; figkw(19, 10.5)..., backgroundcolor = :white)
    ax = Axis(fig[1, 1]; ylabel = "area integral (GW)", xticks = xt, xticklabelsize = 8.5, axk...,
              title = "Wave–mean flow terms by mode, $band", subtitle = sub * "\nmode n gain = Σₘ X[m,n] (X[m,n] read as into mode n); bars add up to the term total",
              subtitlesize = 8, subtitlecolor = INK2)
    groups!(ax, modevals("total"), C_MODE); modeleg(fig[2, 1])
    rowgap!(fig.layout, 4); savefig("bar_terms_bymode_$(band)_m0-$(mmax)_$MASK_TAG.png", fig)
    # (2) by part
    fig = Figure(; figkw(19, 10.5)..., backgroundcolor = :white)
    ax = Axis(fig[1, 1]; ylabel = "area integral (GW)", xticks = xt, xticklabelsize = 8.5, axk...,
              title = "Wave–mean flow terms by matrix part, $band, modes 0–$mmax",
              subtitle = sub * "\nself Σ X[m,m] + sym Σ_{m≠n} X[m,n] = term total\nanti: forward scattering Σ_{m<n} (X[m,n] − X[n,m])/2 (moves energy between modes, net 0)",
              subtitlesize = 8, subtitlecolor = INK2)
    pn = ("self", "sym", "anti")
    groups!(ax, [[A[(t, p)] for t in TERMS] for p in pn], [C_PARTS[p] for p in pn]; labels = true)
    lo = minimum(minimum(mean(A[(t, p)]) - std(A[(t, p)]) for t in TERMS) for p in pn); hi = maximum(maximum(mean(A[(t, p)]) + std(A[(t, p)]) for t in TERMS) for p in pn)
    ylims!(ax, lo - 0.18 * (hi - lo), hi + 0.18 * (hi - lo))                     # room for the rotated value labels
    Legend(fig[2, 1], [PolyElement(color = C_PARTS[p]) for p in pn], ["self (diagonal)", "sym off-diagonal", "anti: forward scattering (low → high modes)"];
           orientation = :horizontal, framevisible = false, labelsize = 9, patchsize = (12, 8))
    rowgap!(fig.layout, 4); savefig("bar_terms_byparts_$(band)_m0-$(mmax)_$MASK_TAG.png", fig)
    # (3) by mode and part
    fig = Figure(; figkw(19, 22)..., backgroundcolor = :white)
    Label(fig[0, 1], "Wave–mean flow terms by mode and matrix part, $band"; halign = :left, font = :bold, fontsize = 11)
    Label(fig[1, 1], sub * "\nmode n: self X[n,n],  sym Σ_{m≠n} (X[m,n] + X[n,m])/2,  anti Σ_{m≠n} (X[m,n] − X[n,m])/2 (net scattering into mode n; sums to 0 over n)\n" *
          "the three rows add up to the by-mode bars;  X[m,n] read as into mode n";
          halign = :left, justification = :left, fontsize = 8, color = INK2)
    axs = Axis[]
    for (r, (p, ttl)) in enumerate((("self", "(a) self: X[n,n]"), ("sym", "(b) sym off-diagonal into mode n"), ("anti", "(c) anti: net scattering into mode n")))
        ax = Axis(fig[r+1, 1]; ylabel = "GW", title = ttl, xticks = xt, xticklabelsize = 8, xticklabelsvisible = r == 3, axk...)
        groups!(ax, modevals(p), C_MODE); push!(axs, ax)
    end
    linkyaxes!(axs...); modeleg(fig[5, 1])
    rowgap!(fig.layout, 5); savefig("bar_terms_bymode_parts_$(band)_m0-$(mmax)_$MASK_TAG.png", fig)
end

"barparts" in FIGS && fig_bar_parts()

# ---------------------------------------------------------------- Fig 11: modal amplitudes vs time at one point
# Hourly modal amplitudes of modes 0..MMAX (mode 0 = u_bt moved to rho, p_bt; modes ≥ 1 = u_n, p_n of step 9) at the
# slope point of plot_ssh_windows.jl, the 10 windows joined end to end, windows shaded as in the SSH figure.
# Each window has its own modes (window-mean N², ζ), so a jump at a window boundary would show the projection is not
# continuous. Measure: |x(first record of w+1) − x(last record of w)| / median |hourly change inside the windows| (≈ 1 = smooth).
# grey steps: ± √2 rms of each window (the amplitude the window-mean terms see).
# WMF_SSH_LON / WMF_SSH_LAT pick the point (default 312.35 E, 3.02 N, h ≈ 950 m), as plot_ssh_windows.jl.
function fig_modal_amp_time(band = BAND; mmax = MMAX, windows = 1:10)
    lon0 = parse(Float64, get(ENV, "WMF_SSH_LON", "312.35")); lat0 = parse(Float64, get(ENV, "WMF_SSH_LAT", "3.02"))
    lon, lat, h = NCDataset(g -> (g["lon_rho"][:, :], g["lat_rho"][:, :], g["h"][:, :]), GRID)
    I0 = argmin(((lon .- lon0) .* cosd(lat0)) .^ 2 .+ (lat .- lat0) .^ 2); i0, j0 = Tuple(I0)
    wf(v, w) = (d = joinpath(mean_root, v); joinpath(d, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d)))))
    t = DateTime[]; wid = Int[]; U = zeros(0, mmax + 1); P = zeros(0, mmax + 1)
    for w in windows
        tt = NCDataset(d -> d["ocean_time"][:], wf("u_n_$band", w)); nt = length(tt)
        u = zeros(nt, mmax + 1); p = zeros(nt, mmax + 1)
        NCDataset(wf("u_bt_$band", w)) do d; a = d["u_bt_$band"].var; u[:, 1] .= 0.5 .* (a[i0-1, j0, :] .+ a[i0, j0, :]); end
        p[:, 1] .= NCDataset(d -> d["p_bt_$band"].var[i0, j0, :], wf("p_bt_$band", w))
        u[:, 2:end] .= permutedims(NCDataset(d -> d["u_n"].var[i0, j0, 1:mmax, :], wf("u_n_$band", w)))
        p[:, 2:end] .= permutedims(NCDataset(d -> d["p_n"].var[i0, j0, 1:mmax, :], wf("p_n_$band", w)))
        append!(t, tt); append!(wid, fill(w, nt)); U = vcat(U, u); P = vcat(P, p)
    end
    t0 = round(t[1], Day, RoundDown); x = Dates.value.(t .- t0) ./ 86_400_000
    issorted(t) && all(diff(x) .≈ 1 / 24) || @warn "records not hourly and continuous across the windows"
    bnd = findall(diff(wid) .!= 0)                                    # last record of each window but the last
    inside = setdiff(1:length(t)-1, bnd)
    jump(a) = (abs.(a[bnd .+ 1] .- a[bnd]) ./ median(abs.(diff(a)[inside])))
    ws = [findall(==(w), wid) for w in windows]; xs = [x[r[1]] for r in ws]; xe = [x[r[end]] + 1 / 24 for r in ws]
    @printf("%s at %.2fE %.2fN (i %d, j %d), h %.0f m: window-boundary jump / median hourly change (≈ 1 = smooth)\n",
            band, lon[I0], lat[I0], i0, j0, h[I0])
    for (q, A) in (("u", U), ("p", P)), n in 0:mmax
        r = jump(A[:, n+1]); @printf("  %s mode %d: median %.2f, max %.2f\n", q, n, median(r), maximum(r))
    end
    fig = Figure(; figkw(19, 21)..., backgroundcolor = :white)
    Label(fig[0, 1:2], "Modal amplitudes at the slope point, $band, joined over the windows"; halign = :left, font = :bold, fontsize = 11)
    Label(fig[1, 1:2], @sprintf("%.2f°E, %.2f°N, h = %.0f m (grid i %d, j %d); hourly; mode 0 = u_bt (ξ, at rho), p_bt; modes ≥ 1 = u_n (ξ), p_n of step 9\n", lon[I0], lat[I0], h[I0], i0, j0) *
          "each window has its own modes (window-mean N², ζ); shaded: windows (grey: 1, 10, filter edges); grey steps: ± √2 rms per window\n" *
          "J = median over the 9 window boundaries of |jump across the boundary| / median |hourly change| (≈ 1: no break at the boundaries)";
          halign = :left, justification = :left, fontsize = 7.5, color = INK2)
    axk = (; xgridvisible = false, ygridcolor = (:black, 0.08), rightspinevisible = false, topspinevisible = false, leftspinecolor = INK2,
           bottomspinecolor = INK2, titlealign = :left, titlesize = 9, xticks = 0:3:30, xticklabelsize = 7.5, yticklabelsize = 7.5)
    for (c, (q, A, unit, col)) in enumerate((("u", U, "m s⁻¹", C_AN), ("p", P, "Pa", C_RN)))
        for n in 0:mmax
            a = A[:, n+1]; lim = 1.25 * maximum(abs, a)
            ax = Axis(fig[n+2, c]; title = "($('a' + 2n + c - 1)) $q, mode $n" * @sprintf("   J = %.2f", median(jump(a))),
                      ylabel = n == 0 ? unit : "", xlabel = n == mmax ? "days since $(Dates.format(t0, "yyyy-mm-dd"))" : "",
                      xticklabelsvisible = n == mmax, axk...)
            for (k, w) in enumerate(windows)
                vspan!(ax, xs[k], xe[k]; color = w in TWIN ? (isodd(w) ? (col, 0.06) : (col, 0.14)) : (:black, 0.1))
                n == 0 && text!(ax, (xs[k] + xe[k]) / 2, lim; text = "$w", align = (:center, :top), fontsize = 7, color = INK2)
            end
            hlines!(ax, [0]; color = INK2, linewidth = 0.5)
            amp = [sqrt(2) * sqrt(mean(a[r] .^ 2)) for r in ws]
            for s in (1, -1); stairs!(ax, [xs; xe[end]], s .* [amp; amp[end]]; step = :post, color = (:black, 0.45), linewidth = 0.9); end
            lines!(ax, x, a; color = col, linewidth = 0.8)
            xlims!(ax, 0, 30); ylims!(ax, -lim, lim)
        end
    end
    rowgap!(fig.layout, 4); colgap!(fig.layout, 12)
    savefig(@sprintf("modal_amp_time_%s_m0-%d_%.2fE_%.2fN.png", band, mmax, lon[I0], lat[I0]), fig)
end

"modeamp" in FIGS && fig_modal_amp_time()

# ---------------------------------------------------------------- Fig 12: the mode-n budget of step 16, grouped
# From budget/budget_<band>_<mask>_M<mmax>.nc (Fns.jl): every term is Σ_{m<=mmax} X[m, n] over the mask [W].
#   dE/dt = −∇·F + KE adv. + APE adv. + production + WI + TC + EC + D
# Two figures:
#   budget_bars_<band>_m0-4_<mask>.png   modes n = 0..4 summed; WI and TC split into mode 0 and modes 1-4, since the
#                                        sum over all of 0..4 cancels TC exactly (antisymmetric) and mixes the
#                                        barotropic wind work with the baroclinic one
#   budget_bars_<band>_m1-4_<mask>.png   baroclinic modes n = 1..4 only (m = 0..4)
# TC is split into generation TC[0,n] and topographic scattering Σ_{m=1..10} TC[m,n] (all modes of step 14, from
# AnRn_area_<mask>.nc), so the exchange with modes 5..10 is taken out of the residual: D = D(step 16) + Σ_{m≤4} TC[m,n]
# − TC[0,n] − Σ_{m=1..10} TC[m,n] = D(step 16) − Σ_{m=5..10} TC[m,n]. The sum still closes on dE/dt.
const BUDGET_GROUPS = [   # label, terms of the .nc summed (single or several)
    ("dE/dt", "tendency", ["dEdt"]),
    ("KE adv.", "An1+2", ["An1", "An2"]),
    ("APE adv.", "An3+4+5", ["An3", "An4", "An5"]),
    ("production", "Rn1+2+3", ["Rn1", "Rn2", "Rn3"]),
    ("wind", "WIn", ["WI"]),
    ("generation", "TC[0,n]", ["TCgen"]),
    ("topo scat.", "ΣTC[m,n]\nm = 1–10", ["TCscat"]),
    ("three-way", "EC1+2+3", ["EC1", "EC2", "EC3"]),
    ("flux div.", "−∇·Fn", ["divF"]),
    ("residual", "Dn", ["D"])]
const C_BUDGET = Dict("dE/dt" => colorant"#4d4d4d", "KE adv." => colorant"#257de0", "APE adv." => colorant"#00b894",
                      "production" => colorant"#f47230", "wind" => colorant"#6a4ce2", "generation" => colorant"#f2a600", "topo scat." => colorant"#9c6b00",
                      "three-way" => colorant"#d6457a", "flux div." => colorant"#1f9bb8", "residual" => colorant"#a8a8a8")

function budget_series(band; mmax = MMAX, mask_tag = MASK_TAG, windows = TWIN)
    f = joinpath(mean_root, "budget", "budget_$(band)_$(mask_tag)_M$(mmax).nc")
    NCDataset(f) do d
        wk = Int.(d["window"][:]); iw = [findfirst(==(w), wk) for w in windows]
        S = Dict(k => Float64.(d[k][1:mmax+1, iw]) ./ 1e9 for k in keys(d) if ndims(d[k]) == 2)   # GW, (mode, window)
        # TC over all modes m of step 14: generation (m = 0) and scattering (m = 1..NMODE); D without the m > mmax exchange
        I = NCDataset(joinpath(mean_root, "mask", "AnRn_area_$mask_tag.nc")) do a
            wa = Int.(a["window"][:]); Float64.(a["TC_$(band)_int"][:, 1:mmax+1, [findfirst(==(w), wa) for w in windows]]) ./ 1e9
        end
        TCm = dropdims(sum(I[1:mmax+1, :, :]; dims = 1); dims = 1)
        maximum(abs.(TCm .- S["TC"])) < 1e-6 * maximum(abs.(S["TC"])) || @warn "TC of the budget file differs from AnRn_area" maximum(abs.(TCm .- S["TC"]))
        S["TCgen"] = I[1, :, :]; S["TCscat"] = dropdims(sum(I[2:end, :, :]; dims = 1); dims = 1)
        S["D"] = S["D"] .+ S["TC"] .- S["TCgen"] .- S["TCscat"]
        S, d.attrib["dEdt_method"]
    end
end

function draw_budget_bars(bars, file; title, subtitle, nref = 0)      # nref: trailing reference bars, not in the sum
    names = first.(bars); vals = last.(bars)
    μ = mean.(vals); σ = std.(vals); x = 1:length(bars)
    fig = Figure(; figkw(length(bars) > 11 ? 25 : length(bars) > 9 ? 22 : 18, 11)..., backgroundcolor = :white)
    ax = Axis(fig[1, 1]; ylabel = "area integral (GW)", xticks = (x, [b[2] for b in bars]), xticklabelsize = 8,
              title, titlealign = :left, titlesize = 11, subtitle, subtitlesize = 8, subtitlecolor = INK2,
              xgridvisible = false, ygridcolor = (:black, 0.08), leftspinevisible = false, rightspinevisible = false,
              topspinevisible = false, bottomspinecolor = INK2, ytickcolor = INK2, xtickcolor = INK2, xticksvisible = false)
    hlines!(ax, [0]; color = INK, linewidth = 1)
    vlines!(ax, [1.5]; color = (INK2, 0.5), linewidth = 0.8, linestyle = :dash)          # tendency | the terms
    nref > 0 && vlines!(ax, [length(bars) - nref + 0.5]; color = (INK2, 0.5), linewidth = 0.8, linestyle = :dash)   # | reference
    barplot!(ax, x, μ; color = [b[3] for b in bars], gap = 0.35, strokewidth = 0)
    errorbars!(ax, x, μ, σ; color = INK, whiskerwidth = 6, linewidth = 1)
    for (i, v) in enumerate(vals)
        scatter!(ax, i .+ range(-0.12, 0.12; length = length(v)), v; color = INK2, markersize = 4)
        m = μ[i]; y = m >= 0 ? max(m + σ[i], maximum(v)) : min(m - σ[i], minimum(v))
        text!(ax, i, y; text = @sprintf("%.3f", m), align = (:center, m >= 0 ? :bottom : :top),
              offset = (0, m >= 0 ? 3 : -3), fontsize = 8, color = INK)
    end
    lo = minimum(minimum.(vals)); hi = maximum(maximum.(vals))
    ylims!(ax, min(lo, 0) - 0.15 * (hi - lo), max(hi, 0) + 0.15 * (hi - lo))
    savefig(file, fig)
    for (n, m, s) in zip(names, μ, σ); @printf("    %-22s %8.4f ± %.4f\n", replace(n, "\n" => " "), m, s); end
    @printf("    check: Σ terms − dE/dt = %.2e GW\n", sum(μ[2:end-nref]) - μ[1])
    return fig
end

function fig_budget_bars(band = BAND; mmax = MMAX)
    S, method = budget_series(band; mmax)
    term(ts, ns) = vec(sum(sum(S[t][ns .+ 1, :] for t in ts); dims = 1))      # Σ over modes ns -> (window)
    tw = "mean of windows $(first(TWIN))–$(last(TWIN)) (±1 std, dots = single windows); $MASK_TXT\nterms = Σ_{m≤$mmax} X[m,n] (TC: m ≤ 10); > 0: mode n gains; dE/dt = sum of the bars right of the dashed line"
    # modes 0..mmax, wind and TC split into n = 0 and n = 1..mmax
    bars = []
    for (lab, sub, ts) in BUDGET_GROUPS
        c = C_BUDGET[lab]
        if lab in ("wind", "topo scat.")
            push!(bars, ("$lab n=0", lab == "wind" ? "$lab\n$sub\nn = 0" : "−total\ngeneration\n(total mode 0\nloses)", (c, 0.45), term(ts, 0:0)))
            push!(bars, ("$lab n=1-$mmax", "$lab\n$sub\nn = 1–$mmax", c, term(ts, 1:mmax)))
        else
            push!(bars, (lab, "$lab\n$sub", c, term(ts, 0:mmax)))
        end
    end
    println("$band, mask $MASK_TAG, budget of modes 0-$mmax [GW] ($method)")
    draw_budget_bars(bars, "budget_bars_$(band)_m0-$(mmax)_$MASK_TAG.png"; title = "Mode-n energy budget, $band, modes 0–$mmax",
                     subtitle = tw * "\ngeneration = TC[0,n]; topo scat. = Σ_{m=1..10} TC[m,n] (n = 0: −total generation, what mode 0 loses)\nD without the m = 5–10 TC exchange; wind split into n = 0 / n = 1–$mmax")
    # baroclinic modes 1..mmax only
    bars = Any[(lab, "$lab\n$sub", C_BUDGET[lab], term(ts, 1:mmax)) for (lab, sub, ts) in BUDGET_GROUPS]
    for (lab, sub, ts) in BUDGET_GROUPS                                        # mode-0 reference: TC0, WI0
        lab in ("topo scat.", "wind") && push!(bars, ("$lab n=0", lab == "wind" ? "wind\nWI0\n(mode 0)" : "−total\ngeneration\n(total mode 0\nloses)",
                                                     (C_BUDGET[lab], 0.45), term(ts, 0:0)))
    end
    println("$band, mask $MASK_TAG, budget of modes 1-$mmax [GW] (+ mode-0 wind, topo for reference)")
    draw_budget_bars(bars, "budget_bars_$(band)_m1-$(mmax)_$MASK_TAG.png"; nref = 2,
                     title = "Mode-n energy budget, $band, baroclinic modes 1–$mmax",
                     subtitle = tw * "\ngeneration = TC[0,n]; topo scat. = Σ_{m=1..10} TC[m,n] (cancels within modes 1–$mmax: net exchange with modes 5–10); D without that exchange\n" *
                                "right of the 2nd dashed line: mode-0 wind work and −total generation Σ_{m=1..10} TC[m,0] (what mode 0 loses to modes 1–10), for reference, not in the sum")
end
"budgetbars" in FIGS && fig_budget_bars()

# ---------------------------------------------------------------- Fig 13: topographic conversion TC0, total vs modal
# total:  TC0 = −⟨p_bc(−H) U_bt·∇H⟩ [W m-2], p_bc(−H) = p_wave(bottom rho level) − p_bt + ρ0 g ζ_wave (exact: p_bt is
#         ρ0 g ζ_wave + the depth mean of p_wave), U_bt = (u_bt, v_bt) at rho, H = h + ζbar of the window (as ECs.jl).
#         Equals Σ_{n≥1} TC[0, n] for all modes (T_n0 = −φn(−H)∇H, Σ pn φn(−H) = p_bc(−H)).
# modal:  TC[0, n] of step 14 (TC_<band> files), n = 1..NMODE.
# -> tc0_maps_<band>_sp<SP>.png: (a) total, (b) Σ_{n=1..4} TC[0, n], (c) bars over the domain outside the sponge (all
#    depths), mean of windows TWIN.
#    The per-window total maps are kept in mean_root/tmean/TC0_total_<band>.nc (computed once).
include("/home/hchen54/internalwave_julia/wave_meanflow/gradients.jl")       # grad2d, rho_spacing
function tc0_total(band; windows = 1:10)
    fo = joinpath(mean_root, "tmean", "TC0_total_$band.nc")
    if isfile(fo)
        T = NCDataset(d -> (wk = Int.(d["window"][:]); all(in(wk), windows) ? d["TC0_total"].var[:, :, [findfirst(==(w), wk) for w in windows]] : nothing), fo)
        T === nothing || return Float64.(T)
    end
    h, pm, pn = NCDataset(g -> (Float64.(g["h"].var[:, :]), g["pm"].var[:, :], g["pn"].var[:, :]), GRID)
    dx, dy = rho_spacing(pm, pn); nx, ny = size(h)
    wf(v, w) = (d = joinpath(mean_root, v); joinpath(d, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d)))))
    u2r(a) = (r = similar(a, nx, ny, size(a, 3)); r[1, :, :] .= a[1, :, :]; r[nx, :, :] .= a[end, :, :];
              r[2:nx-1, :, :] .= 0.5f0 .* (a[1:end-1, :, :] .+ a[2:end, :, :]); r)
    v2r(a) = (r = similar(a, nx, ny, size(a, 3)); r[:, 1, :] .= a[:, 1, :]; r[:, ny, :] .= a[:, end, :];
              r[:, 2:ny-1, :] .= 0.5f0 .* (a[:, 1:end-1, :] .+ a[:, 2:end, :]); r)
    T = fill(NaN, nx, ny, length(windows)); t0 = time()
    for (k, w) in enumerate(windows)
        pb = NCDataset(d -> d["p_wave_$band"].var[:, :, 1, :], wf("p_wave_$band", w))                 # bottom rho level
        pbt, rho0 = NCDataset(d -> (d["p_bt_$band"].var[:, :, :], Float32(d.attrib["rho0"])), wf("p_bt_$band", w))
        ζ = NCDataset(d -> d[first(filter(x -> startswith(x, "zeta"), keys(d)))].var[:, :, :], wf("zeta_wave_$band", w))
        pbc = pb .- pbt .+ rho0 * 9.81f0 .* ζ; pb = pbt = ζ = nothing
        ub = u2r(NCDataset(d -> d["u_bt_$band"].var[:, :, :], wf("u_bt_$band", w)))
        vb = v2r(NCDataset(d -> d["v_bt_$band"].var[:, :, :], wf("v_bt_$band", w)))
        ζbar = NCDataset(d -> Float64.(d["zeta_window"].var[:, :, 1]), wf("zeta_window", w))
        Hx, Hy = grad2d(h .+ ζbar, dx, dy)
        T[:, :, k] .= .-dropdims(mean(Float64.(pbc) .* (ub .* Hx .+ vb .* Hy); dims = 3); dims = 3)
        @printf("  TC0 total %s window %d (%.1f min)\n", band, w, (time() - t0) / 60)
    end
    mkpath(dirname(fo))
    NCDataset(fo * ".tmp", "c"; attrib = ["title" => "total barotropic-to-baroclinic conversion -<p_bc(-H) U_bt>.grad H (wave_mean_plotting.jl)",
                                          "created" => string(now())]) do ds
        defDim(ds, "xi_rho", size(T, 1)); defDim(ds, "eta_rho", size(T, 2)); defDim(ds, "window", length(windows))
        defVar(ds, "window", Int32.(collect(windows)), ("window",))
        defVar(ds, "TC0_total", Float32.(T), ("xi_rho", "eta_rho", "window"); attrib = ["units" => "W m-2"])
    end
    mv(fo * ".tmp", fo; force = true)
    return T
end

function fig_tc0_maps(band = BAND; mmax = MMAX, nmode = 10)
    lon, lat, h = NCDataset(g -> (g["lon_rho"][:, :], g["lat_rho"][:, :], g["h"][:, :]), GRID)
    mk, dA = NCDataset(d -> (d["mask"][:, :] .== 1, Float64.(d["dA"][:, :])), joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    Tt = tc0_total(band; windows = TWIN)                                                     # (x, y, window)
    # modal TC[0, n] per window
    Tn = zeros(size(Tt, 1), size(Tt, 2), nmode, length(TWIN))
    for (k, w) in enumerate(TWIN)
        d = joinpath(mean_root, "TC_$band"); f = joinpath(d, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d))))
        Tn[:, :, :, k] .= NCDataset(ds -> Float64.(ds["TC_$band"].var[:, :, 1, 2:nmode+1]), f)
    end
    sp = NCDataset(d -> (d["sponge"][:, :] .== 1) .| (d["edge"][:, :] .== 1), joinpath(mean_root, "mask", "mask_$MASK_TAG.nc")); s = Int(MASK_SP)
    rg = .!sp                                                                                 # integration region: all outside the sponge
    integ(F) = (ok = rg .& .!isnan.(F); sum(F[ok] .* dA[ok]) / 1e9)                         # GW
    groups = [("mode 1", 1:1), ("mode 2", 2:2), ("mode 3", 3:3), ("mode 4", 4:4), ("modes 5–$nmode", 5:nmode),
              ("modes 1–$mmax", 1:mmax), ("modes 1–$nmode", 1:nmode)]
    G = [[integ(dropdims(sum(Tn[:, :, ns, k]; dims = 3); dims = 3)) for k in eachindex(TWIN)] for (_, ns) in groups]
    push!(G, [integ(Tt[:, :, k]) for k in eachindex(TWIN)])
    labs = [first.(groups); "total"]; μ = mean.(G); σ = std.(G); tot = μ[end]
    println("$band, TC0 over the domain outside the $(s)-pt sponge (all depths), mean of windows $(first(TWIN))-$(last(TWIN)) [GW]")
    for (l, m, s) in zip(labs, μ, σ); @printf("    %-12s %8.4f ± %.4f  (%5.1f%% of total)\n", l, m, s, 100m / tot); end
    # maps: time means, sponge grey
    Mt = dropdims(mean(Tt; dims = 3); dims = 3); Mm = dropdims(mean(sum(Tn[:, :, 1:mmax, :]; dims = 3); dims = (3, 4)); dims = (3, 4))
    lim = round(1e3 * quantile(abs.(filter(!isnan, Mt[rg .& mk])), 0.98); sigdigits = 1)
    fig = Figure(; figkw(24, 9.5)..., backgroundcolor = :white)
    Label(fig[0, 1:4], "Barotropic-to-baroclinic conversion TC₀, $band, mean of windows $(first(TWIN))–$(last(TWIN))";
          halign = :left, font = :bold, fontsize = 11)
    Label(fig[1, 1:4], "(a) −⟨p_bc(−H) U_bt⟩·∇H from the bottom wave pressure;  (b) Σ_{n=1..$mmax} TC[0,n] of the modes;  TC[m,n] = from mode m into mode n; > 0: baroclinic waves gain\n" *
          "grey: $(s)-pt sponge (masked out); contours h = 200, 500, 1000, 3000 m; bars: area integral over the whole domain outside the sponge, all depths (±1 std over windows)";
          halign = :left, justification = :left, fontsize = 8, color = INK2)
    hm = nothing
    for (k, (ttl, F)) in enumerate((("(a) barotropic → baroclinic, total", Mt), ("(b) barotropic → modes 1–$mmax: Σₙ₌₁⁴ TC[0,n]", Mm)))
        ax = topdown_axis(fig[2, k]; title = ttl, titlealign = :left, titlesize = 10,
                          xlabel = "Longitude", ylabel = k == 1 ? "Latitude" : "", yticklabelsvisible = k == 1)
        hm = plot_curvilinear!(ax, lon, lat, ifelse.(sp, NaN, 1e3 .* F); colormap = Reverse(:RdBu), colorrange = (-lim, lim),
                               nan_color = RGBf(0.86, 0.86, 0.86), highclip = colorant"#67001f", lowclip = colorant"#053061")
        contour!(ax, lon, lat, h; levels = [200, 500, 1000, 3000], color = (:black, 0.35), linewidth = 0.5)
    end
    Colorbar(fig[2, 3], hm; label = "mW m⁻²", labelsize = 9, ticklabelsize = 8, width = 8)
    x = 1:length(labs)
    col = [i <= 5 ? C_MODE[min(i, 5)] : (i == length(labs) ? colorant"#4d4d4d" : colorant"#f2a600") for i in x]
    axb = Axis(fig[2, 4]; title = "(c) TC₀ outside the sponge (GW)", titlealign = :left, titlesize = 10,
               xticks = (x, replace.(labs, "modes " => "", "mode " => "")), xticklabelsize = 8, xlabel = "mode", xlabelsize = 9,
               ylabel = "GW", ylabelsize = 9, xgridvisible = false, ygridcolor = (:black, 0.08),
               leftspinevisible = false, rightspinevisible = false, topspinevisible = false, bottomspinecolor = INK2,
               ytickcolor = INK2, xticksvisible = false)
    hlines!(axb, [0]; color = INK, linewidth = 1)
    barplot!(axb, x, μ; color = col, gap = 0.3, strokewidth = 0)
    errorbars!(axb, x, μ, σ; color = INK, whiskerwidth = 5, linewidth = 1)
    for i in x
        text!(axb, i, μ[i] >= 0 ? μ[i] + σ[i] : μ[i] - σ[i]; text = @sprintf("%.0f%%", 100μ[i] / tot),
              align = (:center, μ[i] >= 0 ? :bottom : :top), offset = (0, μ[i] >= 0 ? 2 : -2), fontsize = 7.5, color = INK)
    end
    lo = minimum(μ .- σ); hi = maximum(μ .+ σ); ylims!(axb, min(lo, 0) - 0.12(hi - lo), hi + 0.12(hi - lo))
    colsize!(fig.layout, 4, Relative(0.3)); colgap!(fig.layout, 6); colgap!(fig.layout, 3, 22); rowgap!(fig.layout, 2)
    savefig("tc0_maps_$(band)_sp$(s).png", fig)
    return fig
end
"tcmap" in FIGS && fig_tc0_maps()

# ---------------------------------------------------------------- Fig 13b: mode-1 generation and scattering maps
# TC[m,n] = from mode m into mode n (as the budget). (a) TC[0,1]: barotropic -> mode 1 (generation);
# (b) Σ_{m=2..10} TC[1,m]: mode 1 -> modes 2-10 (> 0: mode 1 loses, = −Σ TC[m,1]). Time mean of windows TWIN, W m-2.
# zoom = nothing: full domain (sponge grey, outline of the zoom grid WMF_ZOOM_GRID); zoom = true: limits of that grid's
# outline, moorings by type. -> tc_mode1_<band>_full.png / tc_mode1_<band>_zoom<tag>.png
const ZOOM_GRID = get(ENV, "WMF_ZOOM_GRID", BASE * "new_design_fix/roms_grd_900m_1104.nc")
grid_outline(f) = NCDataset(f) do g
    x = mod.(Float64.(g["lon_rho"][:, :]), 360); y = Float64.(g["lat_rho"][:, :])
    b = vcat([(i, 1) for i in 1:size(x, 1)], [(size(x, 1), j) for j in 2:size(x, 2)],
             [(i, size(x, 2)) for i in size(x, 1)-1:-1:1], [(1, j) for j in size(x, 2)-1:-1:1])
    [x[i, j] for (i, j) in b], [y[i, j] for (i, j) in b]
end
function inpoly(px, py, X, Y)                                         # ray casting, closed polygon X, Y
    c = false; n = length(X)
    for i in 1:n
        j = i == 1 ? n : i - 1
        ((Y[i] > py) != (Y[j] > py)) && (px < (X[j] - X[i]) * (py - Y[i]) / (Y[j] - Y[i]) + X[i]) && (c = !c)
    end
    c
end
const MOOR_STYLE = Dict("french" => (:star5, 8, :magenta), "M" => (:diamond, 5.5, :cyan), "CPIES" => (:circle, 4.5, :yellow))
function add_moorings_typed!(ax)
    grp = replace.(MOOR.name, r"\d+$" => "")
    for g in ("CPIES", "M", "french")
        k = findall(==(g), grp); isempty(k) && continue
        mk, ms, c = MOOR_STYLE[g]
        scatter!(ax, MOOR.lon[k], MOOR.lat[k]; marker = mk, markersize = ms, color = (c, 0.5), strokecolor = (:black, 0.5),
                 strokewidth = 0.5, label = g)
    end
end

function fig_tc_mode1(band = BAND; zoom = nothing, nmode = 10)
    lon, lat, h = NCDataset(g -> (mod.(Float64.(g["lon_rho"][:, :]), 360), Float64.(g["lat_rho"][:, :]), Float64.(g["h"][:, :])), GRID)
    mf = joinpath(mean_root, "mask", "mask_$MASK_TAG.nc")
    sp, dA = NCDataset(d -> ((d["sponge"][:, :] .== 1) .| (d["edge"][:, :] .== 1), Float64.(d["dA"][:, :])), mf); s = Int(MASK_SP)
    G = zeros(size(h)); S = zeros(size(h))                           # TC[0,1], Σ_{m=2..nmode} TC[1,m]
    for w in TWIN
        d = joinpath(mean_root, "TC_$band"); f = joinpath(d, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d))))
        T, U = NCDataset(ds -> (Float64.(ds["TC_$band"].var[:, :, 1, 2]),                     # TC[0,1]
                                Float64.(ds["TC_$band"].var[:, :, 2, 3:nmode+1]),             # TC[1,m], m = 2..nmode
                                ), f)
        G .+= T ./ length(TWIN); S .+= dropdims(sum(U; dims = 3); dims = 3) ./ length(TWIN)
    end
    Sr = zeros(size(h))                                               # check: Σ TC[m,1] = −Σ TC[1,m] (antisymmetry)
    for w in TWIN
        d = joinpath(mean_root, "TC_$band"); f = joinpath(d, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d))))
        Sr .+= dropdims(sum(NCDataset(ds -> Float64.(ds["TC_$band"].var[:, :, 3:nmode+1, 2]), f); dims = 3); dims = 3) ./ length(TWIN)
    end
    ok = isfinite.(S) .& isfinite.(Sr)
    @printf("antisymmetry check: max|Σ TC[1,m] + Σ TC[m,1]| = %.2e, max|Σ TC[1,m]| = %.2e W m-2\n",
            maximum(abs.(S[ok] .+ Sr[ok])), maximum(abs.(S[ok])))
    S1 = "TC[m,n] = from mode m into mode n.  (a) red: mode 1 gains from the barotropic tide\n(b) red: mode 1 loses to modes 2–10, blue: mode 1 gains from them"
    gi, si = draw_pair_maps([("(a) barotropic → mode 1: TC[0,1]", G), ("(b) mode 1 → modes 2–10: Σₘ₌₂¹⁰ TC[1,m]", S)],
                            "Mode-1 generation and topographic scattering, $band, mean of windows $(first(TWIN))–$(last(TWIN))", S1,
                            "tc_mode1_$(band)"; zoom, lim = parse(Float64, get(ENV, "WMF_TCM1_LIM", "25")))
    @printf("%s mode 1: TC[0,1] %.3f GW, Σ_{m=2..%d} TC[1,m] %.3f GW\n", band, gi, nmode, si)
end

# two maps (time-mean fields, W m-2) side by side with one colour bar (± lim mW m-2), as Fig 13b. zoom = nothing: full
# domain, sponge grey, outline of ZOOM_GRID; zoom = true: limits of the ZOOM_GRID outline, moorings by type.
# Area integrals (GW) outside the sponge / inside the ZOOM_GRID outline go into the panel titles and are returned.
# -> <fname>_full.png / <fname>_zoom<tag>.png
# vel = (u, v) east / north surface velocity at rho points (or nothing): grey arrows on every panel, as fig_budget_speed
# tick labels in degrees with hemisphere: 310 -> 50°W, 4 -> 4°N, 0 -> 0°
DEG_LON(xs) = [(l = mod(x + 180, 360) - 180; l == 0 ? "0°" : string(round(Int, abs(l)), "°", l < 0 ? "W" : "E")) for x in xs]
DEG_LAT(ys) = [y == 0 ? "0°" : string(round(Int, abs(y)), "°", y < 0 ? "S" : "N") for y in ys]
function draw_pair_maps(panels, title, sub, fname; zoom = nothing, lim = 25, use_mask = false, ncol = length(panels), Vfrom = nothing,
                        vel = nothing, smax = 1.0, degticks = false, cbends = nothing)
    lon, lat, h = NCDataset(g -> (mod.(Float64.(g["lon_rho"][:, :]), 360), Float64.(g["lat_rho"][:, :]), Float64.(g["h"][:, :])), GRID)
    sp, dA = NCDataset(d -> ((d["sponge"][:, :] .== 1) .| (d["edge"][:, :] .== 1), Float64.(d["dA"][:, :])),
                       joinpath(mean_root, "mask", "mask_$MASK_TAG.nc")); s = Int(MASK_SP)
    use_mask && (sp = NCDataset(d -> d["mask"][:, :] .!= 1, joinpath(mean_root, "mask", "mask_$MASK_TAG.nc")))   # grey + left out: outside the mask
    bx, by = grid_outline(ZOOM_GRID); ztag = replace(splitext(basename(ZOOM_GRID))[1], "roms_grd_" => "")
    rg = zoom === nothing ? .!sp :
         (bb = (minimum(bx) - 0.5, maximum(bx) + 0.5, minimum(by) - 0.5, maximum(by) + 0.5);
          [!sp[i] && bb[1] <= lon[i] <= bb[2] && bb[3] <= lat[i] <= bb[4] && inpoly(lon[i], lat[i], bx, by) for i in CartesianIndices(lon)])
    integ(F) = (ok = rg .& isfinite.(F); sum(F[ok] .* dA[ok]) / 1e9)
    V = [integ(F) for (_, F) in (Vfrom === nothing ? panels : Vfrom)]   # Vfrom: panels whose integrals go in the titles (e.g. unsmoothed)
    where_ = (use_mask ? "over the mask ($MASK_TXT)" : zoom === nothing ? "outside the $(s)-pt sponge" : "") *
             (zoom === nothing ? "" : (use_mask ? " " : "") * "inside the $ztag grid (black box)")
    grey = use_mask ? "grey: outside the mask" : "grey: $(s)-pt sponge"
    nrow = cld(length(panels), ncol)
    fig = Figure(; figkw((zoom === nothing ? 19 : 17) * ncol / 2, (zoom === nothing ? 10 : 10.5) + (nrow - 1) * 7.5)..., backgroundcolor = :white)
    Label(fig[0, 1:ncol+1], title; halign = :left, font = :bold, fontsize = 11)
    Label(fig[1, 1:ncol+1], sub * "\nGW: area integral $where_\n" * (zoom === nothing ? "$grey; black box: $ztag grid; " : use_mask ? "$grey; " : "") *
          "contours h = 200, 500, 1000, 3000 m" * (zoom === nothing ? "" : " (grey), 3500 m (green: the rise)");
          halign = :left, justification = :left, fontsize = 8, color = INK2)
    hm = nothing
    for (k, (ttl, F)) in enumerate(panels)
        r, c = 2 + (k - 1) ÷ ncol, 1 + (k - 1) % ncol; last_row = r == 1 + nrow
        ax = topdown_axis(fig[r, c]; title = ttl * @sprintf("\n%.2f GW", V[k]), titlealign = :left, titlesize = 10,
                          xlabel = last_row ? "Longitude" : "", xticklabelsvisible = last_row,
                          ylabel = c == 1 ? "Latitude" : "", yticklabelsvisible = c == 1,
                          (degticks ? (; xtickformat = DEG_LON, ytickformat = DEG_LAT) : (;))...)
        hm = plot_curvilinear!(ax, lon, lat, ifelse.(sp, NaN, 1e3 .* F); colormap = Reverse(:RdBu), colorrange = (-lim, lim),
                               nan_color = RGBf(0.86, 0.86, 0.86), highclip = colorant"#67001f", lowclip = colorant"#053061")
        contour!(ax, lon, lat, h; levels = [200, 500, 1000, 3000], color = (:black, 0.35), linewidth = 0.5)
        zoom === nothing || contour!(ax, lon, lat, h; levels = [3500], color = colorant"#00a651", linewidth = 0.6)    # the rise
        lines!(ax, bx, by; color = :black, linewidth = 1.2)
        if vel !== nothing
            st = zoom === nothing ? 34 : 22; um, vm = vel; spd = hypot.(um, vm)
            inb(i) = zoom === nothing || (minimum(bx) - 0.1 <= lon[i] <= maximum(bx) + 0.1 && minimum(by) - 0.1 <= lat[i] <= maximum(by) + 0.1)
            I = [i for i in CartesianIndices(lon)[1:st:end, 1:st:end] if isfinite(um[i]) && inb(i)]
            ls = 0.9 * st * 2.7 / 111 / smax; cap = [min(1, smax / max(spd[i], eps())) for i in I]
            arrows2d!(ax, lon[I], lat[I], cap .* ls .* um[I], cap .* ls .* vm[I]; color = (:gray35, 0.9), shaftwidth = 0.6,
                      minshaftlength = 1.5, tipwidth = 3, tiplength = 2.5)
        end
        if zoom === nothing
            add_moorings!(ax; ms = 3, alpha = 0.5)
        else
            add_moorings_typed!(ax)
            limits!(ax, minimum(bx) - 0.1, maximum(bx) + 0.1, minimum(by) - 0.1, maximum(by) + 0.1)
            k == length(panels) && axislegend(ax; position = :rb, framevisible = true, labelsize = 8, patchsize = (8, 8),
                                              rowgap = 0, padding = (4, 4, 2, 2), backgroundcolor = (:white, 0.85))
        end
    end
    Colorbar(fig[2:1+nrow, ncol + 1], hm; label = "mW m⁻²", labelsize = 9, ticklabelsize = 8, width = 8)
    if cbends !== nothing                                              # words at the colorbar ends, e.g. ("mode 1 gains", "mode 1 loses")
        Label(fig[2, ncol + 1, Top()], cbends[1]; fontsize = 8, font = :bold, color = colorant"#67001f", padding = (0, 0, 4, 0))
        Label(fig[1 + nrow, ncol + 1, Bottom()], cbends[2]; fontsize = 8, font = :bold, color = colorant"#053061", padding = (0, 0, 0, 4))
    end
    colgap!(fig.layout, 8); rowgap!(fig.layout, 2)
    savefig(fname * (zoom === nothing ? "_full.png" : "_zoom$(ztag).png"), fig)
    return V
end
if "tcmode1" in FIGS
    fig_tc_mode1()
    fig_tc_mode1(; zoom = true)
end

# ---------------------------------------------------------------- Fig 13d: summed advection and production maps of mode n
# (a) A_n = Σ_{m=0..10} (An1+An2+An3+An4+An5)[m,n],  (b) R_n = Σ_{m=0..10} (Rn1+Rn2+Rn3)[m,n]  (as adv_prod_sums), time mean
# of windows TWIN; > 0: mode n gains. Colour range ±WMF_ANRN_LIM mW m-2 (default: 98th percentile of |A_n|, |R_n| over
# the mask). Shown and integrated over the analysis mask only (on the shelf the terms blow up).
# -> anrn_mode<n>_<band>_<mask>_full.png / _zoom<tag>.png
# folder of a pipeline output: from WMF_ALT_ROOT if it has it (e.g. L72h_ov0.00_noheave: the outputs before the heave
# correction), else from mean_root. Read at call time, so a script can switch between the two.
data_dir(name) = (alt = get(ENV, "WMF_ALT_ROOT", ""); !isempty(alt) && isdir(joinpath(alt, name)) ? joinpath(alt, name) : joinpath(mean_root, name))
function anrn_map(band, ts, n; windows = TWIN)
    F = nothing
    for w in windows, t in ts
        d = data_dir("$(t)_$band"); f = joinpath(d, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d))))
        X = NCDataset(ds -> dropdims(sum(Float64.(ds["$(t)_$band"].var[:, :, :, n+1]); dims = 3); dims = 3), f)   # Σ_m [m, n]
        F === nothing ? (F = X ./ length(windows)) : (F .+= X ./ length(windows))
    end
    F
end
function fig_anrn_maps(band = BAND; n = 1)
    A = anrn_map(band, ["An1", "An2", "An3", "An4", "An5"], n); R = anrn_map(band, ["Rn1", "Rn2", "Rn3"], n)
    mk = NCDataset(d -> d["mask"][:, :] .== 1, joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    lim = haskey(ENV, "WMF_ANRN_LIM") ? parse(Float64, ENV["WMF_ANRN_LIM"]) :
          round(1e3 * quantile(abs.(filter(isfinite, [A[mk]; R[mk]])), 0.98); sigdigits = 1)
    for zoom in (nothing, true)
    V = draw_pair_maps([("(a) advection A$n = Σₘ An[m,$n]", A), ("(b) production R$n = Σₘ Rn[m,$n]", R)],
                       "Mode-$n advection and production, $band, mean of windows $(first(TWIN))–$(last(TWIN))",
                       "An = An1+An2+An3+An4+An5, Rn = Rn1+Rn2+Rn3, summed over all source modes m = 0–10 into mode $n\nred: mode $n gains, blue: mode $n loses",
                       "anrn_mode$(n)_$(band)_$(MASK_TAG)"; zoom, lim, use_mask = true)
    @printf("%s mode %d, %s: A %.3f GW, R %.3f GW (colour ±%g mW m-2)\n", band, n, zoom === nothing ? "full" : "zoom", V..., lim)
    GC.gc()
    end
end
if "anrnmap" in FIGS
    for n in parse.(Int, split(get(ENV, "WMF_ANRN_MODES", "1"), ","))
        fig_anrn_maps(; n)
    end
end

# ---------------------------------------------------------------- A_n, R_n and the three-way EC_n of mode n
# as fig_anrn_maps plus (c) EC_n = Σₘ (EC1 + EC2 + EC3)[m,n]: the mean-flow exchanges that are not in TC (EC1 KE, EC2 APE:
# U across changing φ, N²Φ; EC3: vertical shear with the full modal w). Same colour range as fig_anrn_maps (from A, R).
# -> anrnec_mode<n>_<band>_<mask>_full.png / _zoom<tag>.png
function fig_anrnec_maps(band = BAND; n = 1)
    A = anrn_map(band, ["An1", "An2", "An3", "An4", "An5"], n); R = anrn_map(band, ["Rn1", "Rn2", "Rn3"], n)
    EC = anrn_map(band, ["EC1", "EC2", "EC3"], n)
    mk = NCDataset(d -> d["mask"][:, :] .== 1, joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    lim = haskey(ENV, "WMF_ANRN_LIM") ? parse(Float64, ENV["WMF_ANRN_LIM"]) :
          round(1e3 * quantile(abs.(filter(isfinite, [A[mk]; R[mk]])), 0.98); sigdigits = 1)
    for zoom in (nothing, true)
    V = draw_pair_maps([("(a) advection A$n = Σₘ An[m,$n]", A), ("(b) production R$n = Σₘ Rn[m,$n]", R),
                        ("(c) three-way EC$n = Σₘ (EC1+EC2+EC3)[m,$n]", EC)],
                       "Mode-$n advection, production and three-way exchange, $band, mean of windows $(first(TWIN))–$(last(TWIN))",
                       "An = An1+An2+An3+An4+An5, Rn = Rn1+Rn2+Rn3, EC = EC1+EC2+EC3 (mean-flow exchanges not in TC), summed over m = 0–10 into mode $n\nred: mode $n gains, blue: mode $n loses",
                       "anrnec_mode$(n)_$(band)_$(MASK_TAG)"; zoom, lim, use_mask = true)
    @printf("%s mode %d, %s: A %.3f GW, R %.3f GW, EC %.3f GW, A+R+EC %.3f GW (colour ±%g mW m-2)\n", band, n,
            zoom === nothing ? "full" : "zoom", V..., sum(V), lim)
    GC.gc()
    end
end
"anrnecmap" in FIGS && foreach(n -> fig_anrnec_maps(; n), parse.(Int, split(get(ENV, "WMF_ANRN_MODES", "1"), ",")))

# ---------------------------------------------------------------- Fig 13e: A_n, R_n split into self / sym / anti maps
# gain of mode n = Σ_m X[m,n] = self X[n,n] + sym Σ_{m≠n} (X[m,n] + X[n,m])/2 + anti Σ_{m≠n} (X[m,n] − X[n,m])/2
# (as the parts-per-mode figure), X = Σ An1..An5 (row 1) and Σ Rn1..Rn3 (row 2), m = 0..10. anti sums to 0 over n.
# -> anrn_parts_mode<n>_<band>_<mask>_full.png / _zoom<tag>.png
function anrn_parts_map(band, ts, n; windows = TWIN)
    P = nothing
    for w in windows, t in ts
        d = joinpath(mean_root, "$(t)_$band"); f = joinpath(d, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d))))
        col, row = NCDataset(ds -> (Float64.(ds["$(t)_$band"].var[:, :, :, n+1]), Float64.(ds["$(t)_$band"].var[:, :, n+1, :])), f)  # X[m,n], X[n,m]
        o = setdiff(axes(col, 3), n + 1)
        self = col[:, :, n+1]
        sym = dropdims(sum(col[:, :, o] .+ row[:, :, o]; dims = 3); dims = 3) ./ 2
        anti = dropdims(sum(col[:, :, o] .- row[:, :, o]; dims = 3); dims = 3) ./ 2
        anti0 = n == 0 ? zero(self) : (col[:, :, 1] .- row[:, :, 1]) ./ 2   # m = 0 part of anti (barotropic ↔ mode n)
        X = (self, sym, anti, anti0) ./ length(windows)
        P === nothing ? (P = collect(X)) : (P .= P .+ collect(X))
    end
    P
end
function fig_anrn_parts(band = BAND; n = 1)
    A = anrn_parts_map(band, ["An1", "An2", "An3", "An4", "An5"], n); R = anrn_parts_map(band, ["Rn1", "Rn2", "Rn3"], n)
    GC.gc()                                                           # self + sym + anti = Σ_m X[m,n] by construction
    mk = NCDataset(d -> d["mask"][:, :] .== 1, joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    lim = haskey(ENV, "WMF_ANRN_LIM") ? parse(Float64, ENV["WMF_ANRN_LIM"]) :
          round(1e3 * quantile(abs.(filter(isfinite, reduce(vcat, [F[mk] for F in [A; R]]))), 0.98); sigdigits = 1)
    pn = ("self: X[$n,$n]", "sym: Σₘ≠$n (X[m,$n]+X[$n,m])/2", "anti: Σₘ≠$n (X[m,$n]−X[$n,m])/2")
    lab(k) = "($(Char('a' + k - 1)))"
    ttl = "Mode-$n A$n (top) and R$n (bottom): %s, $band, windows $(first(TWIN))–$(last(TWIN))"
    sub0 = "X = An1+…+An5 (top), Rn1+Rn2+Rn3 (bottom), m = 0–10;  %s = A$n, R$n (Fig. anrn_mode$n)\n" *
           "%s: exchange with the mean flow\nanti: moves energy between mode $n and the other modes (sums to 0 over all modes)\n" *
           "red: mode $n gains, blue: mode $n loses"
    # 3 columns: self / sym / anti;  2 columns: self + sym / anti
    versions = (("parts", ["self", "sym", "anti"], [[A[k] for k in 1:3]; [R[k] for k in 1:3]], [pn...],
                 "self / symmetric / antisymmetric parts", "self + sym + anti", "self, sym"),  # (3 cols: formulas in titles)
                ("selfsym", ["self+sym", "anti"], [A[1] .+ A[2], A[3], R[1] .+ R[2], R[3]],
                 ["self + sym", "anti"],
                 "self + sym / anti", "(self + sym) + anti",
                 "self + sym = X[$n,$n] + Σₘ≠$n (X[m,$n]+X[$n,m])/2,  anti = Σₘ≠$n (X[m,$n]−X[$n,m])/2\nself + sym"),
                ("antisplit", ["self+sym", "anti m=0", "anti m≥1"], [A[1] .+ A[2], A[4], A[3] .- A[4], R[1] .+ R[2], R[4], R[3] .- R[4]],
                 ["self + sym", "anti, m = 0 (BT ↔ BC)", "anti, m ≠ 0, $n (scattering)"],
                 "self + sym / anti split into m = 0 and m ≥ 1", "(self + sym) + anti",
                 "anti = Σₘ≠$n (X[m,$n]−X[$n,m])/2 = m = 0 part (barotropic ↔ mode $n) + m ≥ 1 part (mode $n ↔ other baroclinic modes)\nself + sym"))
    for (tag, names, F, pt, what, sumtxt, mftxt) in versions, zoom in (nothing, true)
        nc = length(names)
        panels = [("$(lab(k)) A$n " * pt[k], F[k]) for k in 1:nc]
        append!(panels, [("$(lab(nc + k)) R$n " * pt[k], F[nc + k]) for k in 1:nc])
        V = draw_pair_maps(panels, Printf.format(Printf.Format(ttl), what), Printf.format(Printf.Format(sub0), sumtxt, mftxt),
                           "anrn_$(tag)_mode$(n)_$(band)_$(MASK_TAG)"; zoom, lim, use_mask = true, ncol = nc)
        @printf("%s mode %d, %s, %s: A %s = %s (sum %.3f), R = %s (sum %.3f) GW (colour ±%g mW m-2)\n", band, n, tag,
                zoom === nothing ? "full" : "zoom", join(names, "/"), join((@sprintf("%.3f", v) for v in V[1:nc]), " "), sum(V[1:nc]),
                join((@sprintf("%.3f", v) for v in V[nc+1:end]), " "), sum(V[nc+1:end]), lim)
        GC.gc()
    end
end
if "anrnparts" in FIGS
    for n in parse.(Int, split(get(ENV, "WMF_ANRN_MODES", "1"), ","))
        fig_anrn_parts(; n)
    end
end

# ---------------------------------------------------------------- Fig 13e2: mode-n scattering to other baroclinic modes
# 2 x 2, time mean of TWIN, sign "mode n → other modes" (red: mode n loses to modes m ≠ 0, n; as Siyanbola et al.):
# (a) Σ_{m≠0,n} TC[n,m]   (b) −A_n anti, m ≠ 0, n   (c) −R_n anti, m ≠ 0, n   (anti: Σ (X[m,n] − X[n,m])/2, as fig_anrn_parts)
# (d) area integral of (a)-(c) by depth class (slope 200-3000 m, deep > 3000 m) over the analysis mask (h ≥ 200 m outside
# the sponge, as the budget maps; the shelf is left out: the decomposition breaks down there) (full / inside the zoom grid),
# as % of the energy input
# TC[0,n]⁺ + WI_n⁺ + (−∇·F_n)⁺ (pointwise positive parts of the time-mean maps), with the area mean in mW m-2.
# -> scatter_regions_mode<n>_<band>_<full|zoom<tag>>.png / .txt;  lo, hi (WMF_PLOT_FIGS=scatterlh, WMF_SCAT_LH, default 1-4:5-10
# and 1-2:3-4): from the low modes lo to the high modes hi -> scatter_regions_modes1-4to5-10_<band>_...
# The maps are cached in meanflowdata/<L>/scatter_cache/ (WMF_SCAT_RECOMPUTE=1 to redo).
const SCAT_CLASSES = [("slope", "slope\n200–3000 m", 200.0, 3000.0), ("deep", "deep\nh > 3000 m", 3000.0, Inf)]
function scatter_maps(band, n)
    cf = joinpath(mean_root, "scatter_cache", "scatter_mode$(n)_$(band).jls")
    isfile(cf) && get(ENV, "WMF_SCAT_RECOMPUTE", "0") != "1" && return deserialize(cf)
    A = anrn_parts_map(band, ["An1", "An2", "An3", "An4", "An5"], n); GC.gc()
    R = anrn_parts_map(band, ["Rn1", "Rn2", "Rn3"], n); GC.gc()
    Asc = .-(A[3] .- A[4]); Rsc = .-(R[3] .- R[4]); A = R = nothing; GC.gc()
    TCall = anrn_map(band, ["TC"], n)
    G = zeros(size(TCall))                                            # TC[0,n]
    for w in TWIN
        d = joinpath(mean_root, "TC_$band"); f = joinpath(d, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d))))
        G .+= NCDataset(ds -> Float64.(ds["TC_$band"].var[:, :, 1, n+1]), f) ./ length(TWIN)
    end
    Tsc = G .- TCall                                                  # Σ_{m≠0,n} TC[n,m] (TC antisymmetric)
    mdivF = .-flux_map(band, "divF", n); WI = flux_map(band, "WI", n); WI = ifelse.(isnan.(WI), 0.0, WI)
    mkpath(dirname(cf)); serialize(cf, (Tsc, Asc, Rsc, G, WI, mdivF))
    (Tsc, Asc, Rsc, G, WI, mdivF)
end
# modes lo → modes hi (e.g. 1:4 → 5:10): X_lh = Σ_{n∈lo, m∈hi} (X[n,m] − X[m,n])/2, X[m,n]: gain of mode n from mode m
# (> 0: the low modes lose to the high modes; TC antisymmetric, so for TC = Σ TC[n,m]); input Σ_{n∈lo} of the positive parts.
function scatter_maps_lh(band, lo, hi)
    cf = joinpath(mean_root, "scatter_cache", "scatter_modes$(first(lo))-$(last(lo))to$(first(hi))-$(last(hi))_$(band).jls")
    isfile(cf) && get(ENV, "WMF_SCAT_RECOMPUTE", "0") != "1" && return deserialize(cf)
    li, hj = lo .+ 1, hi .+ 1; nw = length(TWIN)
    function lh(ts)
        F = nothing
        for w in TWIN, t in ts
            d = data_dir("$(t)_$band"); f = joinpath(d, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d))))
            X = NCDataset(f) do ds
                v = ds["$(t)_$band"].var
                (dropdims(sum(Float64.(v[:, :, li, hj]); dims = (3, 4)); dims = (3, 4)) .-
                 dropdims(sum(Float64.(v[:, :, hj, li]); dims = (3, 4)); dims = (3, 4))) ./ 2
            end
            F === nothing ? (F = X ./ nw) : (F .+= X ./ nw)
        end
        GC.gc(); F
    end
    Tsc = lh(["TC"]); Asc = lh(["An1", "An2", "An3", "An4", "An5"]); Rsc = lh(["Rn1", "Rn2", "Rn3"])
    pos(x) = isfinite(x) ? max(x, 0.0) : 0.0
    Ein = zeros(size(Tsc))
    for n in lo
        G = zeros(size(Tsc))
        for w in TWIN
            d = joinpath(mean_root, "TC_$band"); f = joinpath(d, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d))))
            G .+= NCDataset(ds -> Float64.(ds["TC_$band"].var[:, :, 1, n+1]), f) ./ nw
        end
        Ein .+= pos.(G) .+ pos.(flux_map(band, "WI", n)) .+ pos.(.-flux_map(band, "divF", n))
    end
    mkpath(dirname(cf)); serialize(cf, (Tsc, Asc, Rsc, Ein))
    (Tsc, Asc, Rsc, Ein)
end
function fig_scatter_regions(band = BAND; n = 1, lo = nothing, hi = 5:10)
    pos(x) = isfinite(x) ? max(x, 0.0) : 0.0
    if lo === nothing
        Tsc, Asc, Rsc, G, WI, mdivF = scatter_maps(band, n)
        Ein = pos.(G) .+ pos.(WI) .+ pos.(mdivF)
    else
        Tsc, Asc, Rsc, Ein = scatter_maps_lh(band, lo, hi)
    end
    L, H = lo === nothing ? ("", "") : ("$(first(lo))–$(last(lo))", "$(first(hi))–$(last(hi))")
    lon, lat, h, mr = NCDataset(g -> (mod.(Float64.(g["lon_rho"][:, :]), 360), Float64.(g["lat_rho"][:, :]), Float64.(g["h"][:, :]),
                                      g["mask_rho"][:, :] .== 1), GRID)
    ok0, dA = NCDataset(d -> (d["mask"][:, :] .== 1, Float64.(d["dA"][:, :])), joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    bx, by = grid_outline(ZOOM_GRID); ztag = replace(splitext(basename(ZOOM_GRID))[1], "roms_grd_" => "")
    lim = parse(Float64, get(ENV, "WMF_SCAT_LIM", "10")); plim = parse(Float64, get(ENV, "WMF_SCAT_PLIM", "50"))
    maps = lo === nothing ?
        [("(a) TC: Σₘ≠₀,$n TC[$n,m]", Tsc), ("(b) A$n anti, m ≠ 0, $n  (× −1)", Asc), ("(c) R$n anti, m ≠ 0, $n  (× −1)", Rsc)] :
        [("(a) TC: modes $L → modes $H", Tsc), ("(b) A asym: modes $L → modes $H", Asc), ("(c) R asym: modes $L → modes $H", Rsc)]
    cols = lo === nothing ? ["TC$(n)m", "A$(n) asym", "R$(n) asym"] : ["TC", "A asym", "R asym"]
    for zoom in (false, true)
        rg = zoom ? (bb = (minimum(bx) - 0.5, maximum(bx) + 0.5, minimum(by) - 0.5, maximum(by) + 0.5);
                     [ok0[i] && bb[1] <= lon[i] <= bb[2] && bb[3] <= lat[i] <= bb[4] && inpoly(lon[i], lat[i], bx, by) for i in CartesianIndices(lon)]) : ok0
        nr = length(SCAT_CLASSES); P = zeros(nr, 3); M = zeros(nr, 3); Ein_r = zeros(nr); area = zeros(nr)
        for (r, (_, _, h0, h1)) in enumerate(SCAT_CLASSES)
            c = rg .& (h .>= h0) .& (h .< h1)
            area[r] = sum(dA[c]); Ein_r[r] = sum(Ein[c] .* dA[c])
            for (k, (_, F)) in enumerate(maps)
                okc = c .& isfinite.(F); I = sum(F[okc] .* dA[okc])
                P[r, k] = 100 * I / Ein_r[r]; M[r, k] = 1e3 * I / area[r]
            end
        end
        fig = Figure(; figkw(20, 17)..., backgroundcolor = :white)
        Label(fig[0, 1:3], (lo === nothing ? "Mode-$n energy scattering to the other baroclinic modes (m ≠ 0, $n)" :
                            "Energy scattering from the low modes $L to the high modes $H") * ", $band, mean of windows $(first(TWIN))–$(last(TWIN))";
              halign = :left, font = :bold, fontsize = 11)
        Label(fig[1, 1:3], (lo === nothing ?
              "> 0 (red): forward, low → high (mode $n loses to modes m ≠ 0, $n, i.e. higher modes for n = 1);  < 0 (blue): backward\nanti: Σₘ (X[m,$n] − X[$n,m])/2, X = An1+…+An5 or Rn1+Rn2+Rn3, shown × −1\n" :
              "> 0 (red): forward, low → high (modes $L lose to modes $H);  < 0 (blue): backward\nΣ over n = $L, m = $H of (X[n,m] − X[m,n])/2, X[m,n]: gain of mode n from mode m;  " *
              "X = TC, An1+…+An5 or Rn1+Rn2+Rn3\n") *
              "(d) area integral per depth class over the mask ($MASK_TXT)" * (zoom ? " inside the $ztag grid (black box)" : "") *
              "\nas % of the energy input " * (lo === nothing ? "TC[0,$n]⁺ + WI$(n)⁺ + (−∇·F$n)⁺" : "Σ over n = $L of (TC[0,n]⁺ + WIₙ⁺ + (−∇·Fₙ)⁺)") *
              " (⁺: positive part of the time-mean map);  in brackets: area mean, mW m⁻²\n" *
              "contours: h = 200, 3000 m (class edges);  grey: outside the mask";
              halign = :left, justification = :left, fontsize = 8, color = INK2)
        hm = nothing
        for (k, (ttl, F)) in enumerate(maps)
            r, c = k <= 2 ? (2, k) : (3, 1)
            V = (okc = rg .& isfinite.(F); sum(F[okc] .* dA[okc]) / 1e9)
            ax = topdown_axis(fig[r, c]; title = ttl * @sprintf("\n%.2f GW", V), titlealign = :left, titlesize = 10,
                              xlabel = r == 3 ? "Longitude" : "", ylabel = c == 1 ? "Latitude" : "", yticklabelsvisible = c == 1,
                              xticklabelsize = 8, yticklabelsize = 8, xlabelsize = 9, ylabelsize = 9)
            hm = plot_curvilinear!(ax, lon, lat, ifelse.(ok0, 1e3 .* F, NaN); colormap = Reverse(:RdBu), colorrange = (-lim, lim),
                                   nan_color = RGBf(0.86, 0.86, 0.86), highclip = colorant"#67001f", lowclip = colorant"#053061")
            contour!(ax, lon, lat, h; levels = [200, 3000], color = (:black, 0.6), linewidth = 0.6)
            lines!(ax, bx, by; color = :black, linewidth = 1)
            zoom ? (add_moorings_typed!(ax); limits!(ax, minimum(bx) - 0.1, maximum(bx) + 0.1, minimum(by) - 0.1, maximum(by) + 0.1)) :
                   add_moorings!(ax; ms = 2.5, alpha = 0.5)
        end
        Colorbar(fig[2, 3], hm; label = "(a)–(c) mW m⁻²", labelsize = 9, ticklabelsize = 8, width = 8)
        ax = Axis(fig[3, 2]; title = "(d) scattering / energy input, by depth class\n> 0: forward (low → high), < 0: backward", titlealign = :left, titlesize = 10,
                  xticks = (1:3, cols), yticks = (1:nr, [c[2] for c in SCAT_CLASSES]), yreversed = true,
                  xticklabelsize = 9, yticklabelsize = 8.5, xgridvisible = false, ygridvisible = false)
        hp = heatmap!(ax, 1:3, 1:nr, permutedims(P); colormap = Reverse(:RdBu), colorrange = (-plim, plim),
                      highclip = colorant"#67001f", lowclip = colorant"#053061")
        for r in 1:nr, k in 1:3
            text!(ax, k, r; text = @sprintf("%.1f %%\n(%.2g)", P[r, k], M[r, k]), align = (:center, :center), fontsize = 9,
                  color = abs(P[r, k]) > 0.6plim ? :white : INK)
        end
        Colorbar(fig[3, 3], hp; label = "% of energy input", labelsize = 9, ticklabelsize = 8, width = 8)
        colgap!(fig.layout, 8); rowgap!(fig.layout, 4)
        fname = (lo === nothing ? "scatter_regions_mode$(n)_$(band)" : "scatter_regions_modes$(first(lo))-$(last(lo))to$(first(hi))-$(last(hi))_$(band)") *
                (zoom ? "_zoom$(ztag)" : "_full")
        savefig(fname * ".png", fig)
        open(joinpath(fig_dir, fname * ".txt"), "w") do io
            println(io, (lo === nothing ? "# mode $n scattering to modes m ≠ 0,$n" : "# modes $L → modes $H") * ", $band, windows $(first(TWIN))-$(last(TWIN)), " * (zoom ? "inside $ztag" : "full domain") *
                    ", over the mask $MASK_TAG; > 0: forward (low → high), < 0: backward")
            println(io, "# class  area[km2]  input[GW]  |  % of input: TC  A_asym  R_asym  |  area mean [mW m-2]: TC  A_asym  R_asym")
            for (r, cl) in enumerate(SCAT_CLASSES)
                @printf(io, "%-6s %10.0f %9.3f  | %7.1f %7.1f %7.1f | %8.3f %8.3f %8.3f\n", cl[1], area[r] / 1e6, Ein_r[r] / 1e9, P[r, :]..., M[r, :]...)
            end
            println(io, "# h bins: area[km2]  input[GW]  TC  A_asym  R_asym [GW]")
            for (h0, h1) in ((200, 500), (500, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 6000))
                c = rg .& (h .>= h0) .& (h .< h1); ig(F) = (k = c .& isfinite.(F); sum(F[k] .* dA[k]) / 1e9)
                @printf(io, "  h %4d-%4d m %10.0f %9.3f  %8.3f %8.3f %8.3f\n", h0, h1, sum(dA[c]) / 1e6, sum(Ein[c] .* dA[c]) / 1e9, ig(Tsc), ig(Asc), ig(Rsc))
            end
        end
        @printf("%s %s %s: %% of input (TC A R) %s\n", band, lo === nothing ? "mode $n" : "modes $L→$H", zoom ? "zoom" : "full",
                join(("$(cl[1]) " * join((@sprintf("%.1f", x) for x in P[r, :]), "/") for (r, cl) in enumerate(SCAT_CLASSES)), "  "))
    end
end

# ---------------------------------------------------------------- Fig 13f: mode-n budget maps (as Fig. 6 of the paper)
# dE_n/dt = −∇·F_n + A_n + R_n + EC_n + WI_n + D_n (Fns.jl), every term Σ_{m=0..10} X[m,n], > 0: mode n gains.
# (a) −∇·F_n  (b) TC[0,n]  (c) Σ_{m≥1, m≠n} TC[m,n] (= −Σ TC[n,m]; red = gain in every panel)  (d) A_n + R_n
# (e) all sources = A_n + R_n + Σ_m TC[m,n] + Σ_m (EC1+EC2+EC3)[m,n] + WI_n   (f) D_n = dE_n/dt + ∇·F_n − (e)
# time mean of windows TWIN, shown and integrated over the mask. -> budget_maps_mode<n>_<band>_<mask>_full.png / _zoom<tag>.png
function flux_map(band, var, n; windows = TWIN)
    F = nothing
    for w in windows
        d = joinpath(mean_root, "flux_$band"); f = joinpath(d, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d))))
        X = NCDataset(ds -> Float64.(ds[var].var[:, :, n+1]), f)
        F === nothing ? (F = X ./ length(windows)) : (F .+= X ./ length(windows))
    end
    F
end
# Gaussian smoothing of a map over the valid points of a mask (normalised: Σ G F m / Σ G m), σ in km along ξ and η
# (separable, grid spacing from pm, pn per row / column); points outside the mask stay NaN
function gauss_smooth(F, mk, pm, pn, σkm)
    ok = mk .& isfinite.(F); X = ifelse.(ok, F, 0.0); W = Float64.(ok)
    function pass(A, dim)
        B = similar(A); nx, ny = size(A)
        if dim == 1
            for j in 1:ny
                s = σkm * 1e3 * mean(pm[:, j]); r = ceil(Int, 3s); k = exp.(-0.5 .* ((-r:r) ./ s) .^ 2)
                for i in 1:nx
                    a = 0.0; @inbounds for q in -r:r; ii = i + q; 1 <= ii <= nx && (a += k[q+r+1] * A[ii, j]); end; B[i, j] = a
                end
            end
        else
            for i in 1:nx
                s = σkm * 1e3 * mean(pn[i, :]); r = ceil(Int, 3s); k = exp.(-0.5 .* ((-r:r) ./ s) .^ 2)
                for j in 1:ny
                    a = 0.0; @inbounds for q in -r:r; jj = j + q; 1 <= jj <= ny && (a += k[q+r+1] * A[i, jj]); end; B[i, j] = a
                end
            end
        end
        B
    end
    num = pass(pass(X, 1), 2); den = pass(pass(W, 1), 2)
    ifelse.(ok, num ./ den, NaN)
end
function fig_budget_maps(band = BAND; n = 1)
    mdivF = .-flux_map(band, "divF", n); dEdt = flux_map(band, "dEdt", n); WI = flux_map(band, "WI", n)
    AR = anrn_map(band, ["An1", "An2", "An3", "An4", "An5", "Rn1", "Rn2", "Rn3"], n); GC.gc()
    TCall = anrn_map(band, ["TC"], n); EC = anrn_map(band, ["EC1", "EC2", "EC3"], n); GC.gc()
    G = zeros(size(TCall))                                            # TC[0,n]
    for w in TWIN
        d = joinpath(mean_root, "TC_$band"); f = joinpath(d, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d))))
        G .+= NCDataset(ds -> Float64.(ds["TC_$band"].var[:, :, 1, n+1]), f) ./ length(TWIN)
    end
    S = TCall .- G                                                    # Σ_{m≥1} TC[m,n]: other modes → mode n (> 0: mode n gains, as every panel)
    src = AR .+ TCall .+ EC .+ ifelse.(isnan.(WI), 0.0, WI)
    D = dEdt .- mdivF .- src
    σkm = parse(Float64, get(ENV, "WMF_BUDMAP_SMOOTH", "0"))             # Gaussian σ [km]; 0 = no smoothing
    lim = parse(Float64, get(ENV, "WMF_BUDMAP_LIM", band == "hp9" ? (σkm > 0 ? "5" : "10") : "25"))   # hp9: weaker field
    stag, ssub = "", ""
    raw = [("", X) for X in (mdivF, G, S, AR, src, D)]                 # unsmoothed: their integrals go in the titles
    if σkm > 0
        mk0 = NCDataset(d -> d["mask"][:, :] .== 1, joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
        pm, pn = NCDataset(g -> (Float64.(g["pm"][:, :]), Float64.(g["pn"][:, :])), GRID)
        mdivF, G, S, AR, src, D = [gauss_smooth(X, mk0, pm, pn, σkm) for X in (mdivF, G, S, AR, src, D)]
        stag = "_gauss$(round(Int, σkm))km"
        ssub = "\nGaussian smoothing σ = $(round(Int, σkm)) km over the mask (amplitude left: λ 130 km ×$(@sprintf("%.2f", exp(-2π^2 * σkm^2 / 130^2))), " *
               "λ 63 km ×$(@sprintf("%.0e", exp(-2π^2 * σkm^2 / 63^2)))); GW: of the unsmoothed maps (smoothing does not keep area integrals)"
    end
    panels = [("(a) flux convergence −∇·F$n", mdivF), ("(b) generation TC[0,$n]", G),
              ("(c) other modes → mode $n: Σₘ₌₁¹⁰ TC[m,$n]", S), ("(d) mean flow A$n + R$n", AR),
              ("(e) all sources", src), ("(f) residual D$n", D)]
    vel = nothing; atag = ""; asub = ""
    if get(ENV, "WMF_BUDMAP_ARROWS", "0") == "1"                       # grey arrows of the surface mean flow (windows TWIN)
        ue, vn, _, _ = surface_uv()
        vel = (dropdims(sum(ue[:, :, TWIN]; dims = 3); dims = 3) ./ length(TWIN), dropdims(sum(vn[:, :, TWIN]; dims = 3); dims = 3) ./ length(TWIN))
        ue = vn = nothing; atag = "_speed"
        asub = "\ngrey arrows: surface velocity (top s-level of the window-mean U, V, windows $(first(TWIN))–$(last(TWIN))), every 34 (full) / 22 (zoom) points, capped at 1 m s⁻¹"
    end
    for zoom in (nothing, true)
        V = draw_pair_maps(panels, "Mode-$n energy budget, $band, mean of windows $(first(TWIN))–$(last(TWIN))",
                           "dE$n/dt = −∇·F$n + A$n + R$n + Σₘ TC[m,$n] + EC + WI + D$n;  all terms Σ over m = 0–10;  TC[m,n] = from mode m into mode n\n" *
                           "red: mode $n gains, blue: mode $n loses (D < 0: dissipation);  EC = Σₘ (EC1+EC2+EC3)[m,$n] (three-way), WI: wind work\n" *
                           "(b) barotropic → mode $n;  (c) modes 1–10 → mode $n (red: mode $n gains from them; blue: loses to them);  (e) all sources = A$n + R$n + Σₘ₌₀¹⁰ TC[m,$n] + EC + WI\n(f) D$n = dE$n/dt + ∇·F$n − (e): dissipation + unresolved transfers + errors;  (e) ≈ −(a) where dE/dt and D are small" * ssub * asub,
                           "budget_maps_mode$(n)_$(band)_$(MASK_TAG)$(stag)$(atag)"; zoom, lim, use_mask = true, ncol = 3, Vfrom = raw, vel)
        @printf("%s mode %d, %s [GW]: -divF %.3f  TC0 %.3f  scat %.3f  A+R %.3f  sources %.3f  D %.3f\n", band, n,
                zoom === nothing ? "full" : "zoom", V...)
        GC.gc()
    end
    mk = NCDataset(d -> d["mask"][:, :] .== 1, joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    dA = NCDataset(d -> Float64.(d["dA"][:, :]), joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    ig(F) = (ok = mk .& isfinite.(F); sum(F[ok] .* dA[ok]) / 1e9)
    @printf("  over the mask: dE/dt %.3f  EC %.3f  WI %.4f  TC all %.3f GW\n", ig(dEdt), ig(EC), ig(WI), ig(TCall))
end
"scatter" in FIGS && foreach(n -> fig_scatter_regions(; n), parse.(Int, split(get(ENV, "WMF_ANRN_MODES", "1"), ",")))
# ---------------------------------------------------------------- Fig 13e3: mode-n scattering, 3 maps (red: mode n gains)
# (a) topography Σ_{m≠0,n} TC[m,n]  (b) mean-flow advection part A_n anti, m ≠ 0, n  (c) production part R_n anti, m ≠ 0, n
# (the maps of fig_scatter_regions with the sign flipped: gain of mode n); green 3500 m contour, grey arrows of the surface
# mean flow (windows TWIN), tick labels in °W / °N.  -> scatter3_mode<n>_<band>_<mask>_full.png / _zoom<tag>.png
function fig_scatter3(band = BAND; n = 1, lim = 10)
    Tsc, Asc, Rsc, _, _, _ = scatter_maps(band, n)
    panels = [("(a) Topography", .-Tsc), ("(b) Mean flow: advection part", .-Asc), ("(c) Mean flow: production part", .-Rsc)]
    ue, vn, _, _ = surface_uv()
    vel = (dropdims(sum(ue[:, :, TWIN]; dims = 3); dims = 3) ./ length(TWIN), dropdims(sum(vn[:, :, TWIN]; dims = 3); dims = 3) ./ length(TWIN))
    ue = vn = nothing
    for zoom in (nothing, true)
        draw_pair_maps(panels, "Mode-$n scattering with the other baroclinic modes, $band, mean of windows $(first(TWIN))–$(last(TWIN))",
                       "red: mode $n gains, blue: mode $n loses;  (a) Σ_{m≠0,$n} TC[m,$n];  (b) Σ_{m≠0,$n} (A[m,$n] − A[$n,m])/2, A = An1+…+An5;  " *
                       "(c) the same for R = Rn1+Rn2+Rn3\n" *
                       "grey arrows: surface velocity (top s-level of the window-mean U, V), every 34 (full) / 22 (zoom) points, capped at 1 m s⁻¹",
                       "scatter3_mode$(n)_$(band)_$(MASK_TAG)"; zoom, lim, use_mask = true, vel, degticks = true,
                       cbends = ("mode $n gains", "mode $n loses"))
        GC.gc()
    end
end
# WMF_SCAT_LH: low→high mode splits, e.g. "1-4:5-10,1-2:3-4" (low modes : high modes)
mrange(t) = (a = parse.(Int, split(t, "-")); a[1]:a[end])
"scatterlh" in FIGS && foreach(split(get(ENV, "WMF_SCAT_LH", "1-4:5-10,1-2:3-4"), ",")) do p
    lo, hi = mrange.(split(p, ":")); fig_scatter_regions(; lo, hi)
end

# ---------------------------------------------------------------- Fig 13f2: closure of the budget, σ(D) per mode
# Area-weighted spatial standard deviation over the mask (full / inside the zoom grid) of the time-mean residual of
# mode n, as more terms go in (sign: D = dE/dt + ∇·F − sources):
#   blue  D = dE/dt + ∇·F_n − WI_n − TC[0,n]
#   green D = blue − Σ_{m=1..10} TC[m,n]
#   orange D = green − (A_n + R_n)   (no EC_n: how much the three-way EC closes)
#   red   D = green − (A_n + R_n + EC_n)   (= D_n of fig_budget_maps)
# solid: unsmoothed maps; dashed: Gaussian σ = WMF_BUDSIG_SMOOTH km (default 50).
# -> budget_sigma_<band>_<mask>.png / .txt
function fig_budget_sigma(band = BAND; nmax = parse(Int, get(ENV, "WMF_BUDSIG_NMAX", "10")))
    σkm = parse(Float64, get(ENV, "WMF_BUDSIG_SMOOTH", "50"))
    nw = length(TWIN); modes = 1:nmax
    fpick(d, w) = joinpath(d, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d))))
    # Σ_m [m, n] of the listed terms for all n at once: (nx, ny, 11)
    function msum(ts)
        F = nothing
        for w in TWIN, t in ts
            X = NCDataset(ds -> Float64.(dropdims(sum(ds["$(t)_$band"].var[:, :, :, :]; dims = 3); dims = 3)), fpick(data_dir("$(t)_$band"), w))
            F === nothing ? (F = X ./ nw) : (F .+= X ./ nw); GC.gc()
        end
        F
    end
    fx(var) = (F = nothing; for w in TWIN
                   X = NCDataset(ds -> Float64.(ds[var].var[:, :, :]), fpick(joinpath(mean_root, "flux_$band"), w))
                   F === nothing ? (F = X ./ nw) : (F .+= X ./ nw)
               end; F)
    divF, dEdt, WI = fx("divF"), fx("dEdt"), fx("WI"); WI = ifelse.(isnan.(WI), 0.0, WI)
    G = nothing
    for w in TWIN
        X = NCDataset(ds -> Float64.(ds["TC_$band"].var[:, :, 1, :]), fpick(joinpath(mean_root, "TC_$band"), w))
        G === nothing ? (G = X ./ nw) : (G .+= X ./ nw)
    end
    TCall = msum(["TC"]); AR = msum(["An1", "An2", "An3", "An4", "An5", "Rn1", "Rn2", "Rn3"]); EC = msum(["EC1", "EC2", "EC3"])
    mk = NCDataset(d -> d["mask"][:, :] .== 1, joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    dA = NCDataset(d -> Float64.(d["dA"][:, :]), joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    lon, lat = NCDataset(g -> (mod.(Float64.(g["lon_rho"][:, :]), 360), Float64.(g["lat_rho"][:, :])), GRID)
    pm, pn = NCDataset(g -> (Float64.(g["pm"][:, :]), Float64.(g["pn"][:, :])), GRID)
    bx, by = grid_outline(ZOOM_GRID); ztag = replace(splitext(basename(ZOOM_GRID))[1], "roms_grd_" => "")
    bb = (minimum(bx) - 0.5, maximum(bx) + 0.5, minimum(by) - 0.5, maximum(by) + 0.5)
    regions = [("full domain", mk),
               ("inside the $ztag grid", [mk[i] && bb[1] <= lon[i] <= bb[2] && bb[3] <= lat[i] <= bb[4] && inpoly(lon[i], lat[i], bx, by)
                                         for i in CartesianIndices(lon)])]
    sig(D, rg) = (ok = rg .& isfinite.(D); w = dA[ok]; x = D[ok]; μ = sum(w .* x) / sum(w); sqrt(sum(w .* (x .- μ) .^ 2) / sum(w)))
    names = ["dE/dt + ∇·F − WI − TC[0,n]", "… − Σₘ₌₁¹⁰ TC[m,n]", "… − (Aₙ + Rₙ), no ECₙ", "… − (Aₙ + Rₙ + ECₙ) = Dₙ"]
    cols = [colorant"#1f4fd6", colorant"#1a9850", colorant"#f2a600", colorant"#d62728"]
    nc = length(names); S = zeros(2, 2, nc, nmax)                                          # region, raw / smoothed, curve, mode
    for n in modes
        Db = dEdt[:, :, n+1] .+ divF[:, :, n+1] .- WI[:, :, n+1] .- G[:, :, n+1]
        Dg = Db .- (TCall[:, :, n+1] .- G[:, :, n+1])
        Do = Dg .- AR[:, :, n+1]; Dr = Do .- EC[:, :, n+1]
        for (k, D) in enumerate((Db, Dg, Do, Dr))
            Ds = gauss_smooth(D, mk, pm, pn, σkm)
            for r in 1:2
                S[r, 1, k, n] = sig(D, regions[r][2]); S[r, 2, k, n] = sig(Ds, regions[r][2])
            end
        end
        @printf("mode %d σ [mW m-2] full: %.3f %.3f %.3f %.3f | smoothed %.3f %.3f %.3f %.3f\n", n, (1e3 .* S[1, 1, :, n])..., (1e3 .* S[1, 2, :, n])...)
    end
    fig = Figure(; figkw(19, 9.5)..., backgroundcolor = :white)
    Label(fig[0, 1:2], "Closure of the mode-n energy budget, $band, mean of windows $(first(TWIN))–$(last(TWIN))";
          halign = :left, font = :bold, fontsize = 11)
    Label(fig[1, 1:2], "σ_D: area-weighted spatial standard deviation of the time-mean residual over the mask\n($MASK_TXT), as terms are added\n" *
          "solid: unsmoothed maps;  dashed: Gaussian smoothing σ = $(round(Int, σkm)) km over the mask";
          halign = :left, justification = :left, fontsize = 8, color = INK2)
    for r in 1:2
        ax = Axis(fig[2, r]; title = "($('a' + r - 1)) $(regions[r][1])", titlealign = :left, titlesize = 10, xlabel = "mode n",
                  ylabel = r == 1 ? "σ_D [mW m⁻²]" : "", xticks = modes, xgridvisible = false, ygridcolor = (:black, 0.08))
        for k in 1:nc
            lines!(ax, modes, 1e3 .* S[r, 1, k, :]; color = cols[k], linewidth = 2, label = names[k])
            lines!(ax, modes, 1e3 .* S[r, 2, k, :]; color = cols[k], linewidth = 2, linestyle = :dash)
            scatter!(ax, modes, 1e3 .* S[r, 1, k, :]; color = cols[k], markersize = 6, strokecolor = :white, strokewidth = 1)
        end
        ylims!(ax, 0, nothing)
        r == 1 && axislegend(ax; position = :rt, framevisible = true, labelsize = 8, patchsize = (18, 8), rowgap = 0,
                             padding = (4, 4, 2, 2), backgroundcolor = (:white, 0.85))
    end
    colgap!(fig.layout, 12); rowgap!(fig.layout, 4)
    savefig("budget_sigma_$(band)_$(MASK_TAG).png", fig)
    open(joinpath(fig_dir, "budget_sigma_$(band)_$(MASK_TAG).txt"), "w") do io
        println(io, "# σ_D [mW m-2], $band, windows $(first(TWIN))-$(last(TWIN)), mask $MASK_TAG; smoothing σ = $(round(Int, σkm)) km")
        println(io, "# region mode  blue green orange(A+R, no EC) red | smoothed: blue green orange red")
        for r in 1:2, n in modes
            @printf(io, "%-6s %2d  %8.4f %8.4f %8.4f %8.4f | %8.4f %8.4f %8.4f %8.4f\n", r == 1 ? "full" : "zoom", n,
                    (1e3 .* S[r, 1, :, n])..., (1e3 .* S[r, 2, :, n])...)
        end
    end
end
"budgetsigma" in FIGS && fig_budget_sigma()

# ---------------------------------------------------------------- Fig 13g: budget maps (a), (f) per window + flux vectors
# windows TWIN, 2 x 4 panels (as the per-window Rn figures), over the mask: −∇·F_n, D_n (as fig_budget_maps, per window),
# and |F_n| (colour) with F_n arrows (east / north, rotated by the grid angle).
# -> budget_windows_<divF|D|flux>_mode<n>_<band>_<mask>_<full|zoom<tag>>.png
function draw_window_maps(F, t0, ttl, sub, fname; zoom = nothing, lim = 25, V = nothing, cmap = Reverse(:RdBu),
                          crange = (-lim, lim), clabel = "mW m⁻²", scale = 1e3, vec = nothing)
    lon, lat, h = NCDataset(g -> (mod.(Float64.(g["lon_rho"][:, :]), 360), Float64.(g["lat_rho"][:, :]), Float64.(g["h"][:, :])), GRID)
    out = NCDataset(d -> d["mask"][:, :] .!= 1, joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    bx, by = grid_outline(ZOOM_GRID); ztag = replace(splitext(basename(ZOOM_GRID))[1], "roms_grd_" => "")
    nw = size(F, 3)
    fig = Figure(; figkw(zoom === nothing ? 22 : 21, zoom === nothing ? 14 : 14.5)..., backgroundcolor = :white)
    Label(fig[0, 1:5], ttl; halign = :left, font = :bold, fontsize = 11)
    Label(fig[1, 1:5], sub * "\ngrey: outside the mask ($MASK_TXT); " * (zoom === nothing ? "black box: $ztag grid; " : "") *
          "contours h = 200, 500, 1000, 3000 m" * (zoom === nothing ? "" : " (grey), 3500 m (green: the rise)");
          halign = :left, justification = :left, fontsize = 8, color = INK2)
    hm = nothing
    for k in 1:nw
        r, c = fldmod1(k, 4)
        ax = topdown_axis(fig[1 + r, c]; title = @sprintf("win %d: %s – %s", TWIN[k], Dates.format(t0[k], "mm-dd"),
                          Dates.format(t0[k] + Hour(72), "mm-dd")) * (V === nothing ? "" : "\n" * V[k]),
                          titlealign = :left, titlesize = 9, xlabel = r == 2 ? "Longitude" : "", ylabel = c == 1 ? "Latitude" : "",
                          xticklabelsvisible = r == 2, yticklabelsvisible = c == 1, xticklabelsize = 8, yticklabelsize = 8,
                          xlabelsize = 9, ylabelsize = 9)
        hm = plot_curvilinear!(ax, lon, lat, ifelse.(out, NaN, scale .* F[:, :, k]); colormap = cmap, colorrange = crange,
                               nan_color = RGBf(0.86, 0.86, 0.86), highclip = cmap isa Reverse ? colorant"#67001f" : nothing,
                               lowclip = cmap isa Reverse ? colorant"#053061" : nothing)
        contour!(ax, lon, lat, h; levels = [200, 500, 1000, 3000], color = (:black, 0.35), linewidth = 0.4)
        zoom === nothing || contour!(ax, lon, lat, h; levels = [3500], color = colorant"#00a651", linewidth = 0.5)
        lines!(ax, bx, by; color = :black, linewidth = 1)
        if vec !== nothing                                            # (east, north, stride, length of 1 unit in degrees)
            ue, vn, st, ls, fmax = vec
            I = [i for i in CartesianIndices(lon)[1:st:end, 1:st:end] if !out[i] && isfinite(ue[i, k]) &&
                 (zoom === nothing || (minimum(bx) - 0.1 <= lon[i] <= maximum(bx) + 0.1 && minimum(by) - 0.1 <= lat[i] <= maximum(by) + 0.1))]
            cap = [min(1, 1 / (ls * hypot(ue[i, k], vn[i, k]) / (ls * fmax * 1e3))) for i in I]       # length ≤ that of |F| = fmax
            arrows2d!(ax, lon[I], lat[I], cap .* ls .* ue[I, k], cap .* ls .* vn[I, k]; color = :black, shaftwidth = 0.7, minshaftlength = 1.5,
                      tipwidth = 3.5, tiplength = 3)
        end
        if zoom === nothing
            add_moorings!(ax; ms = 2.5, alpha = 0.5)
        else
            add_moorings_typed!(ax)
            limits!(ax, minimum(bx) - 0.1, maximum(bx) + 0.1, minimum(by) - 0.1, maximum(by) + 0.1)
            k == nw && axislegend(ax; position = :rb, framevisible = true, labelsize = 7, patchsize = (6, 6),
                                  rowgap = 0, padding = (3, 3, 1, 1), backgroundcolor = (:white, 0.85))
        end
    end
    Colorbar(fig[2:3, 5], hm; label = clabel, labelsize = 9, ticklabelsize = 8, width = 8)
    colgap!(fig.layout, 6); rowgap!(fig.layout, 4)
    savefig(fname * (zoom === nothing ? "_full.png" : "_zoom$(ztag).png"), fig)
end
function fig_budget_windows(band = BAND; n = 1)
    lon, lat, ang = NCDataset(g -> (mod.(Float64.(g["lon_rho"][:, :]), 360), Float64.(g["lat_rho"][:, :]), Float64.(g["angle"][:, :])), GRID)
    mk = NCDataset(d -> d["mask"][:, :] .== 1, joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    dA = NCDataset(d -> Float64.(d["dA"][:, :]), joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    bx, by = grid_outline(ZOOM_GRID)
    inz = [mk[i] && inpoly(lon[i], lat[i], bx, by) for i in CartesianIndices(lon)]
    ig(F, m) = (ok = m .& isfinite.(F); sum(F[ok] .* dA[ok]) / 1e9)
    nw = length(TWIN); sz = size(lon)
    mdivF = zeros(sz..., nw); D = zeros(sz..., nw); Fe = zeros(sz..., nw); Fn = zeros(sz..., nw); t0 = DateTime[]
    for (k, w) in enumerate(TWIN)
        d = joinpath(mean_root, "flux_$band"); fn = first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d)))
        push!(t0, DateTime(match(r"_(\d{8}T\d{2})\.nc$", fn)[1], dateformat"yyyymmddTHH"))
        dv, dE, WI, fx, fy = NCDataset(ds -> Tuple(Float64.(ds[v].var[:, :, n+1]) for v in ("divF", "dEdt", "WI", "Fx", "Fy")), joinpath(d, fn))
        src = anrn_map(band, ["An1", "An2", "An3", "An4", "An5", "Rn1", "Rn2", "Rn3", "TC", "EC1", "EC2", "EC3"], n; windows = [w]) .+
              ifelse.(isnan.(WI), 0.0, WI)
        mdivF[:, :, k] = .-dv; D[:, :, k] = dE .+ dv .- src
        Fe[:, :, k] = fx .* cos.(ang) .- fy .* sin.(ang); Fn[:, :, k] = fx .* sin.(ang) .+ fy .* cos.(ang)
        GC.gc()
    end
    Fm = hypot.(Fe, Fn)
    lim = parse(Float64, get(ENV, "WMF_BUDMAP_LIM", "25"))
    fmax = round(1e-3 * quantile(filter(isfinite, Fm[repeat(mk, 1, 1, nw)]), 0.99); sigdigits = 1)   # kW m-1
    for zoom in (nothing, true)
        m = zoom === nothing ? mk : inz; wh = zoom === nothing ? "over the mask" : "over the mask inside the black box"
        for (tag, F, ttl, sub) in (("divF", mdivF, "Mode-$n flux convergence −∇·F$n", "red: flux converges (mode $n gains), blue: diverges (radiates out)"),
                                   ("D", D, "Mode-$n residual D$n", "D$n = dE$n/dt + ∇·F$n − (A$n + R$n + Σₘ TC[m,$n] + EC + WI), all Σ over m = 0–10; < 0: dissipation"))
            V = [@sprintf("%.2f GW", ig(F[:, :, k], m)) for k in 1:nw]
            @printf("%s %s %s: %s\n", tag, zoom === nothing ? "full" : "zoom", wh, join(V, "  "))
            draw_window_maps(F, t0, "$ttl per 3-day window, $band", sub * "\nGW: area integral $wh",
                             "budget_windows_$(tag)_mode$(n)_$(band)_$(MASK_TAG)"; zoom, lim, V)
            GC.gc()
        end
        st = zoom === nothing ? 36 : 18; deg = round(0.9 * st * 2.7 / 111; digits = 2); ls = deg / (1e3 * fmax)   # |F| ≥ fmax: ~ one arrow spacing
        draw_window_maps(Fm, t0, "Mode-$n energy flux F$n = H⟨p$n u$n⟩ per 3-day window, $band",
                         "colour: |F$n|; arrows: F$n (every $(st)th point; arrow length ∝ |F$n|, capped at $fmax kW m⁻¹ = $(deg)°)",
                         "budget_windows_flux_mode$(n)_$(band)_$(MASK_TAG)"; zoom, cmap = :amp, crange = (0, fmax), clabel = "|F$n| (kW m⁻¹)",
                         scale = 1e-3, vec = (Fe, Fn, st, ls, fmax))
        GC.gc()
    end
end
"budgetwinmap" in FIGS && foreach(n -> fig_budget_windows(; n), parse.(Int, split(get(ENV, "WMF_ANRN_MODES", "1"), ",")))

# ---------------------------------------------------------------- Fig 13c: Fig 13b per window, one figure per term
# panels = windows TWIN (2 x 4), same colour range ±WMF_TCM1_LIM; titles: window dates (72-h windows) and the
# area integral (as Fig 13b). -> tc_mode1_windows_<TC01|TC1m>_<band>_<full|zoom<tag>>.png
function fig_tc_mode1_windows(band = BAND; zoom = nothing, nmode = 10)
    lon, lat, h = NCDataset(g -> (mod.(Float64.(g["lon_rho"][:, :]), 360), Float64.(g["lat_rho"][:, :]), Float64.(g["h"][:, :])), GRID)
    sp, dA = NCDataset(d -> ((d["sponge"][:, :] .== 1) .| (d["edge"][:, :] .== 1), Float64.(d["dA"][:, :])),
                       joinpath(mean_root, "mask", "mask_$MASK_TAG.nc")); s = Int(MASK_SP)
    nw = length(TWIN); G = zeros(size(h)..., nw); S = zeros(size(h)..., nw); t0 = DateTime[]
    for (k, w) in enumerate(TWIN)
        d = joinpath(mean_root, "TC_$band"); fn = first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d)))
        push!(t0, DateTime(match(r"_(\d{8}T\d{2})\.nc$", fn)[1], dateformat"yyyymmddTHH"))
        G[:, :, k], S[:, :, k] = NCDataset(ds -> (Float64.(ds["TC_$band"].var[:, :, 1, 2]),
                                                  dropdims(sum(Float64.(ds["TC_$band"].var[:, :, 2, 3:nmode+1]); dims = 3); dims = 3)), joinpath(d, fn))
    end
    bx, by = grid_outline(ZOOM_GRID); ztag = replace(splitext(basename(ZOOM_GRID))[1], "roms_grd_" => "")
    rg = zoom === nothing ? .!sp :
         (bb = (minimum(bx) - 0.5, maximum(bx) + 0.5, minimum(by) - 0.5, maximum(by) + 0.5);
          [!sp[i] && bb[1] <= lon[i] <= bb[2] && bb[3] <= lat[i] <= bb[4] && inpoly(lon[i], lat[i], bx, by) for i in CartesianIndices(lon)])
    integ(F) = (ok = rg .& isfinite.(F); sum(F[ok] .* dA[ok]) / 1e9)
    where_ = zoom === nothing ? "outside the $(s)-pt sponge" : "inside the $ztag grid (black box)"
    lim = parse(Float64, get(ENV, "WMF_TCM1_LIM", "25"))
    for (tag, ttl, sgn, F) in (("TC01", "Mode-1 generation, barotropic → mode 1: TC[0,1]", "TC[m,n] = from mode m into mode n; red: mode 1 gains from the barotropic tide", G),
                               ("TC1m", "Mode-1 topographic scattering, mode 1 → modes 2–10: Σₘ₌₂¹⁰ TC[1,m]", "TC[m,n] = from mode m into mode n; red: mode 1 loses to modes 2–10, blue: mode 1 gains from them", S))
        V = [integ(F[:, :, k]) for k in 1:nw]
        @printf("%s %s per window, %s [GW]: %s  (mean %.3f)\n", band, tag, where_, join([@sprintf("%.2f", v) for v in V], " "), mean(V))
        fig = Figure(; figkw(zoom === nothing ? 22 : 21, zoom === nothing ? 14 : 14.5)..., backgroundcolor = :white)
        Label(fig[0, 1:5], "$ttl, $band, windows $(first(TWIN))–$(last(TWIN))"; halign = :left, font = :bold, fontsize = 11)
        Label(fig[1, 1:5], "$sgn\nGW: area integral $where_ (mean of windows $(@sprintf("%.2f", mean(V))) GW)\n" *
              (zoom === nothing ? "grey: $(s)-pt sponge; black box: $ztag grid; " : "") * "contours h = 200, 500, 1000, 3000 m" * (zoom === nothing ? "" : " (grey), 3500 m (green: the rise)");
              halign = :left, justification = :left, fontsize = 8, color = INK2)
        hm = nothing
        for k in 1:nw
            r, c = fldmod1(k, 4)
            ax = topdown_axis(fig[1 + r, c]; title = @sprintf("win %d: %s – %s\n%.2f GW", TWIN[k], Dates.format(t0[k], "mm-dd"),
                              Dates.format(t0[k] + Hour(72), "mm-dd"), V[k]), titlealign = :left, titlesize = 9,
                              xlabel = r == 2 ? "Longitude" : "", ylabel = c == 1 ? "Latitude" : "",
                              xticklabelsvisible = r == 2, yticklabelsvisible = c == 1, xticklabelsize = 8, yticklabelsize = 8,
                              xlabelsize = 9, ylabelsize = 9)
            hm = plot_curvilinear!(ax, lon, lat, ifelse.(sp, NaN, 1e3 .* F[:, :, k]); colormap = Reverse(:RdBu), colorrange = (-lim, lim),
                                   nan_color = RGBf(0.86, 0.86, 0.86), highclip = colorant"#67001f", lowclip = colorant"#053061")
            contour!(ax, lon, lat, h; levels = [200, 500, 1000, 3000], color = (:black, 0.35), linewidth = 0.4)
            zoom === nothing || contour!(ax, lon, lat, h; levels = [3500], color = colorant"#00a651", linewidth = 0.5)
            lines!(ax, bx, by; color = :black, linewidth = 1)
            if zoom === nothing
                add_moorings!(ax; ms = 2.5, alpha = 0.5)
            else
                add_moorings_typed!(ax)
                limits!(ax, minimum(bx) - 0.1, maximum(bx) + 0.1, minimum(by) - 0.1, maximum(by) + 0.1)
                k == nw && axislegend(ax; position = :rb, framevisible = true, labelsize = 7, patchsize = (6, 6),
                                      rowgap = 0, padding = (3, 3, 1, 1), backgroundcolor = (:white, 0.85))
            end
        end
        Colorbar(fig[2:3, 5], hm; label = "mW m⁻²", labelsize = 9, ticklabelsize = 8, width = 8)
        colgap!(fig.layout, 6); rowgap!(fig.layout, 4)
        savefig("tc_mode1_windows_$(tag)_$(band)_" * (zoom === nothing ? "full" : "zoom$ztag") * ".png", fig)
    end
end
if "tcmode1win" in FIGS
    fig_tc_mode1_windows()
    fig_tc_mode1_windows(; zoom = true)
end

# ---------------------------------------------------------------- Fig 12b: the modes 1-4 budget, one panel per window
# Same bars as budget_bars_<band>_m1-4 (modes n = 1..mmax, + mode-0 wind, topo for reference), windows TWIN, common y.
# -> budget_bars_windows_<band>_m1-4_<mask>.png
const BUDGET_SHORT = Dict("dE/dt" => "dE/dt", "KE adv." => "KE", "APE adv." => "APE", "production" => "Rn",
                          "wind" => "WI", "generation" => "TCgen", "topo scat." => "TCscat", "three-way" => "EC",
                          "flux div." => "−∇·F", "residual" => "D")
function fig_budget_bars_windows(band = BAND; mmax = MMAX)
    S, method = budget_series(band; mmax)
    term(ts, ns) = vec(sum(sum(S[t][ns .+ 1, :] for t in ts); dims = 1))
    bars = Any[(BUDGET_SHORT[lab], C_BUDGET[lab], term(ts, 1:mmax)) for (lab, _, ts) in BUDGET_GROUPS]
    push!(bars, ("WI₀", (C_BUDGET["wind"], 0.45), term(["WI"], 0:0)), ("−gen₀", (C_BUDGET["topo scat."], 0.45), term(["TCscat"], 0:0)))
    nref = 2
    nb = length(bars); x = 1:nb; V = reduce(hcat, last.(bars))                     # (window, bar)
    tc = NCDataset(joinpath(mean_root, "mask", "AnRn_area_$MASK_TAG.nc")) do d
        wk = Int.(d["window"][:])
        [DateTime(1994, 1, 1) + Millisecond(round(Int64, 1000 * d["t_start"].var[findfirst(==(w), wk)])) for w in TWIN],
        [DateTime(1994, 1, 1) + Millisecond(round(Int64, 1000 * d["t_end"].var[findfirst(==(w), wk)])) for w in TWIN]
    end
    lo, hi = extrema(V); pad = 0.14 * (hi - lo); yl = (min(lo, 0) - pad, max(hi, 0) + pad)
    fig = Figure(; figkw(24, 13)..., backgroundcolor = :white)
    Label(fig[0, 1:4], "Mode-n energy budget per window, $band, baroclinic modes 1–$mmax"; halign = :left, font = :bold, fontsize = 11)
    Label(fig[1, 1:4], "$MASK_TXT; terms = Σ_{m≤$mmax} X[m,n]; > 0: modes 1–$mmax gain; dE/dt (left of the 1st dashed line) = sum of the bars between the dashed lines\n" *
          "KE = An1+2, APE = An3+4+5, Rn = Rn1+2+3, WI = wind work, TCgen = TC[0,n] generation, TCscat = Σ_{m=1..10} TC[m,n] topographic scattering, EC = EC1+2+3,\n" *
          "−∇·F = flux divergence, D = residual (without the m = 5–10 TC exchange);  right of the 2nd dashed line (light), for reference, not in the sum:\n" *
          "WI₀ = mode-0 wind work, −gen₀ = −total generation Σ_{m=1..10} TC[m,0] (what mode 0 loses)";
          halign = :left, justification = :left, fontsize = 8, color = INK2)
    for (k, w) in enumerate(TWIN)
        r, c = fldmod1(k, 4)
        ax = Axis(fig[r+1, c]; title = "window $w  " * Dates.format(tc[1][k], "dd u") * "–" * Dates.format(tc[2][k], "dd u"),
                  titlealign = :left, titlesize = 9, titlefont = :regular,
                  xticks = (x, first.(bars)), xticklabelsize = 7, xticklabelrotation = π / 2, xticklabelsvisible = r == 2,
                  ylabel = c == 1 ? "GW" : "", yticklabelsvisible = c == 1, yticklabelsize = 8,
                  xgridvisible = false, ygridcolor = (:black, 0.08), leftspinevisible = false, rightspinevisible = false,
                  topspinevisible = false, bottomspinecolor = INK2, ytickcolor = INK2, xticksvisible = false)
        hlines!(ax, [0]; color = INK, linewidth = 0.8)
        vlines!(ax, [1.5, nb - nref + 0.5]; color = (INK2, 0.5), linewidth = 0.7, linestyle = :dash)
        barplot!(ax, x, V[k, :]; color = [b[2] for b in bars], gap = 0.25, strokewidth = 0)
        for i in findall(in(("dE/dt", "TCgen", "TCscat", "−∇·F", "D")), first.(bars))   # label the large bars
            v = V[k, i]; text!(ax, i, v; text = @sprintf("%.2f", v), align = (:center, v >= 0 ? :bottom : :top),
                               offset = (0, v >= 0 ? 2 : -2), fontsize = 6.5, color = INK)
        end
        ylims!(ax, yl...)
        @printf("  window %d: %s  (closure %.1e GW)\n", w, join([@sprintf("%s %.3f", b[1], V[k, i]) for (i, b) in enumerate(bars)], ", "),
                sum(V[k, 2:nb-nref]) - V[k, 1])
    end
    colgap!(fig.layout, 8); rowgap!(fig.layout, 4)
    savefig("budget_bars_windows_$(band)_m1-$(mmax)_$MASK_TAG.png", fig)
    return fig
end
"budgetwin" in FIGS && fig_budget_bars_windows()

# ---------------------------------------------------------------- Fig 14: how much of the baroclinic signal the modes hold
# From step 9 (<f>_n_<band> files), f = u, v, p, mean of windows TWIN:
#   original  <f>_bcvar = ⟨∫ f_bc² dz⟩ (all of the baroclinic part, depth-integrated)
#   mode n    <f>_nvar  = ⟨H f_n²⟩ (mode n's share; ∫ φm φn dz = H δmn, so the modes add up to the original)
# maps: original, mode 1, Σ modes 1–4, Σ modes 1–10 (log10, one colour scale per field); subtitle: % of the original,
# area integral over the mask (and the median of the point-wise ratio). -> modesum_<band>_<mask>.png
# p_n of step 9 with the heave correction (WMF_P_HEAVE=1): attribute heave_correction of the window files
heave_corrected(band) = (d = joinpath(mean_root, "p_n_$band"); f = joinpath(d, first(filter(x -> endswith(x, ".nc"), readdir(d))));
                         NCDataset(ds -> get(ds.attrib, "heave_correction", "none") != "none", f))
function fig_mode_sum(band = BAND; nmode = 10)
    lon, lat, h = NCDataset(g -> (g["lon_rho"][:, :], g["lat_rho"][:, :], g["h"][:, :]), GRID)
    mk, dA, sp = NCDataset(d -> (d["mask"][:, :] .== 1, Float64.(d["dA"][:, :]), (d["sponge"][:, :] .== 1) .| (d["edge"][:, :] .== 1)),
                           joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    wf(v, w) = (d = joinpath(mean_root, v); joinpath(d, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d)))))
    sets = [("mode 1", 1:1), ("modes 1–4", 1:4), ("modes 1–$nmode", 1:nmode)]
    fields = [("u", "u (along ξ)", "m³ s⁻²"), ("v", "v (along η)", "m³ s⁻²"), ("p", "p", "Pa² m")]
    fig = Figure(; figkw(24, 20)..., backgroundcolor = :white)
    Label(fig[0, 1:5], "Baroclinic signal held by the modes, $band, mean of windows $(first(TWIN))–$(last(TWIN))"; halign = :left, font = :bold, fontsize = 11)
    Label(fig[1, 1:5], "original: ⟨∫ f_bc² dz⟩ (depth-integrated baroclinic variance);  modes: Σₙ ⟨H fₙ²⟩ (∫φₘφₙ dz = H δₘₙ, so all modes add up to the original)\n" *
          "% = area integral over the mask ($MASK_TXT) / original;  med = median over the mask of the point-wise ratio\n" *
          "grey: outside the mask (sponge, shelf, land);  log10 colour scale per row" *
          (heave_corrected(band) ? "\np: modes heave-corrected (pₙ − Kₙ ζ_wave), original not: the barotropic heave left in p_bc is not held by the modes" : "");
          halign = :left, justification = :left, fontsize = 8, color = INK2)
    println("$band, mask $MASK_TAG: share of the baroclinic variance (area integral over the mask | median point-wise ratio)")
    for (r, (f, ttl, unit)) in enumerate(fields)
        bc = zeros(size(h)); nv = zeros(size(h)..., nmode)
        for w in TWIN
            NCDataset(wf("$(f)_n_$band", w)) do d
                bc .+= Float64.(d["$(f)_bcvar"].var[:, :]) ./ length(TWIN); nv .+= Float64.(d["$(f)_nvar"].var[:, :, 1:nmode]) ./ length(TWIN)
            end
        end
        maps = [("original", bc); [(l, dropdims(sum(nv[:, :, ns]; dims = 3); dims = 3)) for (l, ns) in sets]]
        ok = mk .& isfinite.(bc) .& (bc .> 0)
        tot = sum(bc[ok] .* dA[ok])
        vals = filter(isfinite, log10.(bc[ok]))
        lo, hi = quantile(vals, 0.02), quantile(vals, 0.995)
        hm = nothing
        for (c, (lab, F)) in enumerate(maps)
            pct = 100 * sum(F[ok] .* dA[ok]) / tot; med = 100 * median(F[ok] ./ bc[ok])
            sub = c == 1 ? @sprintf("∫ over the mask = %.3g %s m²", tot, unit) : @sprintf("%.1f%% of the original  (med %.0f%%)", pct, med)
            c > 1 && @printf("  %s %-12s %6.1f%%  | %5.1f%%\n", f, lab, pct, med)
            ax = topdown_axis(fig[r+1, c]; title = "($(Char('a' + 4(r - 1) + c - 1))) $ttl, $lab", titlealign = :left, titlesize = 9.5,
                              subtitle = sub, subtitlesize = 8, subtitlecolor = INK2,
                              xlabel = r == 3 ? "Longitude" : "", ylabel = c == 1 ? "Latitude" : "",
                              xticklabelsvisible = r == 3, yticklabelsvisible = c == 1, xticklabelsize = 8, yticklabelsize = 8)
            G = ifelse.(.!mk .| .!isfinite.(F) .| (F .<= 0), NaN, log10.(F))                 # outside the mask grey
            hm = plot_curvilinear!(ax, lon, lat, G; colormap = :viridis, colorrange = (lo, hi), nan_color = RGBf(0.86, 0.86, 0.86),
                                   lowclip = :black, highclip = :white)
        end
        Colorbar(fig[r+1, 5], hm; label = "log₁₀ $unit", labelsize = 9, ticklabelsize = 8, width = 8)
    end
    colgap!(fig.layout, 6); rowgap!(fig.layout, 4)
    savefig("modesum_$(band)_$MASK_TAG.png", fig)
    return fig
end
"modesum" in FIGS && fig_mode_sum()


# modes 1..mmax budget as fractions of generation (per window, GW): generation = Σ_n TC[0,n] is balanced by
#   lost locally −D, stored dE/dt, radiated out ∇·F (= −(−∇·F)), mean-flow −(An+Rn+EC), topo scattering to modes 5..10
#   −Σ_{m≥1} TC[m,n], wind −WI; these "uses" add up to 100% of generation in every window.
const FRAC_ROWS = [("Residual D", "lost locally"), ("Tendency dE/dt", "stored (spring–neap)"), ("Radiated out (−∇·F)", "radiated out"),
                   ("Mean-flow terms (An + Rn + EC)", "to / from the mean flow"), ("Topographic scattering to modes 5–10", "scattered to modes 5–10"),
                   ("Wind work (WI)", "wind")]
function budget_fractions(S; mmax = MMAX)
    ns = 2:mmax+1; t(k) = vec(sum(S[k][ns, :]; dims = 1))
    gen = t("TCgen")
    mf = sum(t(k) for k in ("An1", "An2", "An3", "An4", "An5", "Rn1", "Rn2", "Rn3", "EC1", "EC2", "EC3") if haskey(S, k))
    vals = Dict("generation" => gen, "Residual D" => t("D"), "Tendency dE/dt" => t("dEdt"), "Radiated out (−∇·F)" => t("divF"),
                "Mean-flow terms (An + Rn + EC)" => mf, "Topographic scattering to modes 5–10" => t("TCscat"), "Wind work (WI)" => t("WI"))
    uses = Dict("Residual D" => -vals["Residual D"], "Tendency dE/dt" => vals["Tendency dE/dt"], "Radiated out (−∇·F)" => -vals["Radiated out (−∇·F)"],
                "Mean-flow terms (An + Rn + EC)" => -mf, "Topographic scattering to modes 5–10" => -vals["Topographic scattering to modes 5–10"],
                "Wind work (WI)" => -vals["Wind work (WI)"])                 # > 0: takes energy from generation
    return vals, uses
end
function write_fraction_table(band = BAND; mmax = MMAX, mask_tag = MASK_TAG)
    S, _ = budget_series(band; mmax, mask_tag)
    vals, uses = budget_fractions(S; mmax); g = mean(vals["generation"])
    io = IOBuffer()
    println(io, "Budget of modes 1–$mmax as a fraction of generation, $RUN, $band, mask $mask_tag, mean of windows $(first(TWIN))–$(last(TWIN))")
    println(io, "(% = share of generation each term takes; > 0 takes energy, < 0 supplies; the rows add up to 100%)\n")
    @printf(io, "%-40s %8s %8s   %s\n", "Term", "GW", "% gen", "meaning")
    @printf(io, "%-40s %8.2f %7.0f%%\n", "Generation (modes 1–$mmax)", g, 100)
    for (k, m) in FRAC_ROWS
        @printf(io, "%-40s %8.2f %7.0f%%   %s\n", k, mean(vals[k]), 100mean(uses[k]) / g, m)
    end
    @printf(io, "%-40s %8s %7.0f%%\n", "sum of the rows", "", 100sum(mean(uses[k]) for (k, _) in FRAC_ROWS) / g)
    txt = String(take!(io)); print(txt)
    f = "budget_fraction_$(band)_m1-$(mmax)_$mask_tag.txt"
    write(joinpath(fig_dir, f), txt); CHECK_DIR === nothing || write(joinpath(CHECK_DIR, f), txt)
    println("saved ", joinpath(fig_dir, f))
end
"fractab" in FIGS && write_fraction_table()

# ---------------------------------------------------------------- Fig 15: nested masks
# Budget of the baroclinic modes 1..mmax (as Fig 12, TC split, D without the m > mmax TC exchange) for the masks
# h_min = WMF_NEST_HMINS (default 150, 200, 300, 500, 1000, 2000 m) outside the run's sponge, against h_min:
#   (a) generation Σ_n TC[0,n], −∇·F, D [GW];  (b) every term as % of generation (budget_fractions: lost locally −D,
#   stored dE/dt, radiated out ∇·F, mean flow −(An+Rn+EC), topo scattering to modes 5..10; they add up to 100%).
#   Where the mask is trustworthy these should change smoothly with h_min (the shelf blow-up of the 1/c^k terms shows up
#   as a jump at small h_min).
# (b) modal flux check from step 9.5 (modecheck_<band>): net flux into the mask −∫∇·F dA of the full baroclinic flux
#   ⟨∫ p_bc u_bc dz⟩ vs Σ_n H⟨p_n u_n⟩ for modes 1..mmax and 1..NMODE (ratio to the full), mean of windows TWIN.
# -> nested_masks_<band>_m1-<mmax>.png
function flux_div_fv(Fx, Fy, pm, pn)                                      # as flux_div of Fns.jl
    nx, ny = size(Fx)
    fu = 0.5 .* (Fx[1:end-1, :] .+ Fx[2:end, :]) .* (2 ./ (pn[1:end-1, :] .+ pn[2:end, :]))
    fv = 0.5 .* (Fy[:, 1:end-1] .+ Fy[:, 2:end]) .* (2 ./ (pm[:, 1:end-1] .+ pm[:, 2:end]))
    d = fill(NaN, nx, ny)
    @views d[2:nx-1, 2:ny-1] .= pm[2:nx-1, 2:ny-1] .* pn[2:nx-1, 2:ny-1] .*
                                ((fu[2:nx-1, 2:ny-1] .- fu[1:nx-2, 2:ny-1]) .+ (fv[2:nx-1, 2:ny-1] .- fv[2:nx-1, 1:ny-2]))
    return d
end

function fig_nested_masks(band = BAND; mmax = MMAX, hmins = parse.(Int, split(get(ENV, "WMF_NEST_HMINS", "150,200,300,500,1000,2000"), ",")))
    sp = RUN_FILES[RUN].sponge
    tags = ["h$(h)_sp$sp" for h in hmins]
    ok = [isfile(joinpath(mean_root, "budget", "budget_$(band)_$(t)_M$(mmax).nc")) for t in tags]
    all(ok) || @warn "no budget for $(tags[.!ok]): left out"
    hs = hmins[ok]; tags = tags[ok]
    names = ["generation", "−∇·F", "D"]; cols = [C_BUDGET["generation"], C_BUDGET["flux div."], C_BUDGET["residual"]]
    V = Dict(n => zeros(length(hs), length(TWIN)) for n in names)
    fr = [k for (k, _) in FRAC_ROWS if k != "Wind work (WI)"]
    frc = [C_BUDGET["residual"], C_BUDGET["dE/dt"], C_BUDGET["flux div."], C_BUDGET["production"], C_BUDGET["topo scat."]]
    P = Dict(k => zeros(length(hs)) for k in fr)                           # % of generation (of the window means)
    for (k, t) in enumerate(tags)
        S, _ = budget_series(band; mmax, mask_tag = t)
        vals, uses = budget_fractions(S; mmax)
        V["generation"][k, :] = vals["generation"]; V["−∇·F"][k, :] = vals["Radiated out (−∇·F)"]; V["D"][k, :] = vals["Residual D"]
        for r in fr; P[r][k] = 100 * mean(uses[r]) / mean(vals["generation"]); end
    end
    # (b) modal flux check: net flux into each mask, full vs modal
    pm, pn = NCDataset(g -> (Float64.(g["pm"].var[:, :]), Float64.(g["pn"].var[:, :])), GRID)
    dmc = joinpath(mean_root, "modecheck_$band"); havemc = isdir(dmc)
    R = Dict(l => fill(NaN, length(hs), length(TWIN)) for l in ("full", "modes 1–$mmax", "modes 1–10"))
    if havemc
        masks = [NCDataset(d -> (d["mask"][:, :] .== 1, Float64.(d["dA"][:, :])), joinpath(mean_root, "mask", "mask_$t.nc")) for t in tags]
        for (iw, w) in enumerate(TWIN)
            f = joinpath(dmc, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(dmc))))
            Df, D4, D10 = NCDataset(f) do d
                fx, fy = Float64.(d["Fx_mode"].var[:, :, :]), Float64.(d["Fy_mode"].var[:, :, :])
                flux_div_fv(Float64.(d["Fx_full"].var[:, :]), Float64.(d["Fy_full"].var[:, :]), pm, pn),
                flux_div_fv(dropdims(sum(fx[:, :, 1:mmax]; dims = 3); dims = 3), dropdims(sum(fy[:, :, 1:mmax]; dims = 3); dims = 3), pm, pn),
                flux_div_fv(dropdims(sum(fx; dims = 3); dims = 3), dropdims(sum(fy; dims = 3); dims = 3), pm, pn)
            end
            for (k, (mk, dA)) in enumerate(masks)
                g = mk .& isfinite.(Df) .& isfinite.(D10) .& isfinite.(D4)
                R["full"][k, iw] = -sum(Df[g] .* dA[g]) / 1e9; R["modes 1–$mmax"][k, iw] = -sum(D4[g] .* dA[g]) / 1e9
                R["modes 1–10"][k, iw] = -sum(D10[g] .* dA[g]) / 1e9
            end
        end
    else
        @warn "no $dmc (step 9.5): panel (b) left empty"
    end
    println("$band, nested masks (modes 1-$mmax), mean of windows $(first(TWIN))-$(last(TWIN)) [GW]")
    @printf("  %-6s %9s %9s %9s | %s | %9s %9s %9s\n", "h_min", names..., "% gen: D, dE/dt, rad, mean flow, scat", "F full", "F 1-$mmax", "F 1-10")
    for k in eachindex(hs)
        @printf("  %-6d %s | %s | %9.3f %9.3f %9.3f\n", hs[k], join([@sprintf("%9.3f", mean(V[n][k, :])) for n in names], " "),
                join([@sprintf("%5.0f", P[r][k]) for r in fr], " "),
                mean(R["full"][k, :]), mean(R["modes 1–$mmax"][k, :]), mean(R["modes 1–10"][k, :]))
    end
    fig = Figure(; figkw(26, 10)..., backgroundcolor = :white)
    Label(fig[0, 1:3], "Nested masks, $band, baroclinic modes 1–$mmax, mean of windows $(first(TWIN))–$(last(TWIN)) (±1 std)"; halign = :left, font = :bold, fontsize = 11)
    Label(fig[1, 1:3], "mask: h ≥ h_min outside the $sp-pt sponge;  (b): share of generation each term takes (> 0 takes energy, < 0 supplies; the lines add up to 100%)\n" *
          "(c): net flux into the mask −∫∇·F dA from the full baroclinic flux ⟨∫ p_bc u_bc dz⟩ (step 9.5) and from the modal fluxes Σₙ H⟨pₙuₙ⟩; ratio modal / full on the right";
          halign = :left, justification = :left, fontsize = 7.5, color = INK2)
    axk = (; xscale = log10, xticks = (hs, string.(hs)), xlabel = "h_min (m)", xgridvisible = false, ygridcolor = (:black, 0.08),
           rightspinevisible = false, topspinevisible = false, leftspinecolor = INK2, bottomspinecolor = INK2, titlealign = :left, titlesize = 10)
    ax = Axis(fig[2, 1]; title = "(a) budget terms vs h_min", ylabel = "GW", axk...)
    hlines!(ax, [0]; color = INK, linewidth = 0.8)
    for (n, c) in zip(names, cols)
        μ = vec(mean(V[n]; dims = 2)); σ = vec(std(V[n]; dims = 2))
        band!(ax, hs, μ .- σ, μ .+ σ; color = (c, 0.15))
        lines!(ax, hs, μ; color = c, linewidth = 2, label = n); scatter!(ax, hs, μ; color = c, markersize = 8, strokecolor = :white, strokewidth = 1)
    end
    axislegend(ax; position = :rb, framevisible = false, labelsize = 8.5, patchsize = (16, 8))
    axf = Axis(fig[2, 2]; title = "(b) % of generation", ylabel = "% of generation", axk...)
    hlines!(axf, [0]; color = INK, linewidth = 0.8)
    for (r, c) in zip(fr, frc)
        lines!(axf, hs, P[r]; color = c, linewidth = 2, label = first(FRAC_ROWS[findfirst(x -> x[1] == r, FRAC_ROWS)][2:2]))
        scatter!(axf, hs, P[r]; color = c, markersize = 7, strokecolor = :white, strokewidth = 1)
    end
    axislegend(axf; position = :lt, framevisible = false, labelsize = 8, patchsize = (16, 8))
    axb = Axis(fig[2, 3]; title = "(c) modal flux check (net flux in)", ylabel = "GW", axk...)
    hlines!(axb, [0]; color = INK, linewidth = 0.8)
    for (l, c, ls) in (("full", INK, :solid), ("modes 1–$mmax", C_BUDGET["flux div."], :dash), ("modes 1–10", C_BUDGET["flux div."], :solid))
        μ = vec(mean(R[l]; dims = 2)); lines!(axb, hs, μ; color = c, linewidth = 2, linestyle = ls, label = l)
        scatter!(axb, hs, μ; color = c, markersize = 7, strokecolor = :white, strokewidth = 1)
    end
    if havemc
        rf = vec(mean(R["full"]; dims = 2))
        for (k, h) in enumerate(hs)
            text!(axb, h, rf[k]; text = @sprintf("%.0f%% / %.0f%%", 100mean(R["modes 1–$mmax"][k, :]) / rf[k], 100mean(R["modes 1–10"][k, :]) / rf[k]),
                  align = (:center, :bottom), offset = (0, 6), fontsize = 7, color = INK2)
        end
        text!(axb, 0.02, 0.02; text = "labels: modes 1–$mmax / modes 1–10, % of the full", space = :relative, fontsize = 7, color = INK2)
    end
    axislegend(axb; position = :rt, framevisible = false, labelsize = 8.5, patchsize = (16, 8))
    colgap!(fig.layout, 14); rowgap!(fig.layout, 4)
    savefig("nested_masks_$(band)_m1-$(mmax).png", fig)
    return fig
end
"nested" in FIGS && fig_nested_masks()

# ---------------------------------------------------------------- surface mean flow per window and over the 30 days
# window means U, V (step 2) at the top s-level, moved to rho points and rotated to east / north; the 30-day mean is the
# mean of the windows (equal length, no overlap). Colour: speed; arrows: velocity, length ∝ speed (capped at the 99th
# percentile). The whole ocean is shown (sponge not masked); land grey.
# -> meanflow_surface_windows_full/zoom<grid>.png (windows 1-10 + 30-day mean), meanflow_surface_30d_full/zoom<grid>.png
const SPEED_CMAP = Makie.to_colormap(:amp)[1:round(Int, 0.62 * end)]     # white -> medium red: black arrows stay visible
# window-mean U, V at the top s-level, at rho points, east / north: ue, vn (nx, ny, nwin + 1; the last = mean of all windows),
# NaN on land; t0 = window starts
function surface_uv()
    ang, mr = NCDataset(g -> (Float64.(g["angle"][:, :]), g["mask_rho"][:, :] .== 1), GRID)
    nx, ny = size(ang)
    fs(v) = (d = joinpath(mean_root, v); [joinpath(d, f) for f in sort(filter(f -> endswith(f, ".nc"), readdir(d)))])
    fu, fv = fs("U"), fs("V"); nw = length(fu)
    t0 = [DateTime(match(r"_(\d{8}T\d{2})\.nc$", f)[1], dateformat"yyyymmddTHH") for f in fu]
    ue = fill(NaN, nx, ny, nw + 1); vn = similar(ue)
    for w in 1:nw
        u = NCDataset(d -> Float64.(d["U"].var[:, :, end, 1]), fu[w]); v = NCDataset(d -> Float64.(d["V"].var[:, :, end, 1]), fv[w])
        ur = zeros(nx, ny); vr = zeros(nx, ny)
        ur[2:end-1, :] .= 0.5 .* (u[1:end-1, :] .+ u[2:end, :]); ur[1, :] .= u[1, :]; ur[end, :] .= u[end, :]
        vr[:, 2:end-1] .= 0.5 .* (v[:, 1:end-1] .+ v[:, 2:end]); vr[:, 1] .= v[:, 1]; vr[:, end] .= v[:, end]
        ue[:, :, w] .= ifelse.(mr, ur .* cos.(ang) .- vr .* sin.(ang), NaN)
        vn[:, :, w] .= ifelse.(mr, ur .* sin.(ang) .+ vr .* cos.(ang), NaN)
    end
    ue[:, :, end] .= dropdims(sum(ue[:, :, 1:nw]; dims = 3); dims = 3) ./ nw
    vn[:, :, end] .= dropdims(sum(vn[:, :, 1:nw]; dims = 3); dims = 3) ./ nw
    return ue, vn, t0, nw
end
function fig_meanflow_surface()
    lon, lat, h, mr = NCDataset(g -> (mod.(Float64.(g["lon_rho"][:, :]), 360), Float64.(g["lat_rho"][:, :]), Float64.(g["h"][:, :]),
                                      g["mask_rho"][:, :] .== 1), GRID)
    ue, vn, t0, nw = surface_uv()
    sp = hypot.(ue, vn)
    smax = round(quantile(filter(isfinite, sp[:, :, 1:nw]), 0.99); sigdigits = 1)        # m s-1: colour top and arrow cap
    @printf("surface speed: 99th percentile %.2f m/s, max %.2f m/s\n", smax, maximum(filter(isfinite, sp)))
    bx, by = grid_outline(ZOOM_GRID); ztag = replace(splitext(basename(ZOOM_GRID))[1], "roms_grd_" => "")
    lbl(k) = k <= nw ? @sprintf("win %d: %s – %s", k, Dates.format(t0[k], "mm-dd"), Dates.format(t0[k] + Hour(72), "mm-dd")) :
                       @sprintf("30-day mean: %s – %s", Dates.format(t0[1], "mm-dd"), Dates.format(t0[end] + Hour(72), "mm-dd"))
    function panel!(pos, k, zoom, st; first_col, last_row, tsize = 9)
        ax = topdown_axis(pos; title = lbl(k), titlealign = :left, titlesize = tsize, titlefont = k > nw ? :bold : :regular,
                          xlabel = last_row ? "Longitude" : "", ylabel = first_col ? "Latitude" : "",
                          xticklabelsvisible = last_row, yticklabelsvisible = first_col, xticklabelsize = 8, yticklabelsize = 8,
                          xlabelsize = 9, ylabelsize = 9)
        hm = plot_curvilinear!(ax, lon, lat, sp[:, :, k]; colormap = SPEED_CMAP, colorrange = (0, smax), nan_color = RGBf(0.86, 0.86, 0.86),
                               highclip = SPEED_CMAP[end])
        contour!(ax, lon, lat, h; levels = [200, 1000, 3000], color = (:black, 0.3), linewidth = 0.4)
        zoom && contour!(ax, lon, lat, h; levels = [3500], color = colorant"#00a651", linewidth = 0.5)
        lines!(ax, bx, by; color = :black, linewidth = 1)
        inb(i) = !zoom || (minimum(bx) - 0.1 <= lon[i] <= maximum(bx) + 0.1 && minimum(by) - 0.1 <= lat[i] <= maximum(by) + 0.1)
        I = [i for i in CartesianIndices(lon)[1:st:end, 1:st:end] if mr[i] && isfinite(ue[i, k]) && inb(i)]
        ls = 0.9 * st * 2.7 / 111 / smax                                                   # degrees per m s-1: smax ≈ one stride
        cap = [min(1, smax / max(sp[i, k], eps())) for i in I]
        arrows2d!(ax, lon[I], lat[I], cap .* ls .* ue[I, k], cap .* ls .* vn[I, k]; color = :black, shaftwidth = 0.7,
                  minshaftlength = 1.5, tipwidth = 3.5, tiplength = 3)
        zoom ? limits!(ax, minimum(bx) - 0.1, maximum(bx) + 0.1, minimum(by) - 0.1, maximum(by) + 0.1) : add_moorings!(ax; ms = 2.5, alpha = 0.5)
        return hm
    end
    sub(zoom, st) = "top s-level of the window-mean U, V (3-day windows, step 2), east / north;  colour: speed;  arrows: velocity, every $(st)th point, " *
                    "length ∝ speed, capped at $(smax) m s⁻¹\ncontours h = 200, 1000, 3000 m" * (zoom ? ", 3500 m (green)" : "; black box: $ztag grid") *
                    ";  sponge not masked"
    for zoom in (false, true)
        st = zoom ? 26 : 40; zt = zoom ? "_zoom$(ztag).png" : "_full.png"
        # windows 1-10 and the 30-day mean: 3 x 4
        fig = Figure(; figkw(22, 19.5)..., backgroundcolor = :white)
        Label(fig[0, 1:5], "Surface mean flow per 3-day window and over the 30 days"; halign = :left, font = :bold, fontsize = 11)
        Label(fig[1, 1:5], sub(zoom, st); halign = :left, justification = :left, fontsize = 8, color = INK2)
        hm = nothing
        for k in 1:nw+1
            r, c = fldmod1(k, 4)
            hm = panel!(fig[1 + r, c], k, zoom, st; first_col = c == 1, last_row = r == 3)
        end
        Colorbar(fig[2:4, 5], hm; label = "speed (m s⁻¹)", labelsize = 9, ticklabelsize = 8, width = 8)
        colgap!(fig.layout, 6); rowgap!(fig.layout, 4)
        savefig("meanflow_surface_windows" * zt, fig)
        # 30-day mean alone
        st1 = zoom ? 14 : 18
        fig = Figure(; figkw(16, 15)..., backgroundcolor = :white)
        Label(fig[0, 1:2], "Surface mean flow, 30-day mean"; halign = :left, font = :bold, fontsize = 11)
        Label(fig[1, 1:2], replace(sub(zoom, st1), ";  colour" => "\ncolour"); halign = :left, justification = :left, fontsize = 8, color = INK2)
        hm = panel!(fig[2, 1], nw + 1, zoom, st1; first_col = true, last_row = true, tsize = 10)
        Colorbar(fig[2, 2], hm; label = "speed (m s⁻¹)", labelsize = 9, ticklabelsize = 8, width = 8)
        colgap!(fig.layout, 6)
        savefig("meanflow_surface_30d" * zt, fig)
    end
end
"msurf" in FIGS && fig_meanflow_surface()

# surface mean flow over the windows TWIN only (2–9, as the budget and flux maps), one panel, colour bar below (as
# flux_map_bands.jl), larger fonts. -> meanflow_surface_win02-09_full.png / _zoom<grid>.png
function fig_meanflow_twin(; fs = 18)
    lon, lat, h, mr = NCDataset(g -> (mod.(Float64.(g["lon_rho"][:, :]), 360), Float64.(g["lat_rho"][:, :]), Float64.(g["h"][:, :]),
                                      g["mask_rho"][:, :] .== 1), GRID)
    ue, vn, t0, nw = surface_uv()
    u = dropdims(sum(ue[:, :, TWIN]; dims = 3); dims = 3) ./ length(TWIN); v = dropdims(sum(vn[:, :, TWIN]; dims = 3); dims = 3) ./ length(TWIN)
    ue = vn = nothing; sp = hypot.(u, v)
    smax = 1.0                                                                            # m s-1, as the 30-day figure
    bx, by = grid_outline(ZOOM_GRID); ztag = replace(splitext(basename(ZOOM_GRID))[1], "roms_grd_" => "")
    ttl = @sprintf("Surface mean flow, windows %d–%d: %s – %s", first(TWIN), last(TWIN), Dates.format(t0[first(TWIN)], "mm-dd"),
                   Dates.format(t0[last(TWIN)] + Hour(72), "mm-dd"))
    for zoom in (false, true)
        st = zoom ? 14 : 18
        lims = zoom ? (minimum(bx) - 0.1, maximum(bx) + 0.1, minimum(by) - 0.1, maximum(by) + 0.1) :
                      (extrema(lon[mr])..., extrema(lat[mr])...)
        fig = Figure(size = (700, 800), fontsize = fs)
        ax = topdown_axis(fig[1, 1]; title = ttl, titlesize = fs, titlealign = :left)
        hm = plot_curvilinear!(ax, lon, lat, sp; colormap = SPEED_CMAP, colorrange = (0, smax), nan_color = RGBf(0.86, 0.86, 0.86),
                               highclip = SPEED_CMAP[end])
        contour!(ax, lon, lat, h; levels = [200, 1000, 3000], color = (:black, 0.3), linewidth = 0.5)
        zoom && contour!(ax, lon, lat, h; levels = [3500], color = colorant"#00a651", linewidth = 0.7)
        lines!(ax, bx, by; color = :black, linewidth = 1.5)
        inb(i) = lims[1] <= lon[i] <= lims[2] && lims[3] <= lat[i] <= lims[4]
        I = [i for i in CartesianIndices(lon)[1:st:end, 1:st:end] if mr[i] && isfinite(u[i]) && inb(i)]
        ls = 0.9 * st * 2.7 / 111 / smax
        cap = [min(1, smax / max(sp[i], eps())) for i in I]
        arrows2d!(ax, lon[I], lat[I], cap .* ls .* u[I], cap .* ls .* v[I]; color = :black, shaftwidth = 1,
                  minshaftlength = 1.5, tipwidth = 5, tiplength = 4.5)
        add_moorings_typed!(ax)
        limits!(ax, lims...)
        Colorbar(fig[2, 1], hm; vertical = false, label = "speed (m s⁻¹)", flipaxis = false, width = Relative(0.8))
        savefig(@sprintf("meanflow_surface_win%02d-%02d", first(TWIN), last(TWIN)) * (zoom ? "_zoom$(ztag).png" : "_full.png"), fig)
    end
end
"msurftwin" in FIGS && fig_meanflow_twin()
"budgetmap" in FIGS && foreach(n -> fig_budget_maps(; n), parse.(Int, split(get(ENV, "WMF_ANRN_MODES", "1"), ",")))
"scat3" in FIGS && foreach(n -> fig_scatter3(; n), parse.(Int, split(get(ENV, "WMF_ANRN_MODES", "1"), ",")))

# ---------------------------------------------------------------- budget terms with the surface mean flow
# 2 x 3 maps, time mean of TWIN, budget terms over the mask (as fig_budget_maps; WMF_BUDMAP_SMOOTH: Gaussian σ km, GW of
# the unsmoothed maps): (a) −∇·F_n, (b) A_n + R_n, (c) R_n1, (d) R_n2 [mW m-2], (e) surface relative vorticity ζ/f₀
# (f₀ = f at 4°N), (f) surface speed + arrows. Surface: top s-level of the window-mean U, V, mean of the windows TWIN.
# Grey arrows of the surface velocity on (a)-(e). -> budget_speed_mode<n>_<band>_<mask>[_gauss<σ>km]_<full|zoom<tag>>.png
# ζ = pm pn [∂ξ(v/pn) − ∂η(u/pm)] at psi points from the grid-component u (nx-1, ny), v (nx, ny-1), then to rho points
# (mean of the 4 psi corners; NaN on the outer rows and next to land)
function surface_vorticity(windows = TWIN)
    pm, pn, mr = NCDataset(g -> (Float64.(g["pm"][:, :]), Float64.(g["pn"][:, :]), g["mask_rho"][:, :] .== 1), GRID)
    fs(v) = (d = joinpath(mean_root, v); [joinpath(d, f) for f in sort(filter(f -> endswith(f, ".nc"), readdir(d)))])
    fu, fv = fs("U"), fs("V")
    u = sum(NCDataset(d -> Float64.(d["U"].var[:, :, end, 1]), fu[w]) for w in windows) ./ length(windows)
    v = sum(NCDataset(d -> Float64.(d["V"].var[:, :, end, 1]), fv[w]) for w in windows) ./ length(windows)
    nx, ny = size(pm)
    pm_u = (pm[1:end-1, :] .+ pm[2:end, :]) ./ 2; pn_v = (pn[:, 1:end-1] .+ pn[:, 2:end]) ./ 2
    pp = (pm .* pn); pp_psi = (pp[1:end-1, 1:end-1] .+ pp[2:end, 1:end-1] .+ pp[1:end-1, 2:end] .+ pp[2:end, 2:end]) ./ 4
    vp = v ./ pn_v; up = u ./ pm_u
    zp = pp_psi .* ((vp[2:end, :] .- vp[1:end-1, :]) .- (up[:, 2:end] .- up[:, 1:end-1]))          # (nx-1, ny-1)
    wet = mr[1:end-1, 1:end-1] .& mr[2:end, 1:end-1] .& mr[1:end-1, 2:end] .& mr[2:end, 2:end]
    zp = ifelse.(wet, zp, NaN)
    z = fill(NaN, nx, ny)
    z[2:end-1, 2:end-1] .= (zp[1:end-1, 1:end-1] .+ zp[2:end, 1:end-1] .+ zp[1:end-1, 2:end] .+ zp[2:end, 2:end]) ./ 4
    z
end
function fig_budget_speed(band = BAND; n = 1)
    mdivF = .-flux_map(band, "divF", n)
    AR = anrn_map(band, ["An1", "An2", "An3", "An4", "An5", "Rn1", "Rn2", "Rn3"], n); GC.gc()
    R1 = anrn_map(band, ["Rn1"], n); R2 = anrn_map(band, ["Rn2"], n); GC.gc()
    terms = [("(a) flux convergence −∇·F$n", mdivF), ("(b) mean flow A$n + R$n", AR),
             ("(c) Rn1 (horizontal shear)", R1), ("(d) Rn2 (vertical shear)", R2)]
    mf = joinpath(mean_root, "mask", "mask_$MASK_TAG.nc")
    mk, dA = NCDataset(d -> (d["mask"][:, :] .== 1, Float64.(d["dA"][:, :])), mf)
    lon, lat, h, f, mr, pm, pn = NCDataset(g -> (mod.(Float64.(g["lon_rho"][:, :]), 360), Float64.(g["lat_rho"][:, :]), Float64.(g["h"][:, :]),
                                                 Float64.(g["f"][:, :]), g["mask_rho"][:, :] .== 1, Float64.(g["pm"][:, :]), Float64.(g["pn"][:, :])), GRID)
    raw = [F for (_, F) in terms]
    σkm = parse(Float64, get(ENV, "WMF_BUDMAP_SMOOTH", "0")); stag, ssub = "", ""
    if σkm > 0
        terms = [(t, gauss_smooth(F, mk, pm, pn, σkm)) for (t, F) in terms]
        stag = "_gauss$(round(Int, σkm))km"
        ssub = "\n(a)–(d) Gaussian-smoothed, σ = $(round(Int, σkm)) km over the mask (GW: of the unsmoothed maps)"
    end
    ue, vn, _, _ = surface_uv()
    um = dropdims(sum(ue[:, :, TWIN]; dims = 3); dims = 3) ./ length(TWIN)
    vm = dropdims(sum(vn[:, :, TWIN]; dims = 3); dims = 3) ./ length(TWIN)
    spd = hypot.(um, vm); ue = vn = nothing; GC.gc()
    f0 = 2 * 7.2921e-5 * sind(4.0)                                    # one f₀ (4°N, the french mooring): local f → 0 at the equator
    ζf = ifelse.(mk, surface_vorticity() ./ f0, NaN)
    smax = round(quantile(filter(isfinite, spd), 0.99); sigdigits = 1)
    zlim = round(quantile(abs.(filter(isfinite, ζf[mk])), 0.98); sigdigits = 1)
    @printf("surface mean (windows %d-%d): speed 99th pct %.2f m/s; |ζ/f| 98th pct over the mask %.2f\n", first(TWIN), last(TWIN), smax, zlim)
    lim = parse(Float64, get(ENV, "WMF_BUDMAP_LIM", "25"))
    bx, by = grid_outline(ZOOM_GRID); ztag = replace(splitext(basename(ZOOM_GRID))[1], "roms_grd_" => "")
    for zoom in (false, true)
        rg = zoom ? (bb = (minimum(bx) - 0.5, maximum(bx) + 0.5, minimum(by) - 0.5, maximum(by) + 0.5);
                     [mk[i] && bb[1] <= lon[i] <= bb[2] && bb[3] <= lat[i] <= bb[4] && inpoly(lon[i], lat[i], bx, by) for i in CartesianIndices(lon)]) : mk
        integ(F) = (ok = rg .& isfinite.(F); sum(F[ok] .* dA[ok]) / 1e9)
        V = integ.(raw)
        fig = Figure(; figkw(22, 18.5)..., backgroundcolor = :white)
        Label(fig[0, 1:3], "Mode-$n budget terms and the surface mean flow, $band, mean of windows $(first(TWIN))–$(last(TWIN))";
              halign = :left, font = :bold, fontsize = 11)
        Label(fig[1, 1:3], "(a)–(d) red: mode $n gains, blue: mode $n loses;\nGW: area integral over the mask ($MASK_TXT)" *
              (zoom ? " inside the $ztag grid (black box)" : "") * ssub * "\n" *
              "(e), (f) top s-level of the window-mean U, V (mean of windows $(first(TWIN))–$(last(TWIN)));  (e) ζ = ∂v/∂x − ∂u/∂y over the mask, f₀ = f(4°N)\n" *
              "arrows: surface velocity every $(zoom ? 22 : 34) points, capped at $smax m s⁻¹ (grey in (a)–(e))\ngrey lines: h = 200, 1000, 3000 m" * (zoom ? ", green: 3500 m" : "") *
              ";  grey fill: outside the mask (a–e), land (f)"; halign = :left, justification = :left, fontsize = 8, color = INK2)
        function base!(r, c, ttl)
            ax = topdown_axis(fig[1 + r, c]; title = ttl, titlealign = :left, titlesize = 9.5,
                              xlabel = r == 2 ? "Longitude" : "", xticklabelsvisible = r == 2, ylabel = c == 1 ? "Latitude" : "",
                              yticklabelsvisible = c == 1, xticklabelsize = 8, yticklabelsize = 8, xlabelsize = 9, ylabelsize = 9)
            ax
        end
        st = zoom ? 22 : 34
        inb(i) = !zoom || (minimum(bx) - 0.1 <= lon[i] <= maximum(bx) + 0.1 && minimum(by) - 0.1 <= lat[i] <= maximum(by) + 0.1)
        I = [i for i in CartesianIndices(lon)[1:st:end, 1:st:end] if mr[i] && isfinite(um[i]) && inb(i)]
        ls = 0.9 * st * 2.7 / 111 / smax; cap = [min(1, smax / max(spd[i], eps())) for i in I]
        quiv!(ax, col) = arrows2d!(ax, lon[I], lat[I], cap .* ls .* um[I], cap .* ls .* vm[I]; color = col, shaftwidth = 0.6,
                                   minshaftlength = 1.5, tipwidth = 3, tiplength = 2.5)
        function deco!(ax; speed = true)
            contour!(ax, lon, lat, h; levels = [200, 1000, 3000], color = (:black, 0.3), linewidth = 0.4)
            zoom && contour!(ax, lon, lat, h; levels = [3500], color = colorant"#00a651", linewidth = 0.5)
            speed && quiv!(ax, (:gray35, 0.9))
            lines!(ax, bx, by; color = :black, linewidth = 1)
            zoom ? (add_moorings_typed!(ax); limits!(ax, minimum(bx) - 0.1, maximum(bx) + 0.1, minimum(by) - 0.1, maximum(by) + 0.1)) :
                   add_moorings!(ax; ms = 2.5, alpha = 0.5)
        end
        hb = nothing
        for (k, (t, F)) in enumerate(terms)
            r, c = k <= 3 ? (1, k) : (2, 1)
            ax = base!(r, c, t * @sprintf("\n%.2f GW", V[k]))
            hb = plot_curvilinear!(ax, lon, lat, ifelse.(mk, 1e3 .* F, NaN); colormap = Reverse(:RdBu), colorrange = (-lim, lim),
                                   nan_color = RGBf(0.86, 0.86, 0.86), highclip = colorant"#67001f", lowclip = colorant"#053061")
            deco!(ax)
        end
        ax = base!(2, 2, "(e) surface vorticity ζ/f₀\n ")
        hz = plot_curvilinear!(ax, lon, lat, ζf; colormap = Reverse(:PuOr), colorrange = (-zlim, zlim), nan_color = RGBf(0.86, 0.86, 0.86),
                               highclip = Makie.to_colormap(Reverse(:PuOr))[end], lowclip = Makie.to_colormap(Reverse(:PuOr))[1])
        deco!(ax)
        ax = base!(2, 3, "(f) surface speed and velocity\n ")
        hs = plot_curvilinear!(ax, lon, lat, spd; colormap = SPEED_CMAP, colorrange = (0, smax), nan_color = RGBf(0.86, 0.86, 0.86),
                               highclip = SPEED_CMAP[end])
        quiv!(ax, :black)
        deco!(ax; speed = false)
        Colorbar(fig[4, 1], hb; vertical = false, flipaxis = false, label = "(a)–(d) mW m⁻²", labelsize = 8.5, ticklabelsize = 7.5,
                 height = 7, width = Relative(0.85))
        Colorbar(fig[4, 2], hz; vertical = false, flipaxis = false, label = "(e) ζ/f₀", labelsize = 8.5, ticklabelsize = 7.5,
                 height = 7, width = Relative(0.85))
        Colorbar(fig[4, 3], hs; vertical = false, flipaxis = false, label = "(f) speed (m s⁻¹)",
                 labelsize = 8.5, ticklabelsize = 7.5, height = 7, width = Relative(0.85))
        colgap!(fig.layout, 6); rowgap!(fig.layout, 4)
        savefig("budget_speed_mode$(n)_$(band)_$(MASK_TAG)$(stag)" * (zoom ? "_zoom$(ztag).png" : "_full.png"), fig)
        @printf("%s mode %d, %s [GW]: -divF %.3f  A+R %.3f  Rn1 %.3f  Rn2 %.3f\n", band, n, zoom ? "zoom" : "full", V...)
    end
end
"budspeed" in FIGS && foreach(n -> fig_budget_speed(; n), parse.(Int, split(get(ENV, "WMF_ANRN_MODES", "1"), ",")))
