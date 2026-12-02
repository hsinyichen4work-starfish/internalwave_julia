# mooring_hovmoller_models.jl
#
# Hovmöller diagrams along the M1 -> CPIES7 transect for 6 models (x = longitude along the line, y = time running
# down), 28 h low-pass, at the surface, 100 m and 200 m, for temp, salt, u, v, speed and direction.
# Layout 2 x 3: top row the parent / global models (GLORYS, HYCOM, NCOM 2700), bottom row the ROMS 2700 m runs.
# Same method as mooring_loc_hovmoller_hycom.jl (the 3-model version, which also has the station sections).
#
# Transect files: <SRC>_M1_CPIES7.nc, 3-D vars stored as (z, x, time), z ASCENDING (negative down), on the same
# 330 points (1 km apart). ROMS / CMEMS from extract_mooring_all.jl (step 2b of ~/model_first_check.txt);
# HYCOM / NCOM from extract_mooring_HYCOM.jl / mooring_NCOM_extraction.jl (copied from aurelia to Expanse).
# "surface" = each model's top level; 100 / 200 m are linear in z between the two levels around that depth.
# HYCOM water_temp is IN-SITU: converted to potential temperature before the low-pass.
# Each point's time series is low-passed over the whole record, then cut to [t0, t1].
#
# Runs on Expanse or aurelia (paths by host). Models without a file are skipped with a message.
#   expanse: sbatch --mem=32G -t 2:00:00 -A uso102 -p shared --wrap="julia --project=. model_validation/mooring/mooring_hovmoller_models.jl"
#   HOV_FIG=<folder> to save somewhere else; HOV_PLOT=0 skips the Hovmöller figures, HOV_SKILL=0 the skill.
#
# Skill (figure_path/skill): the similarity of every model to HYCOM and to GLORYS on each depth's Hovmöller
# (x-time) field, the same statistics as the maps of model_comp_quantification.jl (r, E′, Ê, B; equal weights,
# the x-time points valid in all models), and the complex (vector) correlation of u, v (Kundu 1976). All models are
# put on one 6-hourly time axis (GLORYS sampling) by linear interpolation of the low-passed fields, over
# skill_t0..skill_t1 (2 days inside the shown period, away from the low-pass edge of ROMS HYCOM parent).

using NCDatasets, CairoMakie, Dates, Statistics, DSP, Printf, GibbsSeaWater
CairoMakie.activate!()

const HOST = isdir("/expanse/lustre") ? "expanse" : "aurelia"
const P = HOST == "expanse" ?
    (func = "/home/hchen54/internalwave_julia/function/", ext = "/expanse/lustre/projects/uso102/hchen54/mooring_extract/",
     fig = "/expanse/lustre/projects/uso102/hchen54/figure/model_comp_hov",
     hycom = "/expanse/lustre/projects/uso102/hchen54/mooring_extract/HYCOM/",
     ncom = "/expanse/lustre/projects/uso102/hchen54/mooring_extract/NCOM2700/") :
    (func = "/home/hsinyi/Documents/Julia/function/", ext = "/home/hsinyi/roms_data/mooring_extract/",
     fig = "/home/hsinyi/figure/20261202_model_comp_hov",
     hycom = "/home/hsinyi/roms_data/HYCOM_mooring/", ncom = "/home/hsinyi/roms_data/NCOM_mooring_2700/")
include(joinpath(P.func, "fig_setup.jl"))        # figkw, figsave
include(joinpath(P.func, "butter_filters.jl"))   # lowhighpass_butter

# ---------------------------------------------------------------------------
# User input
# ---------------------------------------------------------------------------
figure_path   = get(ENV, "HOV_FIG", P.fig)
transect_name = "M1_CPIES7"
ext(run) = P.ext * "$run/$(run)_$transect_name.nc"
models = [   # (panel title, transect file); row 1 left to right, then row 2
    ("GLORYS",                     ext("CMEMS")),
    ("HYCOM",                      P.hycom * "HYCOM_$transect_name.nc"),
    ("NCOM 2700m",                 P.ncom * "NCOM_$transect_name.nc"),
    ("ROMS 2700m (GLORYS parent)", ext("design_1116_cmems_2700")),
    ("ROMS 2700m (HYCOM parent)",  ext("design_1113_hycom_2700")),
    ("ROMS 2700m (HYCOM detide)",  ext("design_1124_hycom_detide_2700")),
]
insitu_models = ["HYCOM"]                  # in-situ temperature -> potential temperature
ncol          = 3
hov_depths    = [0.0, 100.0, 200.0]        # 0 = top level of each model ("surf")
Tcut          = 28.0                       # low-pass cutoff period (hours)
filt_order    = 4
t0, t1        = DateTime(2022, 8, 22), DateTime(2022, 11, 30)   # period shown (ROMS 2700m HYCOM parent starts 08/22)
min_uv_clim   = 1.0                        # u, v colour range is at least ±this (m/s) below the surface
speed_max     = Dict(0.0 => 1.5, 100.0 => 1.25, 200.0 => 1.25)   # fixed speed colour range 0..this (m/s)
fig_w_cm, fig_h_cm = 24.0, 26.0
do_plot       = get(ENV, "HOV_PLOT", "1") != "0"     # Hovmöller figures
do_skill      = get(ENV, "HOV_SKILL", "1") != "0"    # skill tables (figure_path/skill)
short_of = Dict("GLORYS" => "GLORYS", "HYCOM" => "HYCOM", "NCOM 2700m" => "NCOM",
                "ROMS 2700m (GLORYS parent)" => "ROMS G", "ROMS 2700m (HYCOM parent)" => "ROMS H",
                "ROMS 2700m (HYCOM detide)" => "ROMS HD")
skill_order   = ["ROMS 2700m (HYCOM parent)", "ROMS 2700m (GLORYS parent)", "ROMS 2700m (HYCOM detide)",
                 "HYCOM", "NCOM 2700m", "GLORYS"]   # table columns, as in model_comp_quantification.jl
skill_refs    = ["HYCOM", "GLORYS"]
skill_t0, skill_t1 = DateTime(2022, 8, 24), DateTime(2022, 11, 28)
skill_dt      = Hour(6)

missing_files = [m for (m, f) in models if !isfile(f)]
for m in missing_files
    println("skip $m: no file ", Dict(models)[m])
end
models = [(m, f) for (m, f) in models if isfile(f)]
isempty(models) && error("no transect files found")
mkpath(figure_path)
tday(t) = Dates.value.(t .- t0) ./ 86_400_000
date_ticks = DateTime(2022, 9, 1):Month(1):t1
yticks_dates = (tday(date_ticks), Dates.format.(date_ticks, "mm/dd"))

# ---------------------------------------------------------------------------
# Low-pass row by row of an (x, time) field; per row keep the span between the first and last valid sample,
# fill gaps inside linearly, Butterworth + filtfilt, put NaN back.
# ---------------------------------------------------------------------------
function filter_rows(time, f, Tcut; N = filt_order)
    dt = median(Dates.value.(diff(time))) / 3_600_000          # hours
    out = fill(NaN, size(f))
    for k in axes(f, 1)
        good = findall(!isnan, f[k, :])
        length(good) < 2 && continue
        y = f[k, good[1]:good[end]]
        for (a, b) in zip(good[1:end-1] .- good[1] .+ 1, good[2:end] .- good[1] .+ 1)
            for i in a+1:b-1
                y[i] = y[a] + (y[b] - y[a]) * (i - a) / (b - a)
            end
        end
        yf = lowhighpass_butter(y, Tcut, dt, N, "low")
        out[k, good] = yf[good .- good[1] .+ 1]
    end
    return out
end

insitu_to_pt(temp, salt, z, lon, lat) =
    (p = gsw_p_from_z.(z, lat); gsw_pt0_from_t.(gsw_sa_from_sp.(salt, p, lon, lat), temp, p))

# one depth of a transect file -> (x, time) fields, low-passed and cut to [t0, t1]
function load_level(fname, d; insitu = false)
    NCDataset(fname) do ds
        z = Float64.(ds["z"][:])
        if d == 0
            k = argmax(z)
            rd = v -> Float64.(nomissing(ds[v][k, :, :], NaN))
        else
            k = clamp(searchsortedlast(z, -d), 1, length(z) - 1)
            w = (-d - z[k]) / (z[k+1] - z[k])
            (0 <= w <= 1) || error("$d m is outside the levels of $fname")
            rd = v -> (a = Float64.(nomissing(ds[v][k:k+1, :, :], NaN)); (1 - w) .* a[1, :, :] .+ w .* a[2, :, :])
        end
        time = ds["time"][:]
        it = findall(t -> t0 <= t <= t1, time)
        lp(f) = filter_rows(time, f, Tcut)[:, it]
        u, v = lp(rd("u")), lp(rd("v"))
        zu = d == 0 ? -z[k] : d
        lon, lat = Float64.(ds["lon"][:]), Float64.(ds["lat"][:])
        temp, salt = rd("temp"), rd("salt")
        insitu && (temp = insitu_to_pt(temp, salt, -zu, lon, lat))
        (lon = lon, dist = ds["dist"][:], mooring = ds["mooring"][:], mooring_dist = ds["mooring_dist"][:],
         z_used = zu, time = time[it],
         temp = lp(temp), salt = lp(salt), u = u, v = v,
         speed = hypot.(u, v), dir = mod.(atand.(u, v), 360))     # direction the current flows TOWARD, 0° = north
    end
end

# colour range: at most maxfrac of each panel clipped, rounded outward to a tidy step
function nice_step(r; n = 6)
    raw = r / n
    p = 10.0^floor(log10(raw))
    return p * first(m for m in (1, 2, 2.5, 5, 10) if m * p >= raw)
end
function clim_5pct(fields; symmetric = false, zero_min = false, maxfrac = 0.05)
    vals = filter(!isempty, [filter(isfinite, vec(f)) for f in fields])
    if symmetric
        m = maximum(quantile(abs.(v), 1 - maxfrac) for v in vals)
        st = nice_step(2m); m = round(ceil(m / st) * st, digits = 10)
        return (-m, m), -m:st:m
    end
    hi = maximum(quantile(v, zero_min ? 1 - maxfrac : 1 - maxfrac / 2) for v in vals)
    lo = zero_min ? 0.0 : minimum(quantile(v, maxfrac / 2) for v in vals)
    st = nice_step(hi - lo)
    lo, hi = round(floor(lo / st) * st, digits = 10), round(ceil(hi / st) * st, digits = 10)
    return (lo, hi), lo:st:hi
end
clipped_frac(f, clim) = (v = filter(isfinite, vec(f)); isempty(v) ? 0.0 : count(x -> x < clim[1] || x > clim[2], v) / length(v))

# ---------------------------------------------------------------------------
# One panel per model on a 2 x 3 grid; moorings on the line as grey dashed lines, named along the top
# ---------------------------------------------------------------------------
function plot_hovmoller(lev, q; clim, ticks, colormap, cblabel, title, fname)
    names = first.(models)
    nrow = cld(length(names), ncol)
    fig = Figure(; figkw(fig_w_cm, fig_h_cm)..., figure_padding = (4, 8, 4, 4))
    axs, hm, worst = Axis[], nothing, 0.0
    for (i, m) in enumerate(names)
        r, col = fldmod1(i, ncol)
        h = lev[m]
        f = getproperty(h, q)
        ax = Axis(fig[2r, col]; xlabel = r == nrow ? "Longitude (°E)" : "", ylabel = col == 1 ? "Date (2022)" : "",
                  yreversed = true, yticks = yticks_dates, xgridvisible = false, ygridvisible = false)
        hm = heatmap!(ax, h.lon, tday(h.time), f; colormap = colormap, colorrange = clim,
                      lowclip = q == :dir ? nothing : :black, highclip = q == :dir ? nothing : :magenta,
                      nan_color = :transparent)
        worst = max(worst, clipped_frac(f, clim))
        mlon = [h.lon[clamp(searchsortedfirst(h.dist, d), 1, length(h.lon))] for d in h.mooring_dist]
        vlines!(ax, mlon; color = (:gray20, 0.6), linestyle = :dash, linewidth = 1)
        axt = Axis(fig[2r, col]; xaxisposition = :top, xticks = (mlon, h.mooring), xticklabelsize = 6,
                   xticklabelrotation = pi / 3, xgridvisible = false, ygridvisible = false)
        hidespines!(axt); hideydecorations!(axt)
        linkxaxes!(ax, axt)
        Label(fig[2r-1, col], m, fontsize = 10, font = :bold, tellwidth = false)
        col > 1 && hideydecorations!(ax; ticks = false)
        r < nrow && hidexdecorations!(ax; ticks = false)
        push!(axs, ax)
    end
    linkaxes!(axs...)
    ylims!(axs[1], tday(t1), tday(t0))
    xlims!(axs[1], extrema(lev[names[1]].lon)...)
    Colorbar(fig[2:2nrow, ncol + 1], hm; label = cblabel, ticks = ticks)
    Label(fig[0, :], title, fontsize = 12, tellwidth = false)
    rowgap!(fig.layout, 4)
    outname = joinpath(figure_path, fname)
    figsave(outname, fig)
    println("saved ", outname, "  clim = ", clim, ", clipped ≤ ", round(100worst, digits = 1), "% per panel")
    return fig
end

hov_vars = (   # (field, long name, colourbar label, colormap, kind) ; kind = :plain / :sym / :zero / :dir
    (:temp,  "Temperature",          "Potential temperature (°C)",                :thermal, :plain),
    (:salt,  "Salinity",             "Salinity (PSU)",                            :haline,  :plain),
    (:u,     "Eastward velocity u",  "u (m/s)",                                   :balance, :sym),
    (:v,     "Northward velocity v", "v (m/s)",                                   :balance, :sym),
    (:speed, "Current speed",        "Speed (m/s)",                               :speed,   :zero),
    (:dir,   "Current direction",    "Direction toward (° clockwise from north)", :phase,   :dir),
)
tc = round(Int, Tcut)
tr_title = replace(transect_name, "_" => " – ")

# ============================================================================================================
# Skill: similarity of each model to HYCOM and to GLORYS on the Hovmöller (x-time) field of each depth
# ============================================================================================================
# Equal weights over the (x, time) points valid in every model (w = 1/N), x̄ = Σ w x, σ² = Σ w (x - x̄)²:
#   r   pattern correlation (means removed)        E′  centred RMS difference √Σ w [(x_m - x̄_m) - (x_r - x̄_r)]²
#   Ê   E′ / √[(σ_m² + σ_r²)/2] (0 = identical, √2 = uncorrelated)       B   mean difference x̄_m - x̄_r
# Vector correlation (Kundu 1976) of w = u + iv, means not removed: ρ = ⟨a b*⟩ / √(⟨|a|²⟩⟨|b|²⟩), a = model,
# b = reference; |ρ|, θ = arg ρ (model ccw from ref), Re ρ, |g| = |⟨a b*⟩ / ⟨|b|²⟩| (amplitude ratio).
function similarity(xm, xr, w)
    mm, mr = sum(w .* xm), sum(w .* xr)
    am, ar = xm .- mm, xr .- mr
    σm, σr = sqrt(sum(w .* am .^ 2)), sqrt(sum(w .* ar .^ 2))
    E = sqrt(sum(w .* (am .- ar) .^ 2))
    return (; r = sum(w .* am .* ar) / (σm * σr), E, Ehat = E / sqrt((σm^2 + σr^2) / 2), B = mm - mr, σm, σr)
end
function vector_corr(ua, va, ub, vb, w)
    a, b = complex.(ua, va), complex.(ub, vb)
    ab = sum(w .* a .* conj.(b))
    aa, bb = sum(w .* abs2.(a)), sum(w .* abs2.(b))
    ρ = ab / sqrt(aa * bb)
    return (; absρ = abs(ρ), θ = rad2deg(angle(ρ)), reρ = real(ρ), absg = abs(ab / bb))
end

# (x, time) field on its own time axis -> (x, skill time); linear in time, NaN outside the record or next to a NaN
const skill_time = collect(skill_t0:skill_dt:skill_t1)
function to_skill_time(time, f)
    th = Dates.value.(time .- skill_t0) ./ 3_600_000
    out = fill(NaN, size(f, 1), length(skill_time))
    for (j, t) in enumerate(Dates.value.(skill_time .- skill_t0) ./ 3_600_000)
        k = searchsortedlast(th, t)
        (k < 1 || k > length(th)) && continue
        if th[k] == t
            out[:, j] = f[:, k]
        elseif k < length(th)
            w = (t - th[k]) / (th[k+1] - th[k])
            out[:, j] = (1 - w) .* f[:, k] .+ w .* f[:, k+1]
        end
    end
    return out
end

skill_vars = (   # (field, name in titles / csv, unit)
    (:temp, "temp", "°C"), (:salt, "salt", "PSU"), (:u, "u", "m/s"), (:v, "v", "m/s"), (:speed, "speed", "m/s"))
const sim_metrics = ["r", "E", "Ehat", "B"]
const vc_metrics  = ["absρ", "θ", "reρ", "absg"]
skill_path = joinpath(figure_path, "skill")
sim_rows, vc_rows = String[], String[]
SIM = Dict{Tuple{String,String},Dict{String,Matrix{Float64}}}()   # (dtag, var) => metric => (ref, model)
cols_of(lev) = [m for m in skill_order if haskey(lev, m)]

function skill_depth!(lev, d, dname, dtag)
    cols = cols_of(lev); refs = [r for r in skill_refs if r in cols]
    F = Dict(m => Dict(q => to_skill_time(lev[m].time, getproperty(lev[m], q)) for (q, _, _) in skill_vars) for m in cols)
    for (q, vname, unit) in skill_vars
        C = reduce((a, b) -> a .& b, [isfinite.(F[m][q]) for m in cols])   # x-time points valid in all models
        w = fill(1 / count(C), count(C))
        S = Dict(mt => fill(NaN, length(refs), length(cols)) for mt in sim_metrics)
        σo = Dict{String,Float64}()
        for (a, ref) in enumerate(refs), (b, m) in enumerate(cols)
            m == ref && continue
            s = similarity(F[m][q][C], F[ref][q][C], w)
            for mt in sim_metrics; S[mt][a, b] = getfield(s, Symbol(mt)); end
            σo[ref] = s.σr
            push!(sim_rows, join((dtag, vname, ref, m, count(C), round(s.r, digits = 4), round(s.E, sigdigits = 4),
                                  round(s.Ehat, digits = 4), round(s.B, sigdigits = 4), round(s.σm, sigdigits = 4),
                                  round(s.σr, sigdigits = 4)), ","))
        end
        SIM[(dtag, vname)] = S
        plot_sim_table(S, cols, refs, (; unit), sim_metrics, σo,
            "Similarity of the $vname Hovmöller at $dname (M1 – CPIES7, $tc h low-pass) to HYCOM and to GLORYS\n" *
            "x-time points along the transect, $(Dates.format(skill_t0, "mm/dd"))–$(Dates.format(skill_t1, "mm/dd")) " *
            "every $(Dates.value(skill_dt)) h, equal weights\nROMS H / G / HD: ROMS 2700m HYCOM / GLORYS parent / HYCOM detide",
            joinpath(skill_path, "hovskill_$(dtag)_$(vname).png"))
    end
    # vector correlation of u, v
    C = reduce((a, b) -> a .& b, [isfinite.(F[m][:u]) .& isfinite.(F[m][:v]) for m in cols])
    w = fill(1 / count(C), count(C))
    VC = Dict(mt => fill(NaN, length(refs), length(cols)) for mt in vc_metrics)
    for (a, ref) in enumerate(refs), (b, m) in enumerate(cols)
        m == ref && continue
        s = vector_corr(F[m][:u][C], F[m][:v][C], F[ref][:u][C], F[ref][:v][C], w)
        for mt in vc_metrics; VC[mt][a, b] = getfield(s, Symbol(mt)); end
        push!(vc_rows, join((dtag, ref, m, count(C), round(s.absρ, digits = 4), round(s.θ, digits = 2),
                             round(s.reρ, digits = 4), round(s.absg, digits = 4)), ","))
    end
    plot_vc_table(VC, cols, refs,
        "Complex (vector) correlation of the velocity Hovmöller at $dname (M1 – CPIES7, $tc h low-pass)\n" *
        "with HYCOM and with GLORYS, x-time points, equal weights",
        joinpath(skill_path, "hovskill_$(dtag)_vector_correlation.png"))
end

# one panel per metric, rows = reference, columns = model, the value in each cell (as model_comp_quantification.jl)
function cell_table!(fig, pos, M, cols, refs, title, cmap, crange; fmt, dark)
    ax = Axis(fig[pos...]; title = title, titlesize = 9, titlegap = 2, yreversed = true,
              xticks = (1:length(cols), [replace(short_of[k], " " => "\n") for k in cols]), xticklabelsize = 8,
              yticks = (1:length(refs), ["ref " * short_of[k] for k in refs]), yticklabelsize = 8)
    hm = heatmap!(ax, 1:length(cols), 1:length(refs), M'; colormap = cmap, colorrange = crange, nan_color = :grey90)
    for a in axes(M, 1), b in axes(M, 2)
        isnan(M[a, b]) && (text!(ax, b, a; text = "—", align = (:center, :center), fontsize = 8); continue)
        frac = (M[a, b] - crange[1]) / (crange[2] - crange[1])
        text!(ax, b, a; text = fmt(M[a, b]), align = (:center, :center), fontsize = 8, color = dark(frac) ? :white : :black)
    end
    return hm
end
function plot_sim_table(S, cols, refs, info, metrics, σo, title, fname)
    metric_title = Dict("r" => "pattern correlation r", "E" => "centred RMS diff. E′ ($(info.unit))",
                        "Ehat" => "normalised E′ (Ê)", "B" => "mean diff. B = model − ref ($(info.unit))")
    fig = Figure(; figkw(18, 4.2 * cld(length(metrics), 2) + 1.8)..., figure_padding = (4, 8, 4, 4))
    for (n, m) in enumerate(metrics)
        good = filter(!isnan, S[m])
        cmap, crange = m == "r"    ? (:viridis, (min(0.5, floor(minimum(good), digits = 1)), 1.0)) :
                       m == "Ehat" ? (Reverse(:viridis), (0.0, max(1.0, ceil(maximum(good), digits = 1)))) :
                       m == "E"    ? (Reverse(:viridis), (0.0, ceil(maximum(good), sigdigits = 2))) :
                                     (:balance, (-1, 1) .* ceil(maximum(abs.(good)), sigdigits = 2))
        r_, c_ = fldmod1(n, 2)
        hm = cell_table!(fig, (r_, 2c_ - 1), S[m], cols, refs, metric_title[m], cmap, crange;
            fmt = x -> string(round(x, sigdigits = m == "r" ? 3 : 2)),
            dark = f -> m == "B" ? abs(f - 0.5) > 0.3 : (m == "r" ? f < 0.5 : f > 0.5))
        Colorbar(fig[r_, 2c_], hm; width = 7)
    end
    Label(fig[0, :], title, fontsize = 9, tellwidth = false)
    fmt(x) = string(round(x, sigdigits = 3))
    σtxt = join(["ref $(short_of[ref]): σ_o = $(fmt(σo[ref])), √2 σ_o = $(fmt(sqrt(2) * σo[ref])), 2 σ_o = $(fmt(2σo[ref])) $(info.unit)"
                 for ref in refs if haskey(σo, ref)], "\n")
    Label(fig[cld(length(metrics), 2) + 1, :], σtxt * "\nσ_o: x-time std of the reference; E′ = √2 σ_o for an " *
          "uncorrelated field of the same σ, 2 σ_o for an anti-correlated one",
          fontsize = 8, halign = :left, justification = :left, tellwidth = false)
    rowgap!(fig.layout, 6); colgap!(fig.layout, 4)
    mkpath(dirname(fname)); figsave(fname, fig)
    println("saved ", fname)
end
function plot_vc_table(VC, cols, refs, title, fname)
    vc_title = Dict("absρ" => "|ρ|, rotation allowed", "θ" => "θ = arg ρ (°, model ccw from ref)",
                    "reρ" => "Re ρ = |ρ| cos θ, no rotation", "absg" => "|g|, amplitude ratio model / ref")
    fig = Figure(; figkw(18, 4.2 * 2 + 2.5)..., figure_padding = (4, 8, 4, 4))
    for (n, m) in enumerate(vc_metrics)
        good = filter(!isnan, VC[m])
        cmap, crange = m == "θ"    ? (:balance, (-1, 1) .* max(5.0, ceil(maximum(abs.(good))))) :
                       m == "absg" ? (:balance, (1 - max(0.2, maximum(abs.(good .- 1))), 1 + max(0.2, maximum(abs.(good .- 1))))) :
                                     (:viridis, (min(0.5, floor(minimum(good), digits = 1)), 1.0))
        r_, c_ = fldmod1(n, 2)
        hm = cell_table!(fig, (r_, 2c_ - 1), VC[m], cols, refs, vc_title[m], cmap, crange;
            fmt = x -> m == "θ" ? "$(round(x, digits = 1))°" : string(round(x, digits = 3)),
            dark = f -> m in ("θ", "absg") ? abs(f - 0.5) > 0.3 : f < 0.5)
        Colorbar(fig[r_, 2c_], hm; width = 7)
    end
    Label(fig[0, :], title, fontsize = 9, tellwidth = false)
    Label(fig[3, :], "w = u + iv, ρ = ⟨a b*⟩ / √(⟨|a|²⟩⟨|b|²⟩), a = model, b = reference, means not removed (Kundu 1976)\n" *
          "θ > 0: the model's flow is rotated counterclockwise from the reference's; g = ⟨a b*⟩ / ⟨|b|²⟩, arg g = θ",
          fontsize = 8, halign = :left, justification = :left, tellwidth = false)
    rowgap!(fig.layout, 6); colgap!(fig.layout, 4)
    mkpath(dirname(fname)); figsave(fname, fig)
    println("saved ", fname)
end

# summary: r and Ê of every model vs each reference, rows = variable at each depth
function plot_skill_summary(cols, refs, dtags, fname)
    rows = [(dt, v) for dt in dtags for (_, v, _) in skill_vars]
    rowlab = ["$v $(dt == "surf" ? "surf" : dt)" for (dt, v) in rows]
    fig = Figure(; figkw(18, 0.55 * length(rows) * 2 + 4)..., figure_padding = (4, 8, 4, 4))
    for (a, ref) in enumerate(refs), (c, (m, mtitle, cmap, crange)) in enumerate((
            ("r", "pattern correlation r", :viridis, (0.0, 1.0)), ("Ehat", "normalised E′ (Ê)", Reverse(:viridis), (0.0, 1.5))))
        M = [SIM[rw][m][a, b] for rw in rows, b in eachindex(cols)]
        ax = Axis(fig[a, 2c-1]; title = "$mtitle, ref $(short_of[ref])", titlesize = 9, titlegap = 2, yreversed = true,
                  xticks = (1:length(cols), [replace(short_of[k], " " => "\n") for k in cols]), xticklabelsize = 8,
                  yticks = (1:length(rows), c == 1 ? rowlab : fill("", length(rows))), yticklabelsize = 7)
        hm = heatmap!(ax, 1:length(cols), 1:length(rows), M'; colormap = cmap, colorrange = crange,
                      lowclip = :black, highclip = :black, nan_color = :grey90)
        for i in axes(M, 1), j in axes(M, 2)
            isnan(M[i, j]) && (text!(ax, j, i; text = "—", align = (:center, :center), fontsize = 6); continue)
            frac = clamp((M[i, j] - crange[1]) / (crange[2] - crange[1]), 0, 1)
            text!(ax, j, i; text = string(round(M[i, j], digits = 2)), align = (:center, :center), fontsize = 6,
                  color = (m == "r" ? frac < 0.5 : frac > 0.5) ? :white : :black)
        end
        hlines!(ax, [length(skill_vars) + 0.5, 2length(skill_vars) + 0.5]; color = :white, linewidth = 2)   # depths
        Colorbar(fig[a, 2c], hm; width = 7)
    end
    Label(fig[0, :], "Similarity of the Hovmöller fields along M1 – CPIES7 ($tc h low-pass) to HYCOM (top) and GLORYS (bottom)\n" *
          "x-time points, $(Dates.format(skill_t0, "mm/dd"))–$(Dates.format(skill_t1, "mm/dd")), equal weights",
          fontsize = 9, tellwidth = false)
    rowgap!(fig.layout, 6); colgap!(fig.layout, 4)
    mkpath(dirname(fname)); figsave(fname, fig)
    println("saved ", fname)
end

# ============================================================================================================
# Main: per depth, the Hovmöller figures and the skill
# ============================================================================================================
dtags = String[]
for d in hov_depths
    lev = Dict(m => load_level(f, d; insitu = m in insitu_models) for (m, f) in models)
    dname = d == 0 ? "surface" : "$(round(Int, d)) m"
    dtag  = d == 0 ? "surf" : "$(round(Int, d))m"
    push!(dtags, dtag)
    for (m, _) in models
        h = lev[m]
        println("depth $dname | $m: $(round(h.z_used, digits = 1)) m, $(length(h.time)) records ",
                "$(first(h.time)) to $(last(h.time))")
    end
    do_plot && for (q, long, cblabel, cmap, kind) in hov_vars
        fields = [getproperty(lev[m], q) for (m, _) in models]
        if kind == :dir
            clim, ticks = (0.0, 360.0), 0:90:360
        elseif q == :speed
            smax = speed_max[d]
            clim, ticks = (0.0, smax), 0:0.25:smax
        else
            clim, ticks = clim_5pct(fields; symmetric = kind == :sym, zero_min = kind == :zero)
            if kind == :sym && d > 0 && clim[2] < min_uv_clim
                clim, ticks = (-min_uv_clim, min_uv_clim), Makie.automatic
            end
        end
        plot_hovmoller(lev, q; clim = clim, ticks = ticks, colormap = cmap, cblabel = cblabel,
            title = "$long at $dname along $tr_title, $tc h low-pass", fname = "hov_$(dtag)_$(q)_lp$(tc)h.png")
    end
    do_skill && skill_depth!(lev, d, dname, dtag)
end
if do_skill
    cols = [m for m in skill_order if m in first.(models)]
    refs = [r for r in skill_refs if r in cols]
    for (name, header, rows) in (("hovskill_similarity.csv",
            "depth,var,reference,model,n_points,r,E_centred_rms,E_hat,B_model_minus_ref,sigma_model,sigma_ref", sim_rows),
            ("hovskill_vector_correlation.csv",
            "depth,reference,model,n_points,abs_rho,theta_deg_ccw,re_rho,abs_gain", vc_rows))
        fn = joinpath(skill_path, name)
        open(io -> (println(io, header); foreach(r -> println(io, r), rows)), fn, "w")
        println("saved ", fn)
    end
    plot_skill_summary(cols, refs, dtags, joinpath(skill_path, "hovskill_summary.png"))
end
isempty(missing_files) || println("skipped (no file): ", join(missing_files, ", "))
