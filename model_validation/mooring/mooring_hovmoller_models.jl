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
#   HOV_FIG=<folder> to save somewhere else.

using NCDatasets, CairoMakie, Dates, Statistics, DSP, Printf, GibbsSeaWater
CairoMakie.activate!()

const HOST = isdir("/expanse/lustre") ? "expanse" : "aurelia"
const P = HOST == "expanse" ?
    (func = "/home/hchen54/internalwave_julia/function/", ext = "/expanse/lustre/projects/uso102/hchen54/mooring_extract/",
     fig = "/expanse/lustre/projects/uso102/hchen54/figure/model_comp_hov",
     hycom = "/expanse/lustre/projects/uso102/hchen54/mooring_extract/HYCOM/",
     ncom = "/expanse/lustre/projects/uso102/hchen54/mooring_extract/NCOM2700/") :
    (func = "/home/hsinyi/Documents/Julia/function/", ext = "/home/hsinyi/roms_data/mooring_extract/",
     fig = "/home/hsinyi/figure/model_comp_hov",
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

for d in hov_depths
    lev = Dict(m => load_level(f, d; insitu = m in insitu_models) for (m, f) in models)
    dname = d == 0 ? "surface" : "$(round(Int, d)) m"
    dtag  = d == 0 ? "surf" : "$(round(Int, d))m"
    for (m, _) in models
        h = lev[m]
        println("depth $dname | $m: $(round(h.z_used, digits = 1)) m, $(length(h.time)) records ",
                "$(first(h.time)) to $(last(h.time))")
    end
    for (q, long, cblabel, cmap, kind) in hov_vars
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
end
isempty(missing_files) || println("skipped (no file): ", join(missing_files, ", "))
