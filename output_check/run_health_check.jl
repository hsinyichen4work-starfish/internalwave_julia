#= run_health_check.jl  (step 0 of ~/model_first_check.txt)

Quick check that a ROMS run finished and stayed healthy, before any analysis. Light enough for the login node.
  1. ROMS log (~/myrun/<run>/jobout.*): "MAIN: DONE", blow-up / NaN messages, KE and CFL from the step lines
  2. output files in <run>/after_joint: first / last time stamp and gaps of roms_his / roms_avg / station files
  3. daily averages (roms_avg): interior (100 km sponge removed) area mean of zeta, SST, SSS, bottom T, hbls,
     max surface speed and the number of NaNs: drift or a jump shows up here
Output: /expanse/lustre/projects/uso102/hchen54/figure/<run>/check/health_check.png and health_check.txt

Run:  HC_RUN=design_1124_hycom_detide_2700 julia --project=. --heap-size-hint=3G output_check/run_health_check.jl
      HC_LOG=<file>    a different ROMS log (default: the newest ~/myrun/<run>/jobout.*)
      HC_GRID=<file>   grid (default: the 2700 m 1104 grid)
=#
using NCDatasets, CairoMakie, Dates, Printf, Statistics
include("/home/hchen54/internalwave_julia/function/fig_setup.jl")   # figkw, figsave

const RUN  = get(ENV, "HC_RUN", "")
isempty(RUN) && error("set HC_RUN=<run folder>, e.g. HC_RUN=design_1124_hycom_detide_2700")
const PROJ = "/expanse/lustre/projects/uso102/hchen54/"
const DATA = PROJ * RUN * "/after_joint/"
const RUND = expanduser("~/myrun/" * RUN * "/")
const GRID = get(ENV, "HC_GRID", PROJ * "new_design_fix/roms_grd_2700m_1104.nc")
const OUT  = PROJ * "figure/" * RUN * "/check/"
const T_REF = DateTime(1994, 1, 1)
const EDGE = 37                                           # sponge points removed (100 km)
isdir(DATA) || error("no $DATA")
mkpath(OUT)
io = IOBuffer()
say(s...) = (println(s...); println(io, s...))
flag(ok, s) = say(ok ? "  ok    " : "  CHECK ", s)
say("health check of $RUN   ($(Dates.format(now(), "yyyy-mm-dd HH:MM")))")

## --- 1. ROMS log
logf = let l = filter(f -> startswith(f, "jobout."), isdir(RUND) ? readdir(RUND) : String[])
    get(ENV, "HC_LOG", isempty(l) ? "" : RUND * l[argmax([mtime(RUND * f) for f in l])])
end
say("\n1. ROMS log: ", isempty(logf) ? "none found in $RUND (set HC_LOG)" : logf)
steps = zeros(0, 5)                                       # time [days], KE, barotropic KE, max adv CFL, max vert CFL
if !isempty(logf)
    lines = readlines(logf)
    flag(any(occursin("MAIN: DONE", l) for l in lines), "finished (MAIN: DONE)")
    bad = filter(l -> occursin(r"blow|nan\b|infinity|segmentation|abort"i, l), lines)
    flag(isempty(bad), "no blow-up / NaN / abort messages" * (isempty(bad) ? "" : ": $(length(bad)), first: $(strip(bad[1]))"))
    rows = Vector{Float64}[]
    for l in lines                                        # "  STEP  time[DAYS] KINETIC_ENRG BAROTR_KE MAX_ADV_CFL MAX_VERT_CFL i j k"
        w = split(l); length(w) == 9 || continue
        v = tryparse.(Float64, replace.(w[2:6], r"(\d)([+-]\d+)$" => s"\1e\2"))   # 1.017-02 -> 1.017e-02
        all(!isnothing, v) && tryparse(Int, w[1]) !== nothing && push!(rows, Float64.(v))
    end
    if !isempty(rows)
        steps = reduce(vcat, permutedims.(rows))
        d = steps[:, 1]
        say(@sprintf("  %d step lines, model day %.2f .. %.2f (%s .. %s)", size(steps, 1), d[1], d[end],
                     Date(T_REF + Millisecond(round(Int, d[1] * 86400e3))), Date(T_REF + Millisecond(round(Int, d[end] * 86400e3)))))
        flag(all(isfinite, steps), "KE and CFL finite")
        # the UCLA ROMS MAX_*_CFL is a sum of in / out fluxes, so > 1 is normal (design_1113: 3.2 at the start, 2-3 later);
        # look for a run-away: a max far above the run's own 99th percentile, or above 5
        for (c, nm) in ((4, "horizontal advective"), (5, "vertical"))
            x = steps[:, c]; p = quantile(x, 0.99); m = maximum(x)
            flag(m < 5 && m < 1.5p, @sprintf("max %s CFL %.2f (model day %.2f), 99th percentile %.2f", nm, m, steps[argmax(x), 1] - steps[1, 1], p))
        end
        ke = steps[:, 2]; q = max(1, size(steps, 1) ÷ 10)
        say(@sprintf("  KE: start %.3e, max %.3e, end %.3e (last 10%% / first 10%% = %.2f)", ke[1], maximum(ke), ke[end],
                     mean(ke[end-q+1:end]) / mean(ke[1:q])))
    end
end

## --- 2. output files
say("\n2. files in $DATA")
stamp(f) = DateTime(split(f, '.')[2], dateformat"yyyymmddHHMMSS")
files = filter(f -> endswith(f, ".nc") && count(==('.'), f) == 2, readdir(DATA))   # joined files only (no .00. tiles)
for kind in ("roms_his", "roms_avg", "M1")
    fk = sort(filter(f -> startswith(f, kind * "."), files))
    isempty(fk) && (say("  CHECK no $kind files"); continue)
    t = stamp.(fk); dt = unique(diff(t))
    flag(length(dt) <= 1, @sprintf("%-8s %4d files, %s .. %s, spacing %s", kind, length(fk), t[1], t[end],
                                   join(string.(Dates.canonicalize.(dt)), " / ")))
end

## --- 3. daily averages, interior
say("\n3. daily averages (roms_avg), interior $(EDGE) points from the edges removed, ocean points")
msk, area = NCDataset(GRID) do g
    Bool.(g["mask_rho"][:, :] .== 1), 1 ./ (g["pm"][:, :] .* g["pn"][:, :])
end
nx, ny = size(msk); inner = falses(nx, ny); inner[EDGE+1:nx-EDGE, EDGE+1:ny-EDGE] .= true
M = msk .& inner; w = area[M] ./ sum(area[M])
amean(x) = sum(Float64.(x[M]) .* w)
tser = DateTime[]; cols = Dict(k => Float64[] for k in ("zeta", "SST", "SSS", "Tbot", "hbls", "umax", "nan"))
for f in sort(filter(f -> startswith(f, "roms_avg."), files))
    NCDataset(DATA * f) do ds
        nz = ds.dim["s_rho"]
        for r in 1:ds.dim["time"]
            push!(tser, T_REF + Second(round(Int, ds["ocean_time"][r])))
            z = ds["zeta"][:, :, r]; ts = ds["temp"][:, :, nz, r]; ss = ds["salt"][:, :, nz, r]; tb = ds["temp"][:, :, 1, r]
            us = ds["u"][:, :, nz, r]; vs = ds["v"][:, :, nz, r]
            sp = zeros(nx, ny)                            # surface speed at rho points (interior only)
            sp[2:end-1, 2:end-1] .= hypot.(0.5 .* (us[1:end-1, 2:end-1] .+ us[2:end, 2:end-1]), 0.5 .* (vs[2:end-1, 1:end-1] .+ vs[2:end-1, 2:end]))
            push!(cols["zeta"], amean(z)); push!(cols["SST"], amean(ts)); push!(cols["SSS"], amean(ss)); push!(cols["Tbot"], amean(tb))
            push!(cols["hbls"], haskey(ds, "hbls") ? amean(ds["hbls"][:, :, r]) : NaN)
            push!(cols["umax"], maximum(sp[M]))
            push!(cols["nan"], count(x -> !isfinite(x), z[M]) + count(x -> !isfinite(x), ts[M]))
        end
    end
    GC.gc()
end
o = sortperm(tser); tser = tser[o]; for k in keys(cols); cols[k] = cols[k][o]; end
say(@sprintf("  %d daily records, %s .. %s", length(tser), Date(tser[1]), Date(tser[end])))
flag(sum(cols["nan"]) == 0, "no NaN in zeta / SST (interior ocean)")
dz = cols["zeta"][end] - cols["zeta"][1]
flag(abs(dz) < 0.1, @sprintf("mean zeta %+.3f -> %+.3f m (change %+.3f m)", cols["zeta"][1], cols["zeta"][end], dz))
for (k, u, lim) in (("SST", "°C", 2.0), ("SSS", "psu", 1.0), ("Tbot", "°C", 0.2))
    c = cols[k]; flag(abs(c[end] - c[1]) < lim, @sprintf("%-4s %.3f -> %.3f %s (change %+.3f)", k, c[1], c[end], u, c[end] - c[1]))
end
flag(maximum(cols["umax"]) < 3.0, @sprintf("max daily-mean surface speed %.2f m/s (%s)", maximum(cols["umax"]), Date(tser[argmax(cols["umax"])])))
say("\n  ok: within the rough limit;  CHECK: look at it (limits: CFL max < 5 and < 1.5 x its 99th percentile, |Δzeta| < 0.1 m, |ΔSST| < 2, |ΔSSS| < 1, |ΔTbot| < 0.2,")
say("  max speed < 3 m/s; seasonal SST / SSS changes can exceed the limits without anything being wrong)")
write(OUT * "health_check.txt", String(take!(io))); println("wrote ", OUT * "health_check.txt")

## --- figure
fig = Figure(; figkw(18, 20)...)
dayx(t) = Dates.value(t - DateTime(2022, 1, 1)) / 86400e3 + 1   # day of year 2022
xl = "day of 2022"
panels = [("mean zeta [m]", cols["zeta"]), ("mean SST [°C]", cols["SST"]), ("mean SSS [psu]", cols["SSS"]),
          ("mean bottom T [°C]", cols["Tbot"]), ("mean hbls [m]", cols["hbls"]), ("max surface speed [m/s]", cols["umax"])]
for (i, (lab, y)) in enumerate(panels)
    ax = Axis(fig[(i - 1) ÷ 2 + 1, (i - 1) % 2 + 1]; ylabel = lab, xlabel = i > 4 ? xl : "", titlesize = 9)
    lines!(ax, dayx.(tser), y; color = :black)
end
if size(steps, 1) > 0
    t0 = Dates.value(DateTime(2022, 1, 1) - T_REF) / 86400e3 - 1
    ax = Axis(fig[4, 1]; ylabel = "KE (log)", xlabel = xl, yscale = log10)
    lines!(ax, steps[:, 1] .- t0, max.(steps[:, 2], 1e-12); color = :black, label = "KE"); lines!(ax, steps[:, 1] .- t0, max.(steps[:, 3], 1e-12); color = :steelblue, label = "barotropic KE")
    axislegend(ax; position = :rb, labelsize = 8, framevisible = false)
    ax = Axis(fig[4, 2]; ylabel = "max CFL", xlabel = xl)
    lines!(ax, steps[:, 1] .- t0, steps[:, 4]; color = :black, label = "horizontal adv."); lines!(ax, steps[:, 1] .- t0, steps[:, 5]; color = :orange, label = "vertical")
    axislegend(ax; position = :rt, labelsize = 8, framevisible = false)
end
Label(fig[0, 1:2], "$RUN: daily-mean interior averages (top) and the ROMS log (bottom)"; fontsize = 10, tellwidth = false)
figsave(OUT * "health_check.png", fig); println("wrote ", OUT * "health_check.png")
