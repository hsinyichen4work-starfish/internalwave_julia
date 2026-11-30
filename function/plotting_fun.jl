using CairoMakie, Dates, Printf, NCDatasets

# Your ROMS grid is curvilinear (lon_rho/lat_rho are full 2D fields, not
# separable 1D axes) — that's exactly why the old code used PyPlot's
# pcolormesh(lon, lat, data) instead of imshow/pcolor. Makie's own
# `heatmap` cannot take full 2D coordinate arrays (only 1D edges/centers,
# or a rectilinear x,y grid), so there is no direct pcolormesh drop-in.
#
# The documented workaround (see "2D Surface" in the Makie `surface` docs)
# is to (ab)use a flat `surface` plot: pass lon/lat as the x,y arguments,
# an all-zero array as z (so the surface is perfectly flat), and the real
# field through `color`. Viewed from directly overhead with perspective
# turned off, this reproduces what pcolormesh draws — including the true
# rotated quadrilateral cells — without needing any extra packages.
function topdown_axis3(pos; title = "", xlabel = "Longitude", ylabel = "Latitude", aspect = :data,
                        ylabeloffset = 40)
    return Axis3(pos;
        title = title, xlabel = xlabel, ylabel = ylabel,
        aspect = aspect,                 # :data is right when x/y share real units (e.g. lon/lat);
                                          # override for mismatched-unit axes (e.g. time vs depth)
        ylabeloffset = ylabeloffset,     # 40 is Makie's own default; bump it when tick labels are wide
                                          # enough to collide with the axis label (e.g. "-150", "-200")
        elevation = pi / 2,             # look straight down the z-axis
        azimuth = -pi / 2,
        perspectiveness = 0,            # orthographic, i.e. no perspective skew
        zticksvisible = false, zticklabelsvisible = false,
        zlabelvisible = false, zgridvisible = false, zspinesvisible = false)
end

# Plain 2D map axis — the default for lon/lat maps. Axis3 always puts the x
# and y decorations on the same corner (bottom+right or top+left), so it can't
# give the usual bottom+left layout; a 2D Axis does. plot_curvilinear!'s flat
# surface and Point3f scatter/text at z = 0 draw fine in it.
function topdown_axis(pos; title = "", xlabel = "Longitude", ylabel = "Latitude",
                      aspect = DataAspect(), kwargs...)
    ax = Axis(pos; title = title, xlabel = xlabel, ylabel = ylabel, aspect = aspect, kwargs...)
    tightlimits!(ax)   # no padding between the data and the axis frame
    return ax
end

function plot_curvilinear!(ax, x, y, data; contour_levels = nothing, contour_color = :black,
                            contour_linewidth = 1, kwargs...)
    hm = surface!(ax, x, y, zeros(size(data)); color = data, shading = NoShading, kwargs...)
    # contour! (unlike heatmap!) accepts full 2D x/y, so it can trace the
    # same curvilinear mesh directly — no need for the flat-surface trick
    if contour_levels !== nothing
        contour!(ax, x, y, data; levels = contour_levels, color = contour_color, linewidth = contour_linewidth)
    end
    return hm
end

# One panel of a curvilinear 2D field where the y-coordinate itself varies
# in 2D — e.g. ROMS z-levels, which shift with the tide via zeta, not a
# plain rectilinear heatmap. Combines topdown_axis3 + plot_curvilinear! +
# optional ylims! into a single call for the common case of a grid of such
# panels sharing one Colorbar (side views, time-vs-depth comparisons, etc.).
# Returns (ax, hm) — hm so the caller can wire up a shared Colorbar.
function curvilinear_panel!(fig_pos, x, y, data; colormap, colorrange, contour_levels = nothing,
                             contour_color = RGBf(0.6, 0.6, 0.6), title = "", xlabel = "", ylabel = "",
                             aspect = (3, 1, 1), ylabeloffset = 40, ylims = nothing)
    ax = topdown_axis3(fig_pos; title = title, xlabel = xlabel, ylabel = ylabel,
        aspect = aspect, ylabeloffset = ylabeloffset)
    hm = plot_curvilinear!(ax, x, y, data; colormap = colormap, colorrange = colorrange,
        contour_levels = contour_levels, contour_color = contour_color)
    ylims !== nothing && ylims!(ax, ylims...)
    return ax, hm
end

# Perimeter of a curvilinear grid (bottom row, right column, top row
# reversed, left column reversed) as one closed loop — for overlaying a
# child-grid outline on top of a parent-grid plot.
function grid_boundary(x::AbstractMatrix, y::AbstractMatrix)
    bx = vcat(x[:, 1], x[end, 2:end], reverse(x[1:end-1, end]), reverse(x[1, 1:end-1]))
    by = vcat(y[:, 1], y[end, 2:end], reverse(y[1:end-1, end]), reverse(y[1, 1:end-1]))
    return bx, by
end

# quiver arrows on top of a topdown_axis3 plot — arrows2d! is the current
# Makie quiver function (arrows! is deprecated). We flatten everything to
# vectors and add an explicit z=0 / w=0 so it plots flat inside the 3D axis.
#
# xlim/ylim (optional, e.g. from `extrema(lon_chd)`) restrict which arrows
# are kept, applied *after* downsampling by `skip` — useful when the field
# being plotted spans a much larger domain than the axis is zoomed to
# (xlims!/ylims!), since arrows outside the view can otherwise still poke
# in from just past the visible edge, and most of a full-grid `skip` budget
# would otherwise be spent on arrows the zoom never shows.
function quiver_curvilinear!(ax, x, y, u, v; skip = 1, lengthscale = 1.0,
                              xlim = nothing, ylim = nothing, kwargs...)
    xs = vec(x[1:skip:end, 1:skip:end])
    ys = vec(y[1:skip:end, 1:skip:end])
    us = vec(u[1:skip:end, 1:skip:end])
    vs = vec(v[1:skip:end, 1:skip:end])

    keep = .!isnan.(us) .& .!isnan.(vs)
    xlim !== nothing && (keep .&= xlim[1] .<= xs .<= xlim[2])
    ylim !== nothing && (keep .&= ylim[1] .<= ys .<= ylim[2])
    xs, ys, us, vs = xs[keep], ys[keep], us[keep], vs[keep]

    zs = zeros(length(xs))
    ws = zeros(length(xs))
    return arrows2d!(ax, xs, ys, zs, us, vs, ws; lengthscale = lengthscale, kwargs...)
end

# Regular lon/lat map grid for a rotated ROMS grid, for plots that need x and y vectors (heatmap!, regular contour!).
# The (xi, eta) of each map point come from Newton iterations on the grid's lon/lat, from an affine first guess.
#   mg = map_grid(lon, lat; dll = 0.01)            # lon, lat: 2-D rho-point arrays
#   heatmap!(ax, mg.lonv, mg.latv, mg.rg(X))       # rg: ROMS field X -> map grid, bilinear; NaN outside the grid
# Returns (; lonv, latv, rg, inside). Allocates a lot: on a login node run julia with --heap-size-hint=3G.
function map_grid(lon, lat; dll = 0.01)
    NX, NY = size(lon)
    lonv = (floor(minimum(lon) / dll) * dll):dll:(ceil(maximum(lon) / dll) * dll)
    latv = (floor(minimum(lat) / dll) * dll):dll:(ceil(maximum(lat) / dll) * dll)
    function bil(X, fi, fj)
        i0 = clamp(floor(Int, fi), 1, NX - 1); j0 = clamp(floor(Int, fj), 1, NY - 1); wx = fi - i0; wy = fj - j0
        return (1 - wx) * (1 - wy) * X[i0, j0] + wx * (1 - wy) * X[i0 + 1, j0] + (1 - wx) * wy * X[i0, j0 + 1] + wx * wy * X[i0 + 1, j0 + 1]
    end
    X = hcat(ones(NX * NY), vec(repeat(1:NX, 1, NY)), vec(repeat((1:NY)', NX, 1)))
    cl = X \ vec(lon); ct = X \ vec(lat)                                 # affine first guess
    Jinv = inv([cl[2] cl[3]; ct[2] ct[3]])
    FI = zeros(length(lonv), length(latv)); FJ = similar(FI)
    Threads.@threads for jl in eachindex(latv)
        for il in eachindex(lonv)
            fi, fj = Jinv * [lonv[il] - cl[1], latv[jl] - ct[1]]
            for _ in 1:4
                fi = clamp(fi, 1, NX); fj = clamp(fj, 1, NY)
                i0 = clamp(floor(Int, fi), 1, NX - 1); j0 = clamp(floor(Int, fj), 1, NY - 1)
                Jl = [lon[i0+1, j0]-lon[i0, j0] lon[i0, j0+1]-lon[i0, j0]; lat[i0+1, j0]-lat[i0, j0] lat[i0, j0+1]-lat[i0, j0]]
                d = Jl \ [lonv[il] - bil(lon, fi, fj), latv[jl] - bil(lat, fi, fj)]
                fi += d[1]; fj += d[2]
            end
            FI[il, jl] = fi; FJ[il, jl] = fj
        end
    end
    inside = (1 .<= FI .<= NX) .& (1 .<= FJ .<= NY)
    rg(X) = [inside[p] ? bil(X, FI[p], FJ[p]) : NaN for p in CartesianIndices(FI)]
    return (; lonv, latv, rg, inside)
end

# Outline of a block of a rotated grid, as (x, y) for lines!: lines!(ax, grid_edge(lon, lat)...; color = :gray30)
function grid_edge(lon, lat; i = axes(lon, 1), j = axes(lon, 2))
    side(A) = vcat(A[i, j[1]], A[i[end], j], A[reverse(i), j[end]], A[i[1], reverse(j)])
    return side(lon), side(lat)
end

# Tick formats for lon in 0..360 west of Greenwich and lat: Axis(...; xtickformat = lonfmt, ytickformat = latfmt)
lonfmt(vs) = [@sprintf("%.0f°W", 360 - v) for v in vs]
latfmt(vs) = [v < 0 ? @sprintf("%.0f°S", -v) : (v == 0 ? "0°" : @sprintf("%.0f°N", v)) for v in vs]

# ---- Sponge layer outline --------------------------------------------------
# Runs compiled with SPONGE_WRITE (ucla-roms src, 2026-11-24) write `sponge_wrt`
# (the viscosity the sponge adds, v_sponge * ramp; > 0 inside the sponge) into the
# random output roms_rnd.*.nc. load_sponge finds it for a run; sponge_edge! draws
# the inner edge of the sponge as a dotted line. Runs without such a file (all runs
# before design_1124_hycom_detide_2700) give `nothing` and nothing is drawn, so the
# call can sit in every map script.
const _SPONGE_CACHE = Dict{String, Any}()

"""
    load_sponge(run_dir) -> Matrix{Float64} (xi_rho, eta_rho) or nothing

`sponge_wrt` of the run in `run_dir` (the ROMS output folder, or its after_joint/), read from the first
joined `roms_rnd.<date>.nc` in `run_dir/after_joint` (or `run_dir` itself) that has
it. Cached per run, so calling it for every frame of a movie is free.
"""
function load_sponge(run_dir::AbstractString)
    # accept the run folder or its after_joint/ (with or without a trailing /)
    run_dir = rstrip(run_dir, '/')
    basename(run_dir) == "after_joint" && (run_dir = dirname(run_dir))
    get!(_SPONGE_CACHE, run_dir) do
        for d in (joinpath(run_dir, "after_joint"), run_dir)
            isdir(d) || continue
            # joined files only: roms_rnd.<date>.nc (tiles are roms_rnd.<date>.<rank>.nc)
            for f in sort(filter(f -> occursin(r"^roms_rnd\.\d+\.nc$", f), readdir(d)))
                sp = NCDataset(joinpath(d, f)) do ds
                    haskey(ds, "sponge_wrt") ? Float64.(coalesce.(ds["sponge_wrt"][:, :, 1], 0.0)) : nothing
                end
                sp === nothing || return sp
            end
        end
        return nothing
    end
end
load_sponge(::Nothing) = nothing

"""
    sponge_edge!(ax, run_dir, lon, lat; mask = nothing, color = :red, linestyle = :dot, linewidth = 1.2)

Dotted line along the inner edge of the sponge layer of the run in `run_dir`, on a map
axis (topdown_axis or topdown_axis3). Does nothing if the run has no `sponge_wrt`.

`lon`, `lat`: the rho-point coordinates of the model grid as the script has them
(any lon convention). Pass the FULL grid even when the panel shows a sub-region:
the line does not change the axis limits, the axis clips it. Grids trimmed at the
far end (`lon_rho[1:nx, 1:ny]`, as the DFF scripts do) work too.
`mask`: mask_rho (same shape as `lon`) to leave the line off land.
"""
function sponge_edge!(ax, run_dir, lon, lat; mask = nothing, color = :red, linestyle = :dot,
                      linewidth = 1.2, kwargs...)
    sp = load_sponge(run_dir)
    sp === nothing && return nothing
    nx, ny = size(lon)
    if nx > size(sp, 1) || ny > size(sp, 2)
        @warn "sponge_edge!: grid $(size(lon)) is larger than sponge_wrt $(size(sp)) of $run_dir - not drawn"
        return nothing
    end
    s = sp[1:nx, 1:ny]
    any(>(0), s) || return nothing
    level = 0.5 * minimum(s[s .> 0])        # between the innermost sponge point and the interior
    mask === nothing || (s = ifelse.(mask .== 0, NaN, s))
    p = contour!(ax, lon, lat, s; levels = [level], color = color, linestyle = linestyle,
                 linewidth = linewidth, xautolimits = false, yautolimits = false, kwargs...)
    translate!(p, 0, 0, 1)                  # above plot_curvilinear!'s flat surface (z = 0)
    return p
end
