#= m2_it_ssh_swot.jl
Hsin-Yi Chen, USM DMS
M2 internal-tide SSH of the models (DFF/m2_it_ssh.jl: <SRC>_it_ssh_M2.nc, Z = A exp(-iG) per mode and summed, Greenwich
phase, cm) against SWOT L3 v3.0 and the HRET v26.4 atlas, on the 0.05 deg grid of the SWOT / HRET cutouts
(A. ...'s AMZ_M2_cutout, copied to roms_data/swot_amz_m2/; same phase convention h = f A cos(V + u - g)).

1. model -> 0.05 deg grid: mean of the model points in each cell (models finer than the cell: ROMS, NCOM, HYCOM);
   coarser models (GLORYS) bilinear (KD-tree + local Jacobian, as model_comp_quantification.jl)
2. model high-pass for every sigma in ITS_HP (km): HP(Z) = Z - G_sigma * Z, Gaussian, masked (normalised) convolution
   on the 0.05 deg grid; sigma = 0: no filter. SWOT had HP_sigma on its swaths and HRET22 added back, so its long waves
   are HRET's: sigma = 0 is the like-for-like comparison of the full model field; sigma = 40 shows the short-scale part.
3. record-length correction (Buijsman et al. 2020): amplitude * sqrt(lambda(tau)), lambda linear in log(tau) per cell;
   models tau = span of the fit (~3.2 months), SWOT lambda_SWOT (38.88 months), noise variance FL * lambda_SWOT;
   HRET none. ITS_LAMBDA=0: off.
4. common area (the same for every model and reference): SWOT finite with NS >= NSMIN passes, depth (GEBCO) >= ITS_HMIN,
   HRET finite, every model finite, and inside the ROMS 2700 m grid with ITS_EDGE km removed along its edges (sponge)
5. statistics over it, weights cos(lat), a = model, b = reference (SWOT or HRET), sums over the cells, <|Z|^2>/2 = variance:
     rms_diff = sqrt(<|a - b|^2> / 2)  [cm]           RMS of the time series difference
     SS  = 1 - <|a - b|^2> / <|b|^2>                   variance of b explained by a
     SSn = 1 - (<|a - b|^2> - <FL>) / (<|b|^2> - <FL>) SS with the SWOT formal noise variance FL removed (SWOT only)
     |rho|, theta = complex correlation <a b*> / sqrt(<|a|^2><|b|^2>) and its phase (deg, > 0: a leads b)
     ratio = sqrt(<|a|^2> / <|b|^2>)                   rms amplitude ratio
   plus HRET vs SWOT (how much of SWOT the atlas explains), and the variance share of every model mode.

Output in DIRS[1]:
  m2_it_ssh_swot_<SWOT>.txt / .csv     table
  m2_it_ssh_swot_<SWOT>.nc            every field on the 0.05 deg grid (Re, Im), the common mask
  m2_it_ssh_swot_maps_<SWOT>[_hp<s>].png   amplitude and Re Z: SWOT, HRET, the models (common area outlined)
  m2_it_ssh_swot_skill_<SWOT>.png     SS, SSn, |rho| and the amplitude ratio per model

Settings: ITS_SRC models (default as m2_it_ssh.jl; GLORYS left out, it has no tides), ITS_SWOT version (s40_DUACS_kept, s40_DUACS_removed, s80_DUACS_kept,
  s80_DUACS_removed; default s40_DUACS_kept), ITS_HP model high-pass sigmas in km (default "0,40"), ITS_HMIN (200 m),
  ITS_NSMIN (60), ITS_EDGE (100 km), ITS_LAMBDA (1), ITS_OBS (folder of the cutouts)
Usage: julia --project=. DFF/m2_it_ssh_swot.jl         (after m2_it_ssh.jl; on expanse it also reads aurelia's files)
=#

using NCDatasets, Printf, Statistics, Dates, NearestNeighbors

const HOSTX = isdir("/expanse/lustre") ? "expanse" : "aurelia"
const FUNC = HOSTX == "expanse" ? "/home/hchen54/internalwave_julia/function/" : "/home/hsinyi/Documents/Julia/function/"
const DIRS = HOSTX == "expanse" ? ["/expanse/lustre/projects/uso102/hchen54/figure/m2_modes_models/", "/home/hchen54/aurelia/roms_data/m2_modes_models/"] :
                                  ["/home/hsinyi/roms_data/m2_modes_models/"]
const OUTP = DIRS[1]
const OBS  = get(ENV, "ITS_OBS", HOSTX == "expanse" ? "/home/hchen54/aurelia/roms_data/swot_amz_m2/" : "/home/hsinyi/roms_data/swot_amz_m2/")
const GRID = HOSTX == "expanse" ? "/expanse/lustre/projects/uso102/hchen54/new_design_fix/roms_grd_2700m_1104.nc" :
                                  "/home/hsinyi/roms_data/new_design_fix/roms_grd_2700m_1104.nc"
include(FUNC * "fig_setup.jl"); include(FUNC * "plotting_fun.jl")

const SRCS   = split(get(ENV, "ITS_SRC", "ROMS_HYCOMparent,ROMS_HYCOMdetide,ROMS_GLORYSparent,HYCOM,NCOM2700,NCOM018"), ",")   # GLORYS: no tides
const SWOTV  = get(ENV, "ITS_SWOT", "s40_DUACS_kept")
const SIGMAS = parse.(Float64, split(get(ENV, "ITS_HP", "0,40"), ","))
const HMIN   = parse(Float64, get(ENV, "ITS_HMIN", "200"))
const NSMIN  = parse(Int, get(ENV, "ITS_NSMIN", "60"))
const EDGE   = parse(Float64, get(ENV, "ITS_EDGE", "100"))
const LAMBDA = get(ENV, "ITS_LAMBDA", "1") == "1"
const HOURS_PER_MONTH = 365.25 * 24 / 12
lon180(x) = x > 180 ? x - 360 : x
nanf(A) = Float64.(nomissing(A, NaN))
cplx(A, G) = A .* cis.(-deg2rad.(G))                    # Z = A exp(-iG)

## --- 1. references on the 0.05 deg grid (Julia order: (lon, lat))
const O = NCDataset(OBS * "SWOT_L3_M2_IT_AMZ_cutout.nc") do ds
    (lon = Float64.(ds["lon"][:]), lat = Float64.(ds["lat"][:]), Z = cplx(nanf(ds["amp_$SWOTV"][:, :]), nanf(ds["pha_$SWOTV"][:, :])),
     FL = nanf(ds["noise_$SWOTV"][:, :]), NS = Int.(nomissing(ds["NS"][:, :], 0)), depth = nanf(ds["depth"][:, :]),
     source = ds.attrib["source"])
end
const ZH = NCDataset(OBS * "HRET26.4_M2_AMZ_cutout.nc") do ds
    ds["lon"][:] == O.lon && ds["lat"][:] == O.lat || error("HRET: other grid than SWOT")
    cplx(nanf(ds["amp"][:, :]), nanf(ds["pha"][:, :]))
end
const LAM = NCDataset(OBS * "M2_duration_correction_lambda_AMZ_cutout.nc") do ds
    ds["lon"][:] == O.lon && ds["lat"][:] == O.lat || error("lambda: other grid than SWOT")
    (dur = Float64.(ds["duration"][:]), L = nanf(ds["lambda"][:, :, :]), swot = nanf(ds["lambda_SWOT"][:, :]))
end
const NLON, NLAT = length(O.lon), length(O.lat)
const DL = (O.lon[end] - O.lon[1]) / (NLON - 1)
const TLON = [O.lon[i] for i in 1:NLON, j in 1:NLAT]; const TLAT = [O.lat[j] for i in 1:NLON, j in 1:NLAT]

# lambda at a record of tau months, per cell, linear in log(tau) (clamped to the tabulated durations)
function lambda_at(tau)
    t = clamp(tau, LAM.dur[1], LAM.dur[end]); k = min(searchsortedlast(LAM.dur, t), length(LAM.dur) - 1)
    w = (log(t) - log(LAM.dur[k])) / (log(LAM.dur[k + 1]) - log(LAM.dur[k]))
    return (1 - w) .* LAM.L[:, :, k] .+ w .* LAM.L[:, :, k + 1]
end
const ZS  = LAMBDA ? O.Z .* sqrt.(LAM.swot) : O.Z            # SWOT at equilibrium (72 months)
const FLS = LAMBDA ? O.FL .* LAM.swot : O.FL

## --- model -> 0.05 deg grid
# bilinear weights (as model_comp_quantification.jl): nearest source point, fractional index from the local Jacobian
function interp_weights(slon, slat, tlon, tlat)
    nx, ny = size(slon); c0 = cosd(mean(tlat))
    tree = KDTree(vcat(vec(slon)' .* c0, vec(slat)')); CI = CartesianIndices(slon)
    I0 = zeros(Int, size(tlon)); J0 = zeros(Int, size(tlon)); P = zeros(size(tlon)); Q = zeros(size(tlon))
    for n in eachindex(tlon)
        k, _ = nn(tree, [tlon[n] * c0, tlat[n]]); i, j = Tuple(CI[k]); ip, jp = min(i, nx - 1), min(j, ny - 1)
        A = [slon[ip+1, j] - slon[ip, j]  slon[i, jp+1] - slon[i, jp]; slat[ip+1, j] - slat[ip, j]  slat[i, jp+1] - slat[i, jp]]
        d = A \ [tlon[n] - slon[i, j], tlat[n] - slat[i, j]]; fi, fj = i + d[1], j + d[2]
        (1 <= fi <= nx && 1 <= fj <= ny) || continue
        i0, j0 = min(floor(Int, fi), nx - 1), min(floor(Int, fj), ny - 1)
        I0[n], J0[n], P[n], Q[n] = i0, j0, fi - i0, fj - j0
    end
    return (; i = I0, j = J0, p = P, q = Q)
end
function apply_weights(W, F)
    out = fill(NaN + 0im, size(W.i))
    for n in eachindex(out)
        i, j = W.i[n], W.j[n]; i == 0 && continue; p, q = W.p[n], W.q[n]
        s = 0.0im; ws = 0.0
        for (v, w) in ((F[i, j], (1-p)*(1-q)), (F[i+1, j], p*(1-q)), (F[i, j+1], (1-p)*q), (F[i+1, j+1], p*q))
            isnan(v) && continue; s += w * v; ws += w
        end
        ws > 0 && (out[n] = s / ws)
    end
    return out
end
# mean of the points in each 0.05 deg cell (NaN where none); ok = points used
function box_mean(lon, lat, F, ok)
    S = zeros(ComplexF64, NLON, NLAT); N = zeros(Int, NLON, NLAT)
    for p in findall(ok)
        i = round(Int, (lon[p] - O.lon[1]) / DL) + 1; j = round(Int, (lat[p] - O.lat[1]) / DL) + 1
        (1 <= i <= NLON && 1 <= j <= NLAT) || continue
        S[i, j] += F[p]; N[i, j] += 1
    end
    return ifelse.(N .> 0, S ./ max.(N, 1), NaN + 0im)
end
function grid_km(lon, lat, ok)                          # median spacing of the model grid along its first index
    d = [111.2 * hypot((lon[i+1, j] - lon[i, j]) * cosd(lat[i, j]), lat[i+1, j] - lat[i, j])
         for i in 1:size(lon, 1)-1, j in 1:size(lon, 2) if ok[i, j] && ok[i+1, j]]
    return median(d)
end

function read_model(s)
    f = nothing
    for d in DIRS; isfile(d * "$(s)_it_ssh_M2.nc") && (f = d * "$(s)_it_ssh_M2.nc"; break); end
    f === nothing && (println("no $(s)_it_ssh_M2.nc (run DFF/m2_it_ssh.jl), skipped"); return nothing)
    NCDataset(f) do ds
        lon = lon180.(Float64.(ds["lon"][:, :])); lat = Float64.(ds["lat"][:, :])
        Zm = complex.(nanf(ds["Z_re"][:, :, :]), nanf(ds["Z_im"][:, :, :])); nm = size(Zm, 3)
        ok = (ds["used"][:, :] .== 1) .& isfinite.(real.(dropdims(sum(Zm; dims = 3); dims = 3)))
        km = grid_km(lon, lat, ok); cell = 111.2 * DL * cosd(mean(O.lat))
        W = km > cell ? interp_weights(lon, lat, TLON, TLAT) : nothing
        regrid(F) = W === nothing ? box_mean(lon, lat, F, ok) : apply_weights(W, ifelse.(ok, F, NaN + 0im))
        Zg = cat([regrid(Zm[:, :, n]) for n in 1:nm]...; dims = 3)
        tau = ds.attrib["span_hours"] / HOURS_PER_MONTH
        @printf("%s: grid %.1f km -> %s; record %.2f months\n", s, km, W === nothing ? "cell means" : "bilinear", tau)
        (; src = s, label = split(ds.attrib["title"], ": ")[end], Zn = Zg, Z = dropdims(sum(Zg; dims = 3); dims = 3), nm, tau,
           lam = LAMBDA ? lambda_at(tau) : ones(NLON, NLAT))
    end
end

## --- 2. masked Gaussian high-pass on the 0.05 deg grid
const DXKM = 111.32 * DL * cosd(mean(O.lat)); const DYKM = 110.57 * DL
function conv1(A, k, dim)
    h = (length(k) - 1) ÷ 2; out = zeros(eltype(A), size(A)); n = size(A, dim)
    for j in axes(A, 3 - dim), i in 1:n
        s = zero(eltype(A))
        for t in -h:h
            ii = i + t; 1 <= ii <= n || continue
            s += k[t + h + 1] * (dim == 1 ? A[ii, j] : A[j, ii])
        end
        dim == 1 ? (out[i, j] = s) : (out[j, i] = s)
    end
    return out
end
function highpass(Z, σ)
    σ == 0 && return Z
    M = isfinite.(real.(Z))
    kern(s) = (h = ceil(Int, 3s); exp.(-((-h:h) .^ 2) ./ (2s^2)))
    sm(A) = conv1(conv1(A, kern(σ / DXKM), 1), kern(σ / DYKM), 2)
    LP = sm(ifelse.(M, Z, 0.0im)) ./ sm(Float64.(M))
    return ifelse.(M, Z .- LP, NaN + 0im)
end

## --- 3. models, filtered and corrected
MODELS = filter(!isnothing, [read_model(String(s)) for s in SRCS])
isempty(MODELS) && error("no model with an <SRC>_it_ssh_M2.nc")
ZM = Dict((m.src, σ) => highpass(m.Z, σ) .* sqrt.(m.lam) for m in MODELS, σ in SIGMAS)
ZMn = Dict((m.src, σ, n) => highpass(m.Zn[:, :, n], σ) .* sqrt.(m.lam) for m in MODELS, σ in SIGMAS for n in 1:m.nm)

## --- 4. common area
interior = let
    g = NCDataset(GRID) do g
        (lon = lon180.(Float64.(g["lon_rho"][:, :])), lat = Float64.(g["lat_rho"][:, :]), pm = mean(g["pm"][:, :]), pn = mean(g["pn"][:, :]))
    end
    nx, ny = size(g.lon); ex = round(Int, EDGE * 1e3 * g.pm); ey = round(Int, EDGE * 1e3 * g.pn)
    inner = falses(nx, ny); inner[ex+1:nx-ex, ey+1:ny-ey] .= true
    frac = real.(box_mean(g.lon, g.lat, complex.(Float64.(inner)), trues(nx, ny)))
    isfinite.(frac) .& (frac .>= 0.5)
end
C = isfinite.(real.(ZS)) .& (O.NS .>= NSMIN) .& (O.depth .>= HMIN) .& isfinite.(real.(ZH)) .& isfinite.(FLS) .& interior
for m in MODELS, σ in SIGMAS; C .&= isfinite.(real.(ZM[(m.src, σ)])); end
const W = (cosd.(TLAT) .* C)[C] ./ sum((cosd.(TLAT) .* C)[C])
@printf("common area: %d cells of 0.05 deg (depth >= %d m, NS >= %d, %d km from the ROMS edges), %.0f x 10^3 km2\n",
        count(C), HMIN, NSMIN, EDGE, sum(DXKM * DYKM .* cosd.(TLAT[C]) ./ cosd(mean(O.lat))) / 1e3)

## --- 5. statistics
function skill(a, b; FL = nothing)
    D2 = sum(W .* abs2.(a .- b)); A2 = sum(W .* abs2.(a)); B2 = sum(W .* abs2.(b)); N2 = FL === nothing ? NaN : sum(W .* FL)
    ρ = sum(W .* a .* conj.(b)) / sqrt(A2 * B2)
    (; rms_diff = sqrt(D2 / 2), SS = 1 - D2 / B2, SSn = 1 - (D2 - N2) / (B2 - N2), absρ = abs(ρ), θ = rad2deg(angle(ρ)),
       ratio = sqrt(A2 / B2), rms_a = sqrt(A2 / 2), rms_b = sqrt(B2 / 2))
end
zs, zh, fl = ZS[C], ZH[C], FLS[C]
rows = []
push!(rows, (model = "HRET26.4", sigma = NaN, ref = "SWOT", s = skill(zh, zs; FL = fl)))
for m in MODELS, σ in SIGMAS
    a = ZM[(m.src, σ)][C]
    push!(rows, (model = m.src, sigma = σ, ref = "SWOT", s = skill(a, zs; FL = fl)))
    push!(rows, (model = m.src, sigma = σ, ref = "HRET", s = skill(a, zh)))
end
io = IOBuffer()
@printf(io, "M2 internal-tide SSH: models vs SWOT L3 (%s) and HRET v26.4, 0.05 deg cells\n", SWOTV)
@printf(io, "common area %d cells: depth >= %d m, SWOT NS >= %d, inside the ROMS 2700 m grid minus %d km; weights cos(lat)\n", count(C), HMIN, NSMIN, EDGE)
@printf(io, "record-length correction: %s; SWOT rms %.2f cm (noise rms %.2f cm), HRET rms %.2f cm\n",
        LAMBDA ? "sqrt(lambda) on the models and SWOT" : "none", sqrt(sum(W .* abs2.(zs)) / 2), sqrt(sum(W .* fl) / 2), sqrt(sum(W .* abs2.(zh)) / 2))
@printf(io, "%-20s %5s %-5s %8s %8s %7s %7s %6s %7s %6s\n", "model", "HP km", "ref", "rms_a", "rmsdiff", "SS", "SSn", "|rho|", "theta", "ratio")
for r in rows
    @printf(io, "%-20s %5s %-5s %8.2f %8.2f %7.3f %7s %6.3f %7.1f %6.2f\n", r.model, isnan(r.sigma) ? "-" : string(round(Int, r.sigma)), r.ref,
            r.s.rms_a, r.s.rms_diff, r.s.SS, isnan(r.s.SSn) ? "-" : @sprintf("%.3f", r.s.SSn), r.s.absρ, r.s.θ, r.s.ratio)
end
println(io, "\nvariance share of each mode (<|Z_n|^2> / <|sum Z|^2>, common area, no high-pass):")
for m in MODELS
    tot = sum(W .* abs2.(ZM[(m.src, 0.0 in SIGMAS ? 0.0 : SIGMAS[1])][C]))
    @printf(io, "  %-20s %s\n", m.src, join([@sprintf("mode %d %.2f", n, sum(W .* abs2.(ZMn[(m.src, 0.0 in SIGMAS ? 0.0 : SIGMAS[1], n)][C])) / tot) for n in 1:m.nm], ", "))
end
txt = String(take!(io)); print(txt)
base = OUTP * "m2_it_ssh_swot_$(SWOTV)"
write(base * ".txt", txt)
open(base * ".csv", "w") do f
    println(f, "model,hp_sigma_km,reference,rms_model_cm,rms_ref_cm,rms_diff_cm,SS,SS_noise_corrected,abs_rho,theta_deg,amp_ratio")
    for r in rows
        println(f, join((r.model, isnan(r.sigma) ? "" : r.sigma, r.ref, round(r.s.rms_a, digits = 3), round(r.s.rms_b, digits = 3),
                         round(r.s.rms_diff, digits = 3), round(r.s.SS, digits = 4), isnan(r.s.SSn) ? "" : round(r.s.SSn, digits = 4),
                         round(r.s.absρ, digits = 4), round(r.s.θ, digits = 2), round(r.s.ratio, digits = 3)), ","))
    end
end
NCDataset(base * ".nc", "c") do ds
    defDim(ds, "lon", NLON); defDim(ds, "lat", NLAT)
    ds.attrib["title"] = "M2 internal-tide SSH on the 0.05 deg SWOT grid (DFF/m2_it_ssh_swot.jl)"
    ds.attrib["convention"] = "Z = A exp(-iG) = Re + i Im [cm], h = f A cos(V + u - G); record-length corrected: $LAMBDA"
    defVar(ds, "lon", O.lon, ("lon",)); defVar(ds, "lat", O.lat, ("lat",))
    defVar(ds, "common", Int8.(C), ("lon", "lat"); attrib = ["long_name" => "1 = common comparison area"])
    for (nm, Z) in vcat([("SWOT_$SWOTV", ZS), ("HRET", ZH)], [("$(m.src)_hp$(round(Int, σ))", ZM[(m.src, σ)]) for m in MODELS for σ in SIGMAS])
        defVar(ds, nm * "_re", Float32.(real.(Z)), ("lon", "lat"); attrib = ["units" => "cm"], deflatelevel = 3)
        defVar(ds, nm * "_im", Float32.(imag.(Z)), ("lon", "lat"); attrib = ["units" => "cm"], deflatelevel = 3)
    end
end
println("wrote ", base, ".txt / .csv / .nc")

## --- figures
ii = findall(vec(any(interior; dims = 2))); jj = findall(vec(any(interior; dims = 1)))
lims = ((O.lon[first(ii)] - 0.5, O.lon[last(ii)] + 0.5), (O.lat[first(jj)] - 0.5, O.lat[last(jj)] + 0.5))
deep = O.depth .>= HMIN
region = interior .& deep                                # outline of the comparison region (the swath gaps not drawn)
function map_fig(σ)
    panels = vcat([("SWOT L3 ($SWOTV)", ZS), ("HRET v26.4", ZH)],
                  [(m.label * (σ > 0 ? ", HP $(round(Int, σ)) km" : ""), ZM[(m.src, σ)]) for m in MODELS])
    amax = ceil(quantile(abs.(zs), 0.99)); rmax = ceil(quantile(abs.(real.(zs)), 0.99))
    nr = length(panels)
    fig = Figure(; figkw(10, 4.4 * nr + 2)..., figure_padding = (4, 8, 4, 4))
    local h1, h2
    for (r, (title, Z)) in enumerate(panels), (c, (F, cmap, cr)) in enumerate(((abs.(Z), :inferno, (0, amax)), (real.(Z), :balance, (-rmax, rmax))))
        ax = Axis(fig[r, c]; aspect = DataAspect(), limits = lims, title = c == 1 ? title : "", titlesize = 8, titlegap = 2,
                  xticklabelsize = 7, yticklabelsize = 7)
        h = heatmap!(ax, O.lon, O.lat, ifelse.(deep, F, NaN); colormap = cmap, colorrange = cr, nan_color = :gray85)
        contour!(ax, O.lon, O.lat, Float64.(region); levels = [0.5], color = :black, linewidth = 0.6)
        c == 1 ? (h1 = h) : (h2 = h)
        r < nr && hidexdecorations!(ax; ticks = false, grid = false)
        c > 1 && hideydecorations!(ax; ticks = false, grid = false)
    end
    Colorbar(fig[nr + 1, 1], h1; vertical = false, label = "amplitude (cm)", height = 7, flipaxis = false)
    Colorbar(fig[nr + 1, 2], h2; vertical = false, label = "Re Z (cm)", height = 7, flipaxis = false)
    Label(fig[0, :], "M2 internal-tide SSH on the 0.05° grid" * (LAMBDA ? ", record-length corrected (√λ)" : "") *
          "\nblack: comparison region (cells with ≥ $NSMIN SWOT passes)\ngrey: depth < $(round(Int, HMIN)) m or no data", fontsize = 9, tellwidth = false)
    rowgap!(fig.layout, 4); colgap!(fig.layout, 4)
    fname = OUTP * "m2_it_ssh_swot_maps_$(SWOTV)" * (σ > 0 ? "_hp$(round(Int, σ))" : "") * ".png"
    figsave(fname, fig)
    println("saved ", fname)
end
foreach(map_fig, SIGMAS)

let
    fig = Figure(; figkw(18, 11)..., figure_padding = (4, 8, 4, 4))
    groups = [(σ, ref) for σ in SIGMAS for ref in ("SWOT", "HRET")]
    gcol = Makie.wong_colors()
    for (p, (key, title)) in enumerate(((:SS, "SS = 1 − ⟨|a − b|²⟩ / ⟨|b|²⟩"), (:SSn, "SS, SWOT noise removed"),
                                       (:absρ, "complex correlation |ρ|"), (:ratio, "rms amplitude ratio model / ref")))
        r_, c_ = fldmod1(p, 2)
        ax = Axis(fig[r_, c_]; title = title, titlesize = 9, titlegap = 2, xticklabelsize = 7, yticklabelsize = 7,
                  xticks = (1:length(MODELS), [replace(m.src, "_" => "\n", "parent" => "\nparent", "detide" => "\ndetide") for m in MODELS]))
        for (g, (σ, ref)) in enumerate(groups)
            key == :SSn && ref == "HRET" && continue
            y = [getfield(only(filter(r -> r.model == m.src && r.sigma == σ && r.ref == ref, rows)).s, key) for m in MODELS]
            barplot!(ax, 1:length(MODELS), y; dodge = fill(g, length(MODELS)), n_dodge = length(groups), color = gcol[g],
                     label = "vs $ref" * (σ > 0 ? ", HP $(round(Int, σ)) km" : ""))
        end
        h = only(filter(r -> r.model == "HRET26.4", rows)).s
        key in (:SS, :SSn, :absρ, :ratio) && hlines!(ax, [getfield(h, key)]; color = :black, linestyle = :dash, linewidth = 0.8)
        key == :ratio && hlines!(ax, [1.0]; color = :grey50, linewidth = 0.6)
    end
    Legend(fig[3, :], [PolyElement(color = gcol[g]) for g in eachindex(groups)],
           ["vs $ref" * (σ > 0 ? ", HP $(round(Int, σ)) km" : "") for (σ, ref) in groups];
           orientation = :horizontal, labelsize = 7, framevisible = false, patchsize = (8, 8), tellwidth = false)
    Label(fig[0, :], "M2 internal-tide SSH: models vs SWOT L3 ($SWOTV) and HRET v26.4, $(count(C)) cells of 0.05°\n" *
          "dashed: HRET vs SWOT" * (LAMBDA ? "; record-length corrected (√λ)" : ""), fontsize = 9, tellwidth = false)
    fname = OUTP * "m2_it_ssh_swot_skill_$(SWOTV).png"
    figsave(fname, fig); println("saved ", fname)
end
