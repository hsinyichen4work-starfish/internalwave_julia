#= m2_it_ssh.jl
Hsin-Yi Chen, USM DMS
Internal-tide SSH of every model from the modal harmonic fit of DFF/m2_modes_models.jl (<SRC>_modes_harmonic[_s<n>].nc),
for the comparison with SWOT (and an internal-tide atlas such as HRET):

    eta_n(x, y) = p_n(x, y) phi_n(0) / (rho0 g)        complex, per mode n = 1..NMODE;   eta_IT = sum_n eta_n

  p_n      complex modal amplitude of the baroclinic pressure p' (depth mean removed), p_n = (1/H) int p' phi_n dz [Pa],
           from the fit: p_n = A' exp(-i g'), A' = amp, g' = pha of field "p<n>" (phase relative to the record centre tc)
  phi_n(0) the mode shape at the surface (variable phi0; normalised (1/H) int phi_n^2 dz = 1, positive at the surface).
           Files made before phi0 was saved: add it with M2_PHI0_ONLY=1 (see m2_modes_models.jl; pass 1 only).
  rho0 = 1025 kg m-3, g = 9.81 m s-2 (as m2_modes_fun.jl)
This is the steric (baroclinic) surface signature of the first NMODE modes: no barotropic tide, no need to split it off.

Phase: the fit is y = A' cos(w (t - tc) - g') (no nodal corrections). Converted to the atlas convention
    eta(t) = f A cos(V(t) + u - G),  Z = A exp(-i G),  G = Greenwich phase lag (UTC):  Z = Z' exp(-i (V(tc) + u(tc))) / f(tc)
with V, u, f of the constituent at tc (FES / Schureman formulas below; checked against pyTMD 3.1 arguments(..., corrections =
"FES"): V exact, u within 0.01 deg, f within 1e-4, 2000-2022). f and u change by < 0.1 deg / 0.001 over the ~97-d record.

Output, next to the mode files (DIRS[1]):
  <SRC>_it_ssh_<CON>[_s<n>].nc   own model grid: lon, lat, H, used; per mode and total: Re / Im of Z [cm], A [cm], G [deg]
  m2_it_ssh_amp_<CON>[_s<n>].png  amplitude maps, rows = models, columns = modes 1..NMODE and their complex sum
  m2_it_ssh_re_<CON>[_s<n>].png   Re Z of the sum (the wave field at V + u = 0), rows = models
The SWOT comparison itself (box average to the SWOT grid, high-pass, skill) is the next step, on these files.

Settings (environment): ITS_SRC models (default: every tidal model; GLORYS has no tides), ITS_CON constituent (M2, S2, N2; default M2),
  ITS_STRIDE which mode files (_s<n>, default 1), ITS_HMIN m, columns shallower are left out of the maps / statistics (200)

Usage (the ROMS and GLORYS mode files are on expanse, HYCOM / NCOM on aurelia, read from expanse over ~/aurelia):
  expanse:  julia --project=. DFF/m2_it_ssh.jl
  aurelia:  ITS_SRC=HYCOM,NCOM2700 julia --project=. DFF/m2_it_ssh.jl
=#

using NCDatasets, Printf, Statistics, Dates

const HOSTX = isdir("/expanse/lustre") ? "expanse" : "aurelia"
const FUNC = HOSTX == "expanse" ? "/home/hchen54/internalwave_julia/function/" : "/home/hsinyi/Documents/Julia/function/"
const DIRS = HOSTX == "expanse" ? ["/expanse/lustre/projects/uso102/hchen54/figure/m2_modes_models/", "/home/hchen54/aurelia/roms_data/m2_modes_models/"] :
                                  ["/home/hsinyi/roms_data/m2_modes_models/"]
const OUTP = DIRS[1]
include(FUNC * "fig_setup.jl"); include(FUNC * "plotting_fun.jl")

const SRCS   = split(get(ENV, "ITS_SRC", "ROMS_HYCOMparent,ROMS_HYCOMdetide,ROMS_GLORYSparent,HYCOM,NCOM2700,NCOM018"), ",")   # GLORYS: no tides
const CON    = get(ENV, "ITS_CON", "M2")
const STRIDE = parse(Int, get(ENV, "ITS_STRIDE", "1"))
const SFX    = STRIDE > 1 ? "_s$STRIDE" : ""
const HMIN   = parse(Float64, get(ENV, "ITS_HMIN", "200"))
const RHO0   = 1025.0                                    # kg m-3, as m2_modes_fun.jl
const GRAV   = 9.81                                      # m s-2

## --- equilibrium argument V and nodal corrections f, u at time t (UTC), FES / Schureman conventions [deg]
#  s, h, p: mean longitudes of the moon, sun, lunar perigee; N: longitude of the moon's ascending node; T: hour angle of the
#  mean sun (180 + 15 UT). V = Doodson numbers . (T, s, h, p); semidiurnal lunar f, u (M2 = N2): Schureman approximations.
function tide_args(con, t::DateTime)
    d = Dates.value(t - DateTime(2000, 1, 1, 12)) / 86_400_000 / 36525       # Julian centuries from J2000
    s = 218.3165 + 481267.8813d; h = 280.4661 + 36000.7698d; p = 83.3532 + 4069.0137d; N = 125.0445 - 1934.1363d
    T = 180 + 15 * (Dates.value(t - floor(t, Day)) / 3_600_000)
    fl = 1.0004 - 0.0373cosd(N) + 0.0002cosd(2N); ul = -2.14sind(N)
    con == "M2" && return (V = mod(2T - 2s + 2h, 360), u = ul, f = fl)
    con == "N2" && return (V = mod(2T - 3s + 2h + p, 360), u = ul, f = fl)
    con == "S2" && return (V = mod(2T, 360), u = 0.0, f = 1.0)
    error("tide_args: $con not one of M2, N2, S2")
end

## --- one model: mode file -> complex Z (Greenwich) per mode [cm]
function it_ssh(s)
    f = nothing
    for d in DIRS; isfile(d * "$(s)_modes_harmonic$(SFX).nc") && (f = d * "$(s)_modes_harmonic$(SFX).nc"; break); end
    f === nothing && (println("no $(s)_modes_harmonic$(SFX).nc, skipped"); return nothing)
    NCDataset(f) do ds
        haskey(ds, "phi0") || (println("$f: no phi0 (run m2_modes_models.jl with M2_SRC=$s M2_PHI0_ONLY=1), skipped"); return nothing)
        cons = String.(ds["con"][:]); k = findfirst(==(CON), cons)
        k === nothing && error("$f: no $CON (has $(join(cons, ", ")))")
        nm = Int(ds.attrib["nmode"]); fields = String.(ds["field"][:])
        tc = DateTime(ds.attrib["tc"]); a = tide_args(CON, tc)
        rot = cis(-deg2rad(a.V + a.u)) / a.f
        amp = Float64.(nomissing(ds["amp"][:, :, :, k], NaN)); pha = Float64.(nomissing(ds["pha"][:, :, :, k], NaN))
        phi0 = Float64.(nomissing(ds["phi0"][:, :, :], NaN))
        Z = similar(amp, ComplexF64, size(amp, 1), size(amp, 2), nm)
        for n in 1:nm
            fp = findfirst(==("p$n"), fields)
            Z[:, :, n] .= 100 .* amp[:, :, fp] .* cis.(-deg2rad.(pha[:, :, fp])) .* phi0[:, :, n] ./ (RHO0 * GRAV) .* rot
        end
        H = Float64.(nomissing(ds["H"][:, :], NaN)); used = ds["used"][:, :] .== 1
        (; src = s, label = ds.attrib["label"], file = f, lon = Float64.(ds["lon"][:, :]), lat = Float64.(ds["lat"][:, :]),
           H, used, Z, Zt = dropdims(sum(Z; dims = 3); dims = 3), nm, tc, args = a, span = ds.attrib["span_hours"])
    end
end

function write_it_ssh(m)
    fout = OUTP * "$(m.src)_it_ssh_$(CON)$(SFX).nc"; isfile(fout) && rm(fout)
    G(z) = Float32.(mod.(-rad2deg.(angle.(z)), 360))
    NCDataset(fout, "c") do ds
        nx, ny = size(m.lon)
        defDim(ds, "xi", nx); defDim(ds, "eta", ny); defDim(ds, "mode", m.nm)
        ds.attrib["title"] = "$CON internal-tide SSH of the first $(m.nm) modes: $(m.label)"
        ds.attrib["source"] = m.src; ds.attrib["modes_file"] = m.file
        ds.attrib["method"] = "DFF/m2_it_ssh.jl: Z_n = p_n phi_n(0) / (rho0 g), rho0 = $RHO0, g = $GRAV; p_n from the modal harmonic fit, " *
                              "phi_n(0) = phi0 ((1/H) int phi_n^2 dz = 1); total = complex sum over the modes"
        ds.attrib["convention"] = "eta(t) = f A cos(V(t) + u - G), Z = A exp(-iG) = Re + i Im, G = Greenwich phase lag (UTC); " *
                                  "from the fit (phase g' relative to tc): Z = Z' exp(-i (V(tc) + u(tc))) / f(tc)"
        ds.attrib["tc"] = string(m.tc); ds.attrib["V_tc"] = m.args.V; ds.attrib["u_tc"] = m.args.u; ds.attrib["f_tc"] = m.args.f
        ds.attrib["span_hours"] = m.span; ds.attrib["constituent"] = CON
        defVar(ds, "lon", m.lon, ("xi", "eta"); attrib = ["units" => "degrees_east"])
        defVar(ds, "lat", m.lat, ("xi", "eta"); attrib = ["units" => "degrees_north"])
        defVar(ds, "H", Float32.(m.H), ("xi", "eta"); attrib = ["units" => "m", "long_name" => "mean water depth of the model column"])
        defVar(ds, "used", Int8.(m.used), ("xi", "eta"); attrib = ["long_name" => "1 = column analysed"])
        for (nm, A, dims, ln) in (("", m.Z, ("xi", "eta", "mode"), "per mode"), ("_total", m.Zt, ("xi", "eta"), "sum of the modes"))
            defVar(ds, "Z_re$nm", Float32.(real.(A)), dims; attrib = ["units" => "cm", "long_name" => "Re Z, $ln"], deflatelevel = 3)
            defVar(ds, "Z_im$nm", Float32.(imag.(A)), dims; attrib = ["units" => "cm", "long_name" => "Im Z, $ln"], deflatelevel = 3)
            defVar(ds, "A$nm", Float32.(abs.(A)), dims; attrib = ["units" => "cm", "long_name" => "amplitude, $ln"], deflatelevel = 3)
            defVar(ds, "G$nm", G(A), dims; attrib = ["units" => "deg", "long_name" => "Greenwich phase lag, $ln"], deflatelevel = 3)
        end
    end
    println("  wrote ", fout)
end

## --- run
M = []
for s in SRCS
    m = it_ssh(String(s)); m === nothing && continue
    deep = m.used .& (m.H .>= HMIN)
    @printf("%s (%s): tc %s, V %.2f, u %.2f, f %.4f\n", m.src, m.label, m.tc, m.args.V, m.args.u, m.args.f)
    for n in 1:m.nm
        a = abs.(m.Z[:, :, n][deep])
        @printf("  mode %d: amplitude (h >= %d m) median %.2f cm, 95%% %.2f cm, max %.2f cm\n", n, HMIN, median(a), quantile(a, 0.95), maximum(a))
    end
    a = abs.(m.Zt[deep]); @printf("  sum   : amplitude (h >= %d m) median %.2f cm, 95%% %.2f cm, max %.2f cm\n", HMIN, median(a), quantile(a, 0.95), maximum(a))
    write_it_ssh(m); push!(M, m)
end
isempty(M) && error("no model with a mode file and phi0")

## --- maps on each model's own grid (h < HMIN and unused columns grey)
masked(m, A) = ifelse.(m.used .& (m.H .>= HMIN), A, NaN)
lonlim = extrema(vcat([vec(m.lon[m.used]) for m in M]...)); latlim = extrema(vcat([vec(m.lat[m.used]) for m in M]...))
function map_fig(kind)
    ncol = kind == :amp ? maximum(m.nm for m in M) + 1 : 1
    fig = Figure(; figkw(kind == :amp ? 18 : 9, 4.6 * length(M) + 1.5)..., figure_padding = (4, 8, 4, 4))
    cr = kind == :amp ? (0.0, ceil(quantile(vcat([abs.(m.Zt[m.used .& (m.H .>= HMIN)]) for m in M]...), 0.99), digits = 1)) : nothing
    local hm
    for (r, m) in enumerate(M), c in 1:ncol
        A, title = kind == :re ? (real.(m.Zt), "Re Z, sum of modes 1–$(m.nm)") :
                   c <= m.nm ? (abs.(m.Z[:, :, c]), "mode $c") : (abs.(m.Zt), "sum of modes 1–$(m.nm)")
        ax = topdown_axis(fig[r, c]; title = r == 1 ? title : "", titlesize = 9, titlegap = 2, limits = (lonlim, latlim),
                          xlabel = r == length(M) ? "Longitude" : "", ylabel = c == 1 ? m.label : "", ylabelsize = 8,
                          xticklabelsize = 7, yticklabelsize = 7)
        crange = kind == :amp ? cr : (-1, 1) .* cr_re
        hm = plot_curvilinear!(ax, m.lon, m.lat, masked(m, A); colormap = kind == :amp ? :inferno : :balance,
                               colorrange = crange, nan_color = :gray85)
        r < length(M) && hidexdecorations!(ax; ticks = false, grid = false)
        c > 1 && hideydecorations!(ax; ticks = false, grid = false)
    end
    Colorbar(fig[1:length(M), ncol + 1], hm; label = kind == :amp ? "amplitude (cm)" : "Re Z (cm)", width = 8)
    Label(fig[0, :], "$CON internal-tide SSH  η = Σ pₙ φₙ(0) / (ρ₀ g), modes 1–$(maximum(m.nm for m in M))" *
          (kind == :re ? "\nGreenwich phase (UTC): the field at V + u = 0" : "") * "\ngrey: h < $(round(Int, HMIN)) m or not analysed",
          fontsize = 9, tellwidth = false)
    rowgap!(fig.layout, 4); colgap!(fig.layout, 4)
    fname = OUTP * "m2_it_ssh_$(kind)_$(CON)$(SFX).png"
    figsave(fname, fig)
    println("saved ", fname)
end
const cr_re = ceil(quantile(vcat([abs.(real.(m.Zt[m.used .& (m.H .>= HMIN)])) for m in M]...), 0.99), digits = 1)
map_fig(:amp); map_fig(:re)
