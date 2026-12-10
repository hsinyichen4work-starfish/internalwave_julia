#= routes_summary.jl
One figure for the choice of routes, from the saved outputs of heave_routes.jl and velocity_routes.jl (window 5, bp9_15,
box h ≥ 1000 m outside the sponge):
  row 1, pressure: (a) Re p1_σ (s-level ρ′)  (b) Re (p1_z − K1 ζ_wave) (fixed z, heave-corrected)  (c) (a) − (b), same scale
                   (d) p1_z − p1_σ vs K1 ζ_wave (hourly)
  row 2, velocity: (e) Re u1_z (fixed z, pipeline)  (f) Re u1_σ  (g) rms(u1_σ − u1_z) speed, surface mean speed contours
                   (h) u1_σ − u1_z vs L1 ζ_wave (hourly, u and v)
Re = real part of the M2 amplitude (mean + cos + sin fit over the 72 h window).
  WMF_RUN=design_1124_hycom_detide_2700 WMF_PLOT_MASK=h200_sp37 julia --project=. wave_meanflow/routes_summary.jl  (~16 GB)
-> fig_dir/routes_summary_bp9_15_win5.png
=#
using Serialization, Printf, Dates, Statistics
include("/home/hchen54/internalwave_julia/wave_meanflow/mode1_fft.jl")   # winfile, savefig, GRID, OMEGA, mean_root

const RS_WIN = parse(Int, get(ENV, "WMF_HEAVE_WIN", "5"))
const RS_BAND = "bp9_15"

function rs_main(w = RS_WIN)
    tag = "$(RS_BAND)_win$(lpad(w, 3, '0')).jls"
    P = deserialize(joinpath(mean_root, "heave_routes", "heave_routes_" * tag))
    V = deserialize(joinpath(mean_root, "heave_routes", "velocity_routes_" * tag))
    P.box == V.box || error("boxes differ")
    ix, jy = P.box; nx, ny = length(ix), length(jy); m = P.ok .& V.ok; nt = size(P.P1z, 3)
    pv(X) = vec(X[repeat(m, 1, 1, size(X, 3))])
    rrms(a, b) = sqrt(sum(abs2, pv(a) .- pv(b)) / sum(abs2, pv(b)))
    function reg(y, x)
        yv, xv = pv(y), pv(x); β = sum(yv .* xv) / sum(xv .^ 2)
        β, 1 - sum(abs2, yv .- β .* xv) / sum(abs2, yv .- mean(yv))
    end
    t = Dates.value.(P.t .- P.t[1]) ./ 1000
    Gm = hcat(ones(nt), cos.(OMEGA .* t), sin.(OMEGA .* t)); Gp = (Gm' * Gm) \ Gm'
    re(X) = [m[i, j] ? (Gp * X[i, j, :])[2] : NaN for i in 1:nx, j in 1:ny]

    # pressure
    Ph = P.K1 .* P.ζw; Pc = P.P1z .- Ph
    βp, Rp = reg(P.P1z .- P.P1s, Ph); ep = rrms(P.P1s, Pc)
    pa = re(P.P1s); pb = re(Pc)
    # velocity
    dU = V.U1s .- V.U1z; dV = V.V1s .- V.V1z; PU = V.L1u .* V.ζw; PV = V.L1v .* V.ζw
    βu, Ru = reg(dU, PU); βv, Rv = reg(dV, PV); eu = rrms(V.U1s, V.U1z); ev = rrms(V.V1s, V.V1z)
    ue = re(V.U1z); uf = re(V.U1s)
    rd = sqrt.(dropdims(mean(dU .^ 2 .+ dV .^ 2; dims = 3); dims = 3))
    h, pm, pn = NCDataset(g -> (Float64.(g["h"][:, :]), Float64.(g["pm"][:, :]), Float64.(g["pn"][:, :])), GRID)
    H = h[ix, jy] .+ V.ζbar
    fl(U, Vv) = (dropdims(mean(H .* V.pst .* U; dims = 3); dims = 3), dropdims(mean(H .* V.pst .* Vv; dims = 3); dims = 3))
    dA = NCDataset(d -> Float64.(d["dA"][:, :]), joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))[ix, jy]
    ig(F) = (q = m .& isfinite.(F); sum(F[q] .* dA[q]) / 1e9)
    dz = ig(flux_div_fv(fl(V.U1z, V.V1z)..., pm[ix, jy], pn[ix, jy])); ds = ig(flux_div_fv(fl(V.U1s, V.V1s)..., pm[ix, jy], pn[ix, jy]))
    # surface window-mean speed at rho points
    Us = NCDataset(d -> Float64.(d["U"].var[:, :, end, 1]), winfile("U", w)); Vs = NCDataset(d -> Float64.(d["V"].var[:, :, end, 1]), winfile("V", w))
    sp = [hypot(0.5(Us[i-1, j] + Us[i, j]), 0.5(Vs[i, j-1] + Vs[i, j])) for i in ix, j in jy]
    @printf("p: rms(p1_σ − (p1_z − K1ζ))/rms = %.4f, slope %.3f R² %.3f\nu: %.3f v %.3f, slope u %.2f/%.2f v %.2f/%.2f, ∫∇·F1 %.3f vs %.3f GW\n",
            ep, βp, Rp, eu, ev, βu, Ru, βv, Rv, dz, ds)

    lon = mod.(NCDataset(g -> Float64.(g["lon_rho"][ix, jy]), GRID), 360); lat = NCDataset(g -> Float64.(g["lat_rho"][ix, jy]), GRID)
    fig = Figure(size = (1600, 900), fontsize = 11)
    Label(fig[0, 1:4], "Two routes to the mode-1 wave fields agree: s-level vs fixed z ($RS_BAND, window $w, box h ≥ 1000 m)";
          halign = :left, font = :bold, fontsize = 14)
    sm(ax, X, cm, cr) = surface!(ax, lon, lat, zeros(nx, ny); color = ifelse.(m, X, NaN), shading = NoShading, colormap = cm, colorrange = cr)
    function scat!(ax, pairs, lab)
        idx = findall(m)[1:max(1, count(m) ÷ 3000):end]; r = 0.0
        for (Y, X, c, l) in pairs
            xs = vec([X[I, n] for I in idx, n in 1:nt]); ys = vec([Y[I, n] for I in idx, n in 1:nt])
            scatter!(ax, xs, ys; markersize = 1.5, color = c, label = l); r = max(r, maximum(abs, xs))
        end
        lines!(ax, [-r, r], [-r, r]; color = :gray40, linestyle = :dash, label = "1 : 1")
    end

    # row 1: pressure
    Label(fig[1, 1:4], @sprintf("p: %.2f%% rms difference after the heave correction  (p1_z − p1_σ = K1 ζ_wave: slope %.2f, R² %.2f)",
          100ep, βp, Rp); halign = :left, font = :bold, fontsize = 12)
    cp1 = quantile(abs.(pa[m]), 0.99); local hp, hu
    for (k, (X, tt)) in enumerate(((pa, "(a) Re p1_σ  (s-level ρ′)"), (pb, "(b) Re (p1_z − K1 ζ_wave)  (fixed z, corrected)"),
                                    (pa .- pb, "(c) (a) − (b), same scale")))
        ax = Axis(fig[2, k]; title = tt, titlealign = :left, aspect = DataAspect(), ylabel = k == 1 ? "lat" : "")
        hp = sm(ax, X, :balance, (-cp1, cp1))
    end
    Colorbar(fig[2, 5], hp; label = "Pa (a-c)")
    ax = Axis(fig[2, 4]; title = "(d) p1_z − p1_σ vs K1 ζ_wave (hourly, black)", titlealign = :left, xlabel = "K1 ζ_wave (Pa)", ylabel = "p1_z − p1_σ (Pa)")
    scat!(ax, ((P.P1z .- P.P1s, Ph, (:black, 0.15), "p1"),), "p")

    # row 2: velocity
    Label(fig[3, 1:4], @sprintf("u: %.1f%% (u), %.1f%% (v) rms difference;  ∫∇·F1 %.3f (fixed z) vs %.3f (s-level) GW  (u1_σ − u1_z = L1 ζ_wave: slope u %.2f / R² %.2f, v %.2f / %.2f)",
          100eu, 100ev, dz, ds, βu, Ru, βv, Rv); halign = :left, font = :bold, fontsize = 12)
    cu = 100quantile(abs.(ue[m]), 0.99)
    for (k, (X, tt)) in enumerate(((ue, "(e) Re u1_z  (fixed z, pipeline)"), (uf, "(f) Re u1_σ  (s-level)")))
        ax = Axis(fig[4, k]; title = tt, titlealign = :left, aspect = DataAspect(), ylabel = k == 1 ? "lat" : "", xlabel = "lon")
        hu = sm(ax, 100 .* X, :balance, (-cu, cu))
    end
    Colorbar(fig[5, 1:2], hu; vertical = false, label = "cm s⁻¹", flipaxis = false, width = Relative(0.5))
    ax = Axis(fig[4, 3]; title = "(g) rms(u1_σ − u1_z), surface mean speed (m s⁻¹)", titlealign = :left, aspect = DataAspect(), xlabel = "lon")
    hg = sm(ax, 100 .* rd, :amp, (0, 100quantile(rd[m], 0.995)))
    contour!(ax, lon, lat, ifelse.(m, sp, NaN); levels = [0.25, 0.5, 0.75, 1.0], color = :black, linewidth = 0.7, labels = true, labelsize = 8)
    Colorbar(fig[5, 3], hg; vertical = false, label = "cm s⁻¹", flipaxis = false)
    ax = Axis(fig[4, 4]; title = "(h) u1_σ − u1_z vs L1 ζ_wave (hourly; u black, v red)", titlealign = :left, xlabel = "L1 ζ_wave (cm s⁻¹)", ylabel = "u1_σ − u1_z (cm s⁻¹)")
    scat!(ax, ((100 .* dU, 100 .* PU, (:black, 0.15), "u"), (100 .* dV, 100 .* PV, (:tomato, 0.15), "v")), "u")
    colgap!(fig.layout, 8)
    savefig("routes_summary_$(RS_BAND)_win$(w).png", fig)
end
rs_main()
