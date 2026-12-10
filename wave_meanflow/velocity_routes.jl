#= velocity_routes.jl
Two routes to the mode-1 velocity, as heave_routes.jl for the pressure: u′ at fixed z (pipeline) vs u′ on the s-levels.
  fixed z   u′_z(t, k) = u(t, k) − Ū(z_k(t))      (step 5: the window mean interpolated to the record's depth)
  s-level   u′_σ(t, k) = u(t, k) − Ū_k           (same s-index)
  u′_σ − u′_z = Ū(z_k(t)) − Ū_k ≈ Ū_z δz_k,  δz_k = (ζ − ζ̄)(1 + z0_k) = (ζ − ζ̄)(z + h)/H   (Vtransform 2)
  -> u1_σ − u1_z ≈ L1u ζ_wave,  L1u = (1/H) ∫ [Ū_z (z + h)/H]_bc φ1 dz   (v alike with V̄_z)
Unlike the pressure, this is not a correction to a known physical term: on the s-levels the mean shear advected by the
level motion (Ū_z ξ) is counted as a wave velocity. Fixed z keeps it out.

One window WMF_HEAVE_WIN (default 5), bp9_15, FFT box of mode1_fft.jl (h ≥ 1000 m outside the sponge). As the pipeline:
u′ on the u grid (u-point h, ζ, z0; "interp" background in time), depth mean removed on the u grid with the record's Hz,
moved to rho points (u2rho: mean of the two neighbours), projected on φ1 of window w with the record's rho Hz; v alike.
Projection before the bp9_15 filter (both linear; the pipeline filters first: O(ζ/H)); checked against the stored u_n, v_n.
  stage "compute" (compute node, ~48 GB): -> mean_root/heave_routes/velocity_routes_bp9_15_win<w>.jls
  stage "plot": regressions, maps of rms(u1_σ − u1_z) and of the prediction |L1| ζ_wave, F1 = H⟨p1 u1⟩ (stored,
                heave-corrected p1) with u1_z vs u1_σ: ∇·F1, its change, the change of D1; 2D spectra of the M2 (u1, v1)
  WMF_RUN=design_1124_hycom_detide_2700 WMF_PLOT_MASK=h200_sp37 WMF_HR_STAGE=compute|plot julia --project=. wave_meanflow/velocity_routes.jl
-> fig_dir/velocity_routes_bp9_15_win<w>.png / .txt
=#
using Serialization, Printf, Dates, Statistics
const HR_STAGE = get(ENV, "WMF_HR_STAGE", "compute")
const HR_WIN = parse(Int, get(ENV, "WMF_HEAVE_WIN", "5"))
const HR_BAND = "bp9_15"
const HR_HMIN = 1000.0
vr_file(root) = joinpath(root, "heave_routes", "velocity_routes_$(HR_BAND)_win$(lpad(HR_WIN, 3, '0')).jls")

# mode-1 amplitude at rho points of a u (di = 1) or v (dj = 1) field x on its own grid (box + one extra point in xi or eta):
# depth mean removed on the u / v grid (x is overwritten), mean of the two neighbours, (1/H) Σ x φ1 Hz on the rho grid
function m1!(out, x, ζg, hg, dz0g, ζr, hr, dz0r, φ1, ok, di, dj)
    nxg, nyg, N = size(x)
    @inbounds for j in 1:nyg, i in 1:nxg
        H = ζg[i, j] + hg[i, j]; s = 0.0
        for k in 1:N; s += x[i, j, k] * H * dz0g[i, j, k]; end
        μ = Float32(s / H)
        for k in 1:N; x[i, j, k] -= μ; end
    end
    nx, ny = size(out)
    @inbounds for j in 1:ny, i in 1:nx
        ok[i, j] || (out[i, j] = 0.0; continue)
        H = ζr[i, j] + hr[i, j]; a = 0.0
        for k in 1:N; a += 0.5 * (x[i, j, k] + x[i+di, j+dj, k]) * H * dz0r[i, j, k] * φ1[i, j, k]; end
        out[i, j] = a / H
    end
    return out
end

# Ū_z (1 + z0) on the mean levels zb of a mean profile xb (centred differences, one-sided at the ends)
function shear_heave(xb, zb, z0)
    g = similar(xb); N = size(xb, 3)
    @inbounds for j in axes(xb, 2), i in axes(xb, 1)
        d(k1, k2) = (xb[i, j, k2] - xb[i, j, k1]) / (zb[i, j, k2] - zb[i, j, k1])
        g[i, j, 1] = d(1, 2); g[i, j, N] = d(N - 1, N)
        for k in 2:N-1; g[i, j, k] = d(k - 1, k + 1); end
        for k in 1:N; g[i, j, k] *= 1 + z0[i, j, k]; end
    end
    return g
end

if HR_STAGE == "compute"
    ENV["WMF_STEPS"] = "0"
    include("/home/hchen54/internalwave_julia/wave_meanflow/wave_mean_flow.jl")   # setup only

    function vr_compute(w = HR_WIN)
        band = only(filter(b -> b.name == HR_BAND, BANDS))
        hg = NCDataset(g -> Float64.(g["h"][:, :]), grid_file)
        sp = NCDataset(d -> (d["sponge"][:, :] .== 1) .| (d["edge"][:, :] .== 1), joinpath(mean_root, "mask", "mask_h200_sp$(cfg.sponge).nc"))
        okf = .!sp .& (hg .>= HR_HMIN)
        I = findall(okf); i1, i2 = extrema(getindex.(I, 1)); j1, j2 = extrema(getindex.(I, 2))
        ix, jy = i1:i2, j1:j2; nx, ny = length(ix), length(jy)
        ixu = (i1 - 1):i2; jyv = (j1 - 1):j2                                  # u / v points on both sides of the box
        own = wave_owner(win); ws = max(1, w - 2):min(win.nwin, w + 2)
        recs = findall(in(ws), own); rw = findall(==(w), own[recs])
        @printf("box %d x %d, windows %s, %d records (window %d: %d)\n", nx, ny, ws, length(recs), w, length(rw))

        Gr = wave_grid(win, data_folder, mean_root, "rho", grid_file)
        Gu = wave_grid(win, data_folder, mean_root, "u", grid_file)
        Gv = wave_grid(win, data_folder, mean_root, "v", grid_file)
        wts = bg_weights(win, "interp")
        xu, zu = tile_means(win, mean_root, "u", Gu, ixu, jy)
        xv, zv = tile_means(win, mean_root, "v", Gv, ix, jyv)
        mfile(nm, v) = window_file(joinpath(mean_root, nm), nm, v, win.t0[v])
        φ1 = NCDataset(d -> Float64.(d["phi"].var[ix, jy, :, 1]), mfile("modes10", w))
        ok = okf[ix, jy] .& [all(isfinite, view(φ1, i, j, :)) for i in 1:nx, j in 1:ny]
        hr = Float64.(Gr.h[ix, jy]); dz0r = Gr.dz0[ix, jy, :]
        hu, z0u, dz0u = Gu.h[ixu, jy], Gu.z0[ixu, jy, :], Gu.dz0[ixu, jy, :]
        hv, z0v, dz0v = Gv.h[ix, jyv], Gv.z0[ix, jyv, :], Gv.dz0[ix, jyv, :]
        N = size(z0u, 3)

        U1z = zeros(nx, ny, length(recs)); U1s = similar(U1z); V1z = similar(U1z); V1s = similar(U1z)
        bu = Array{Float32}(undef, length(ixu), ny, N); bu2 = similar(bu); xbu = similar(bu)
        bv = Array{Float32}(undef, nx, length(jyv), N); bv2 = similar(bv); xbv = similar(bv)
        out = zeros(nx, ny); pos = Dict(n => q for (q, n) in enumerate(recs)); t0 = time(); done = 0
        for (fi, rr) in records_by_file(win.td)
            rr = [(k, n) for (k, n) in rr if haskey(pos, n)]; isempty(rr) && continue
            ks = first.(rr); kr = minimum(ks):maximum(ks)
            Bu, Bv = NCDataset(d -> (d["u"].var[ixu, jy, :, kr], d["v"].var[ix, jyv, :, kr]), joinpath(data_folder, win.td.files[fi]))
            for (k, n) in rr
                kb = k - first(kr) + 1; q = pos[n]; w1, w2, a = wts[n]
                ζu = Gu.ζ[ixu, jy, n]; ζv = Gv.ζ[ix, jyv, n]; ζr = Float64.(Gr.ζ[ix, jy, n])
                for (B, ζg, hgr, z0g, dz0g, xm, zm, bg, bg2, xb, di, dj, Az, As) in
                        ((Bu, ζu, hu, z0u, dz0u, xu, zu, bu, bu2, xbu, 1, 0, U1z, U1s),
                         (Bv, ζv, hv, z0v, dz0v, xv, zv, bv, bv2, xbv, 0, 1, V1z, V1s))
                    rec = view(B, :, :, :, kb)
                    bg_at_depth!(bg, ζg, hgr, z0g, zm[w1], xm[w1])                    # fixed z
                    a > 0 && (bg_at_depth!(bg2, ζg, hgr, z0g, zm[w2], xm[w2]); bg .= (1 - a) .* bg .+ a .* bg2)
                    xb .= rec .- bg
                    Az[:, :, q] = m1!(out, xb, ζg, hgr, dz0g, ζr, hr, dz0r, φ1, ok, di, dj)
                    xb .= rec .- ((1 - a) .* xm[w1] .+ a .* xm[w2])                    # s-level
                    As[:, :, q] = m1!(out, xb, ζg, hgr, dz0g, ζr, hr, dz0r, φ1, ok, di, dj)
                end
                done += 1
            end
            Bu = Bv = nothing
            done % 40 < 4 && @printf("  %d / %d records, %.0f s\n", done, length(recs), time() - t0)
        end
        U1z, U1s, V1z, V1s = (band_filter(X, band)[:, :, rw] for X in (U1z, U1s, V1z, V1s))

        # predicted difference: L1 ζ_wave, L1 from the mean shear of window w on its mean levels
        ζbr = Float64.(Gr.ζbar[w][ix, jy])
        L1u = m1!(zeros(nx, ny), shear_heave(xu[w], zu[w], z0u), Gu.ζbar[w][ixu, jy], hu, dz0u, ζbr, hr, dz0r, φ1, ok, 1, 0)
        L1v = m1!(zeros(nx, ny), shear_heave(xv[w], zv[w], z0v), Gv.ζbar[w][ix, jyv], hv, dz0v, ζbr, hr, dz0r, φ1, ok, 0, 1)
        ust = NCDataset(d -> Float64.(d["u_n"].var[ix, jy, 1, :]), mfile("u_n_$HR_BAND", w))
        vst = NCDataset(d -> Float64.(d["v_n"].var[ix, jy, 1, :]), mfile("v_n_$HR_BAND", w))
        pst = NCDataset(d -> Float64.(d["p_n"].var[ix, jy, 1, :]), mfile("p_n_$HR_BAND", w))
        ζw = NCDataset(d -> Float64.(d["zeta_wave_$HR_BAND"].var[ix, jy, :]), mfile("zeta_wave_$HR_BAND", w))
        size(ust, 3) == length(rw) || error("stored u_n has $(size(ust, 3)) records, window $w here $(length(rw))")
        f = vr_file(mean_root); mkpath(dirname(f))
        serialize(f, (; box = (ix, jy), ok, U1z, U1s, V1z, V1s, ust, vst, pst, ζw, L1u, L1v, ζbar = ζbr, t = win.td.tdate[recs[rw]]))
        println("saved ", f)
    end
    vr_compute()

elseif HR_STAGE == "plot"
    include("/home/hchen54/internalwave_julia/wave_meanflow/mode1_fft.jl")   # winfile, d1_terms, flux_div_fv, savefig, GRID
    function vr_plot(w = HR_WIN)
        S = deserialize(vr_file(mean_root)); ix, jy = S.box; nx, ny = length(ix), length(jy); m = S.ok; nt = size(S.U1z, 3)
        pv(X) = vec(X[repeat(m, 1, 1, size(X, 3))])
        rrms(a, b) = sqrt(sum(abs2, pv(a) .- pv(b)) / sum(abs2, pv(b)))
        function reg(y, x)
            yv, xv = pv(y), pv(x); β = sum(yv .* xv) / sum(xv .^ 2)
            β, 1 - sum(abs2, yv .- β .* xv) / sum(abs2, yv .- mean(yv))
        end
        dU = S.U1s .- S.U1z; dV = S.V1s .- S.V1z
        PU = S.L1u .* S.ζw; PV = S.L1v .* S.ζw
        βu, Ru = reg(dU, PU); βv, Rv = reg(dV, PV)
        rmsmap(X, Y) = sqrt.(dropdims(mean(X .^ 2 .+ Y .^ 2; dims = 3); dims = 3))
        rd = rmsmap(dU, dV); rp = rmsmap(PU, PV); r1 = rmsmap(S.U1z, S.V1z)

        # flux and its divergence with the stored (heave-corrected) p1
        h, pm, pn, ang, latg = NCDataset(g -> (Float64.(g["h"][:, :]), Float64.(g["pm"][:, :]), Float64.(g["pn"][:, :]),
                                               Float64.(g["angle"][:, :]), Float64.(g["lat_rho"][:, :])), GRID)
        dA = NCDataset(d -> Float64.(d["dA"][:, :]), joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))[ix, jy]
        H = h[ix, jy] .+ S.ζbar
        flux(U, V) = (dropdims(mean(H .* S.pst .* U; dims = 3); dims = 3), dropdims(mean(H .* S.pst .* V; dims = 3); dims = 3))
        dv(U, V) = flux_div_fv(flux(U, V)..., pm[ix, jy], pn[ix, jy])
        dz = dv(S.U1z, S.V1z); ds = dv(S.U1s, S.V1s); dst = dv(S.ust, S.vst)
        T = d1_terms(HR_BAND, w); D = sum(last.(T))[ix, jy]; dvs = T[2][2][ix, jy]; T = nothing; GC.gc()
        Ds = D .+ (ds .- dz)          # same flux code for both routes (stored divF / my dz differ at the box edge cells)
        ig(F) = (qi = m .& isfinite.(F); sum(F[qi] .* dA[qi]) / 1e9)   # qi: q below is captured by this closure
        q = m .& isfinite.(dz) .& isfinite.(ds)
        rmsd = sqrt(mean((ds[q] .- dz[q]) .^ 2)) / sqrt(mean(dz[q] .^ 2))

        # M2 amplitudes and 2D spectra of (u1, v1): power |Û|² + |V̂|²
        t = Dates.value.(S.t .- S.t[1]) ./ 1000
        Gm = hcat(ones(nt), cos.(OMEGA .* t), sin.(OMEGA .* t)); Gp = (Gm' * Gm) \ Gm'
        amp(X) = [m[i, j] ? (c = Gp * X[i, j, :]; complex(c[2], c[3])) : 0.0im for i in 1:nx, j in 1:ny]
        dx = mean(1 ./ pm[ix, jy][m]); dy = mean(1 ./ pn[ix, jy][m]); a = mean(ang[ix, jy][m])
        c1 = NCDataset(d -> median(filter(isfinite, Float64.(d["c"].var[:, :, 1][ix, jy][m]))), winfile("modes10", w))
        fcor = 2 * 7.2921e-5 * sind(median(latg[ix, jy][m])); k1 = sqrt(OMEGA^2 - fcor^2) / c1 / (2π) * 1e5
        kxi = fftfreq(nx, 1 / dx) .* 1e5; keta = fftfreq(ny, 1 / dy) .* 1e5
        ke = fftshift([kx * cos(a) - ky * sin(a) for kx in kxi, ky in keta]); kn = fftshift([kx * sin(a) + ky * cos(a) for kx in kxi, ky in keta])
        taper = [sin(π * (i - 0.5) / nx)^2 * sin(π * (j - 0.5) / ny)^2 for i in 1:nx, j in 1:ny]
        spec(U, V) = abs2.(fftshift(fft(amp(U) .* taper))) .+ abs2.(fftshift(fft(amp(V) .* taper)))
        Sp = [spec(S.U1z, S.V1z), spec(S.U1s, S.V1s), spec(dU, dV)]
        kk = hypot.(ke, kn); low = kk .< 0.5k1; ring = 0.6k1 .< kk .< 1.4k1
        smax = maximum(Sp[1][kk .> 0.15])
        lowp = [sum(s[low]) / sum(Sp[1][low]) for s in Sp]; ringp = [sum(s[ring]) / sum(Sp[1][ring]) for s in Sp]

        txt = joinpath(fig_dir, "velocity_routes_$(HR_BAND)_win$(w).txt")
        open(txt, "w") do io
            for o in (io, stdout)
                println(o, "# two routes to u1, v1 ($HR_BAND, window $w, box h ≥ $(Int(HR_HMIN)) m outside the sponge, $(count(m)) columns x $nt h)")
                println(o, "#   fixed z: u′_z = u − Ū(z_k(t)) (pipeline);  s-level: u′_σ = u − Ū_k;  prediction u1_σ − u1_z ≈ L1 ζ_wave (mean shear x level motion)")
                @printf(o, "check, fixed z here vs stored u_n / v_n:  rel. rms diff u %.3f  v %.3f\n", rrms(S.U1z, S.ust), rrms(S.V1z, S.vst))
                @printf(o, "u1_σ − u1_z  on  L1u ζ_wave:  slope %.2f  R² %.2f\n", βu, Ru)
                @printf(o, "v1_σ − v1_z  on  L1v ζ_wave:  slope %.2f  R² %.2f\n", βv, Rv)
                @printf(o, "rms(u1_σ − u1_z) / rms(u1_z) %.3f,  v %.3f;  speed, box: %.3f\n", rrms(S.U1s, S.U1z), rrms(S.V1s, S.V1z),
                        sqrt(sum(rd[m] .^ 2) / sum(r1[m] .^ 2)))
                @printf(o, "rms speed: u1_z %.2f cm/s, difference %.3f cm/s, prediction %.3f cm/s;  max of the difference map %.2f cm/s\n",
                        100sqrt(mean(r1[m] .^ 2)), 100sqrt(mean(rd[m] .^ 2)), 100sqrt(mean(rp[m] .^ 2)), 100maximum(rd[m]))
                println(o, "flux F1 = H⟨p1 u1⟩ (stored, heave-corrected p1), window mean:")
                @printf(o, "  ∫∇·F1 [GW]: fixed z here %.3f,  stored u_n %.3f,  s-level %.3f;  rms(∇·F1_σ − ∇·F1_z) / rms(∇·F1_z) %.3f\n",
                        ig(dz), ig(dst), ig(ds), rmsd)
                @printf(o, "  ∫∇·F1 pipeline divF (in D1) %.3f\n", ig(dvs))
                @printf(o, "  ∫D1 [GW]: with fixed-z u1 (stored) %.3f,  with s-level u1 %.3f  (change %+.3f)\n", ig(D), ig(Ds), ig(Ds) - ig(D))
                println(o, "M2 spectrum of (u1, v1), power relative to fixed z:")
                for (k, nm) in enumerate(("fixed z", "s-level", "s-level − fixed z"))
                    @printf(o, "  %-18s  k ≈ 0 (|k| < 0.5 k1): %.3f    mode-1 ring (0.6-1.4 k1): %.3f\n", nm, lowp[k], ringp[k])
                end
            end
        end
        CHECK_DIR === nothing || cp(txt, joinpath(CHECK_DIR, basename(txt)); force = true)

        lon = mod.(NCDataset(g -> Float64.(g["lon_rho"][ix, jy]), GRID), 360); lat = NCDataset(g -> Float64.(g["lat_rho"][ix, jy]), GRID)
        fig = Figure(size = (1500, 1000), fontsize = 11)
        Label(fig[0, 1:4], "Two routes to the mode-1 velocity: fixed z (pipeline) vs u′ on the s-levels, $HR_BAND, window $w";
              halign = :left, font = :bold, fontsize = 13)
        Label(fig[1, 1:4], "u′_σ − u′_z = Ū(z_k(t)) − Ū_k ≈ Ū_z ξ (mean shear x level motion ξ = ζ (z + h)/H), predicted u1_σ − u1_z = L1 ζ_wave;  " *
              @sprintf("slope / R²: u %.2f / %.2f, v %.2f / %.2f\n", βu, Ru, βv, Rv) *
              "F1 = H⟨p1 u1⟩ with the stored (heave-corrected) p1;  spectra: |Û1|² + |V̂1|² of the M2 amplitude, log10, relative to the max of (e)";
              halign = :left, justification = :left, fontsize = 10, color = :gray35)
        sm(ax, X, cm, cr) = surface!(ax, lon, lat, zeros(nx, ny); color = ifelse.(m, X, NaN), shading = NoShading, colormap = cm, colorrange = cr)
        rl = 100 * quantile(rd[m], 0.995)
        dl = 25.0; ddl = 1e3 * quantile(abs.(ds[q] .- dz[q]), 0.99)
        ax1 = Axis(fig[2, 1]; title = "(a) rms(u1_σ − u1_z), speed", titlealign = :left, aspect = DataAspect(), ylabel = "lat")
        h1 = sm(ax1, 100 .* rd, :amp, (0, rl))
        ax2 = Axis(fig[2, 2]; title = "(b) predicted: rms |L1 ζ_wave|", titlealign = :left, aspect = DataAspect())
        sm(ax2, 100 .* rp, :amp, (0, rl))
        ax3 = Axis(fig[2, 3]; title = @sprintf("(c) ∇·F1, fixed z: %.2f GW", ig(dz)), titlealign = :left, aspect = DataAspect())
        h3 = sm(ax3, 1e3 .* dz, :balance, (-dl, dl))
        ax4 = Axis(fig[2, 4]; title = @sprintf("(d) ∇·F1, s-level − fixed z: %+.3f GW", ig(ds) - ig(dz)), titlealign = :left, aspect = DataAspect())
        h4 = sm(ax4, 1e3 .* (ds .- dz), :balance, (-ddl, ddl))
        Colorbar(fig[3, 1:2], h1; vertical = false, label = "cm s⁻¹", flipaxis = false, width = Relative(0.6))
        Colorbar(fig[3, 3], h3; vertical = false, label = "mW m⁻²", flipaxis = false)
        Colorbar(fig[3, 4], h4; vertical = false, label = "mW m⁻² (own scale)", flipaxis = false)
        θ = range(0, 2π, 200); local hs
        for (k, tt) in enumerate(("(e) fixed z", "(f) s-level", "(g) s-level − fixed z"))
            ax = Axis(fig[4, k]; title = @sprintf("%s: k≈0 ×%.2f, ring ×%.3f", tt, lowp[k], ringp[k]), titlealign = :left, aspect = DataAspect(),
                      xlabel = "k east (cyc / 100 km)", ylabel = k == 1 ? "k north (cyc / 100 km)" : "", limits = (-2, 2, -2, 2))
            hs = surface!(ax, ke, kn, zeros(nx, ny); color = log10.(Sp[k] ./ smax), shading = NoShading, colormap = :viridis, colorrange = (-4, 0))
            lines!(ax, k1 .* cos.(θ), k1 .* sin.(θ); color = :white, linestyle = :dash)
            lines!(ax, 0.5k1 .* cos.(θ), 0.5k1 .* sin.(θ); color = :white, linestyle = :dot)
        end
        Colorbar(fig[5, 1:3], hs; vertical = false, label = "log10 power", flipaxis = false, width = Relative(0.5))
        ax = Axis(fig[4, 4]; title = "(h) u1_σ − u1_z vs L1 ζ_wave (hourly)", titlealign = :left, xlabel = "L1 ζ_wave (cm s⁻¹)", ylabel = "u1_σ − u1_z (cm s⁻¹)")
        idx = findall(m)[1:max(1, count(m) ÷ 3000):end]
        for (Y, X, c, l) in ((dU, PU, (:black, 0.15), "u"), (dV, PV, (:tomato, 0.15), "v"))
            scatter!(ax, 100 .* vec([X[I, n] for I in idx, n in 1:nt]), 100 .* vec([Y[I, n] for I in idx, n in 1:nt]); markersize = 1.5, color = c, label = l)
        end
        r = 100 * maximum(abs, vcat(pv(PU), pv(PV))); lines!(ax, [-r, r], [-r, r]; color = :gray40, linestyle = :dash, label = "1 : 1")
        axislegend(ax; position = :lt, framevisible = false)
        savefig("velocity_routes_$(HR_BAND)_win$(w).png", fig)
    end
    vr_plot()

elseif HR_STAGE == "plotp"
    # same layout as heave_routes.jl (pressure), one figure per component: M2 maps of u1_z, u1_z + L1 ζ_wave, u1_σ,
    # (c) − (b); their 2D spectra; hourly u1_σ − u1_z vs L1 ζ_wave
    include("/home/hchen54/internalwave_julia/wave_meanflow/mode1_fft.jl")
    function vr_plot_p(comp = "u"; w = HR_WIN)
        S = deserialize(vr_file(mean_root)); ix, jy = S.box; nx, ny = length(ix), length(jy); m = S.ok
        Z, Sg, L = comp == "u" ? (S.U1z, S.U1s, S.L1u) : (S.V1z, S.V1s, S.L1v)
        Z = 100 .* Z; Sg = 100 .* Sg; Ph = 100 .* L .* S.ζw                 # cm/s
        routes = ["fixed z (no correction)" => Z, "fixed z + L1 ζ_wave" => Z .+ Ph, "s-level $(comp)′_σ" => Sg]
        pv(X) = vec(X[repeat(m, 1, 1, size(X, 3))])
        rrms(a, b) = sqrt(sum(abs2, pv(a) .- pv(b)) / sum(abs2, pv(b)))
        function reg(y, x)
            yv, xv = pv(y), pv(x); β = sum(yv .* xv) / sum(xv .^ 2)
            β, 1 - sum(abs2, yv .- β .* xv) / sum(abs2, yv .- mean(yv))
        end
        βd, Rd = reg(Sg .- Z, Ph)
        βs, Rs = reg(Sg, Z .+ Ph)

        t = Dates.value.(S.t .- S.t[1]) ./ 1000
        Gm = hcat(ones(length(t)), cos.(OMEGA .* t), sin.(OMEGA .* t)); Gp = (Gm' * Gm) \ Gm'
        amp(X) = [m[i, j] ? (c = Gp * X[i, j, :]; complex(c[2], c[3])) : 0.0im for i in 1:nx, j in 1:ny]
        A = [amp(X) for (_, X) in routes]
        h, pm, pn, ang, latg = NCDataset(g -> (Float64.(g["h"][:, :]), Float64.(g["pm"][:, :]), Float64.(g["pn"][:, :]),
                                               Float64.(g["angle"][:, :]), Float64.(g["lat_rho"][:, :])), GRID)
        dx = mean(1 ./ pm[ix, jy][m]); dy = mean(1 ./ pn[ix, jy][m]); a = mean(ang[ix, jy][m])
        c1 = NCDataset(d -> median(filter(isfinite, Float64.(d["c"].var[:, :, 1][ix, jy][m]))), winfile("modes10", w))
        fcor = 2 * 7.2921e-5 * sind(median(latg[ix, jy][m])); k1 = sqrt(OMEGA^2 - fcor^2) / c1 / (2π) * 1e5
        kxi = fftfreq(nx, 1 / dx) .* 1e5; keta = fftfreq(ny, 1 / dy) .* 1e5
        ke = fftshift([kx * cos(a) - ky * sin(a) for kx in kxi, ky in keta]); kn = fftshift([kx * sin(a) + ky * cos(a) for kx in kxi, ky in keta])
        taper = [sin(π * (i - 0.5) / nx)^2 * sin(π * (j - 0.5) / ny)^2 for i in 1:nx, j in 1:ny]
        Sp = [abs2.(fftshift(fft(X .* taper))) for X in A]
        kk = hypot.(ke, kn); low = kk .< 0.5k1; ring = 0.6k1 .< kk .< 1.4k1
        smax = maximum(Sp[1][kk .> 0.15])
        lowp = [sum(s[low]) / sum(Sp[1][low]) for s in Sp]; ringp = [sum(s[ring]) / sum(Sp[1][ring]) for s in Sp]

        txt = joinpath(fig_dir, "velocity_routes_p_$(comp)_$(HR_BAND)_win$(w).txt")
        open(txt, "w") do io
            for o in (io, stdout)
                println(o, "# two routes to $(comp)1 ($HR_BAND, window $w, box h ≥ $(Int(HR_HMIN)) m outside the sponge, $(count(m)) columns x $(size(Z, 3)) h)")
                @printf(o, "%s1_σ − %s1_z on L1 ζ_wave:   slope %.2f  R² %.2f\n", comp, comp, βd, Rd)
                @printf(o, "%s1_σ on %s1_z + L1 ζ_wave:   slope %.2f  R² %.2f\n", comp, comp, βs, Rs)
                @printf(o, "rel. rms diff %s1_σ vs %s1_z + L1 ζ %.3f,  vs %s1_z %.3f\n", comp, comp, rrms(Sg, Z .+ Ph), comp, rrms(Sg, Z))
                @printf(o, "rms: %s1_z %.3f cm/s, L1 ζ_wave %.4f cm/s, %s1_σ %.3f cm/s\n", comp, sqrt(mean(abs2, pv(Z))), sqrt(mean(abs2, pv(Ph))), comp, sqrt(mean(abs2, pv(Sg))))
                println(o, "M2 spectrum, power relative to 'fixed z (no correction)':")
                for (q, (nm, _)) in enumerate(routes)
                    @printf(o, "  %-26s  k ≈ 0 (|k| < 0.5 k1): %.3f    mode-1 ring (0.6-1.4 k1): %.3f\n", nm, lowp[q], ringp[q])
                end
            end
        end
        CHECK_DIR === nothing || cp(txt, joinpath(CHECK_DIR, basename(txt)); force = true)

        lon = mod.(NCDataset(g -> Float64.(g["lon_rho"][ix, jy]), GRID), 360); lat = NCDataset(g -> Float64.(g["lat_rho"][ix, jy]), GRID)
        fig = Figure(size = (1500, 820), fontsize = 11)
        Label(fig[0, 1:5], "Two routes to the mode-1 velocity $(comp)1: fixed z plus the heave (pipeline + L1 ζ) vs $(comp)′ on the s-levels, $HR_BAND, window $w";
              halign = :left, font = :bold, fontsize = 13)
        Label(fig[1, 1:5], "row 1: Re $(uppercase(comp))1, the M2 amplitude of $(comp)1 (cm s⁻¹);  row 2: log10 of its 2D power, one scale (relative to the max of (a));  " *
              "dashed ring: mode-1 wavenumber, dotted: 0.5 k1\n" *
              "$(comp)′_σ − $(comp)′_z = Ū_z ξ,  ξ = ζ (z + h)/H  ->  $(comp)1_σ − $(comp)1_z ≈ L1 ζ_wave,  L1 = (1/H) ∫ Ū_z (z + h)/H φ1 dz;   " *
              @sprintf("%s1_σ − %s1_z on L1 ζ_wave: slope %.2f, R² %.2f;   %s1_σ on %s1_z + L1 ζ_wave: slope %.2f, R² %.2f", comp, comp, βd, Rd, comp, comp, βs, Rs);
              halign = :left, justification = :left, fontsize = 10, color = :gray35)
        lim = 0.8 * maximum(abs, real.(A[1][m]))
        θ = range(0, 2π, 200)
        tl = [("(a) fixed z, no correction", "(e) k ≈ 0 power ×1.00"),
              ("(b) fixed z + L1 ζ_wave", @sprintf("(f) k ≈ 0 power ×%.2f", lowp[2])),
              ("(c) s-level $(comp)′_σ", @sprintf("(g) k ≈ 0 power ×%.2f", lowp[3]))]
        local hm, hs
        for q in 1:3
            ax = Axis(fig[2, q]; title = tl[q][1], titlealign = :left, aspect = DataAspect(), xlabel = "lon", ylabel = q == 1 ? "lat" : "")
            hm = surface!(ax, lon, lat, zeros(nx, ny); color = ifelse.(m, real.(A[q]), NaN), shading = NoShading, colormap = :balance, colorrange = (-lim, lim))
            q > 1 && hideydecorations!(ax; ticks = false, ticklabels = false)
            ax2 = Axis(fig[3, q]; title = tl[q][2], titlealign = :left, aspect = DataAspect(), xlabel = "k east (cyc / 100 km)",
                       ylabel = q == 1 ? "k north (cyc / 100 km)" : "", limits = (-2, 2, -2, 2))
            hs = surface!(ax2, ke, kn, zeros(nx, ny); color = log10.(Sp[q] ./ smax), shading = NoShading, colormap = :viridis, colorrange = (-3, 0))
            lines!(ax2, k1 .* cos.(θ), k1 .* sin.(θ); color = :white, linestyle = :dash)
            lines!(ax2, 0.5k1 .* cos.(θ), 0.5k1 .* sin.(θ); color = :white, linestyle = :dot)
        end
        ax = Axis(fig[2, 4]; title = "(d) (c) − (b)", titlealign = :left, aspect = DataAspect(), xlabel = "lon")
        surface!(ax, lon, lat, zeros(nx, ny); color = ifelse.(m, real.(A[3] .- A[2]), NaN), shading = NoShading, colormap = :balance, colorrange = (-lim, lim))
        hideydecorations!(ax; ticks = false, ticklabels = false)
        Colorbar(fig[2, 5], hm; label = "Re $(uppercase(comp))1 (cm s⁻¹)")
        ax = Axis(fig[3, 4]; title = "(h) $(comp)1_σ − $(comp)1_z vs L1 ζ_wave (hourly)", titlealign = :left,
                  xlabel = "L1 ζ_wave (cm s⁻¹)", ylabel = "$(comp)1_σ − $(comp)1_z (cm s⁻¹)")
        idx = findall(m)[1:max(1, count(m) ÷ 4000):end]
        xs = vec([Ph[I, n] for I in idx, n in 1:size(Ph, 3)]); ys = vec([Sg[I, n] - Z[I, n] for I in idx, n in 1:size(Ph, 3)])
        scatter!(ax, xs, ys; markersize = 1.5, color = (:black, 0.15))
        r = maximum(abs, xs); lines!(ax, [-r, r], [-r, r]; color = :tomato, linewidth = 1.5, label = "1 : 1")
        axislegend(ax; position = :lt, framevisible = false)
        Colorbar(fig[3, 5], hs; label = "log10 power")
        savefig("velocity_routes_p_$(comp)_$(HR_BAND)_win$(w).png", fig)
    end
    foreach(vr_plot_p, ("u", "v"))
end
