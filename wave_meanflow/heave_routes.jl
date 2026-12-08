#= heave_routes.jl
Two routes to the internal-tide pressure: does "ρ′ on the s-levels" give the same p1 as "ρ′ at fixed z minus the heave"?

The s-levels of ROMS (Vtransform 2) move by δz_k = ζ′ (1 + z0_k) = ζ′ (z + h)/H, the same as the barotropic heave of the
water column. So the two definitions of the wave density differ, to first order, by exactly that heave:
  fixed z   ρ′_z(t, k) = ρ(t, k) − ρ̄(z_k(t))      (the pipeline, step 5: the mean interpolated to the record's depth)
  s-level   ρ′_σ(t, k) = ρ(t, k) − ρ̄_k           (same s-index, no interpolation)
  ρ′_z − ρ′_σ = ρ̄_k − ρ̄(z_k(t)) ≈ −∂ρ̄/∂z δz_k = ρ′_heave   ->   p1_z − p1_σ ≈ K1 ζ_wave   (p1 of ρ′_heave, heave_K)
so  p1_σ ≈ p1_z − K1 ζ_wave = the stored, heave-corrected p_n (WMF_P_HEAVE = 1).

Test, one window WMF_HEAVE_WIN (default 5), FFT box of mode1_fft.jl (h ≥ 1000 m outside the sponge):
  stage "compute" (includes wave_mean_flow.jl with no steps): for every hourly record of windows w-2..w+2 (filter margin),
    in-situ density rhoi of the his file -> ρ′_z and ρ′_σ (same "interp" background in time as the pipeline) ->
    hydrostatic p′ from the free surface -> mode-1 projection with φ1 of window w and the record's Hz, depth mean removed
    -> bp9_15 filtfilt in time -> records of window w. Saved with the stored p_n (mode 1), zeta_wave_bp9_15 and K1.
  stage "plot" (includes mode1_fft.jl): regressions and the M2 maps / 2D spectra of
    p1_z (fixed z, no correction),  p1_z − K1 ζ_wave (stored),  p1_σ (s-level).
  Here the projection is taken before the filter (both linear; the pipeline filters p_wave first, then projects with the
  Hz of the output record: a difference of O(ζ/H)); "p1_z, here" vs "stored + K1 ζ" checks that.

  WMF_RUN=design_1124_hycom_detide_2700 WMF_HR_STAGE=compute julia --project=. wave_meanflow/heave_routes.jl  (compute node, ~32 GB)
  WMF_RUN=design_1124_hycom_detide_2700 WMF_PLOT_MASK=h200_sp37 WMF_HR_STAGE=plot julia --project=. wave_meanflow/heave_routes.jl
-> mean_root/heave_routes/heave_routes_bp9_15_win<w>.jls;  fig_dir/heave_routes_bp9_15_win<w>.png / .txt
=#
using Serialization, Printf, Dates, Statistics
const HR_STAGE = get(ENV, "WMF_HR_STAGE", "compute")
const HR_WIN = parse(Int, get(ENV, "WMF_HEAVE_WIN", "5"))
const HR_BAND = "bp9_15"
const HR_HMIN = 1000.0
hr_file(root) = joinpath(root, "heave_routes", "heave_routes_$(HR_BAND)_win$(lpad(HR_WIN, 3, '0')).jls")

if HR_STAGE == "compute"
    ENV["WMF_STEPS"] = "0"
    include("/home/hchen54/internalwave_julia/wave_meanflow/wave_mean_flow.jl")   # setup only: win, mean_root, helpers

    # p1 of one record from a wave density x (nx, ny, N) on its s-levels: hydrostatic p′ (0 at the free surface), depth
    # mean removed with the record's Hz, projected on φ1: (1/H) Σ (p′ − ⟨p′⟩) φ1 Hz
    function p1_of!(out, x, ζ, h, dz0, φ1, ok; g = 9.81)
        nx, ny, N = size(x)
        @inbounds for j in 1:ny, i in 1:nx
            ok[i, j] || (out[i, j] = 0.0; continue)
            H = ζ[i, j] + h[i, j]; top = 0.0; sp = 0.0; spf = 0.0; sf = 0.0
            for k in N:-1:1
                Hz = H * dz0[i, j, k]; dp = g * x[i, j, k] * Hz
                p = top + 0.5dp; top += dp
                sp += p * Hz; spf += p * φ1[i, j, k] * Hz; sf += φ1[i, j, k] * Hz
            end
            out[i, j] = (spf - sp / H * sf) / H
        end
        return out
    end

    function hr_compute(w = HR_WIN)
        band = only(filter(b -> b.name == HR_BAND, BANDS))
        hg = NCDataset(g -> Float64.(g["h"][:, :]), grid_file)
        sp = NCDataset(d -> (d["sponge"][:, :] .== 1) .| (d["edge"][:, :] .== 1), joinpath(mean_root, "mask", "mask_h200_sp$(cfg.sponge).nc"))
        okf = .!sp .& (hg .>= HR_HMIN)
        I = findall(okf); i1, i2 = extrema(getindex.(I, 1)); j1, j2 = extrema(getindex.(I, 2))
        ix, jy = i1:i2, j1:j2; nx, ny = length(ix), length(jy); ok = okf[ix, jy]
        own = wave_owner(win); ws = max(1, w - 2):min(win.nwin, w + 2)
        recs = findall(in(ws), own); rw = findall(==(w), own[recs])          # records used; window w among them
        @printf("box %d x %d, windows %s, %d records (window %d: %d)\n", nx, ny, ws, length(recs), w, length(rw))

        G = wave_grid(win, data_folder, mean_root, "rho", grid_file)          # h, z0, dz0, ζ(t), ζbar (full fields)
        h = Float64.(G.h[ix, jy]); z0 = G.z0[ix, jy, :]; dz0 = G.dz0[ix, jy, :]; N = size(z0, 3); rho0 = G.rho0
        wts = bg_weights(win, "interp")
        wneed = sort(unique(vcat([[wts[n][1], wts[n][2]] for n in recs]...)))
        mfile(nm, v) = window_file(joinpath(mean_root, nm), nm, v, win.t0[v])
        xbar = Dict(v => NCDataset(d -> d["rhoi_window"].var[ix, jy, :, 1], mfile("rhoi_window", v)) for v in wneed)
        zbar = Dict(v => G.ζbar[v][ix, jy] .+ (G.ζbar[v][ix, jy] .+ G.h[ix, jy]) .* z0 for v in wneed)
        φ1 = NCDataset(d -> Float64.(d["phi"].var[ix, jy, :, 1]), mfile("modes10", w))
        okc = ok .& [all(isfinite, view(φ1, i, j, :)) for i in 1:nx, j in 1:ny]

        P1z = zeros(nx, ny, length(recs)); P1s = similar(P1z)
        bgz = Array{Float32}(undef, nx, ny, N); bg2 = similar(bgz); rbuf = similar(bgz); x = similar(bgz)
        out = zeros(nx, ny); t0 = time(); done = 0
        pos = Dict(n => q for (q, n) in enumerate(recs))
        for (fi, rr) in records_by_file(win.td)
            rr = [(k, n) for (k, n) in rr if haskey(pos, n)]; isempty(rr) && continue
            ks = first.(rr); kr = minimum(ks):maximum(ks)
            blk = NCDataset(d -> read_his_block(d, "rhoi", ix, jy, kr), joinpath(data_folder, win.td.files[fi]))
            for (k, n) in rr
                ζ = G.ζ[ix, jy, n]
                ρ = record_of(blk, "rhoi", k - first(kr) + 1, rbuf, ζ, G.h[ix, jy], z0, rho0)
                w1, w2, a = wts[n]
                # fixed z: the mean profile at the record's depths (wave_series_tile)
                bg_at_depth!(bgz, ζ, G.h[ix, jy], z0, zbar[w1], xbar[w1])
                a > 0 && (bg_at_depth!(bg2, ζ, G.h[ix, jy], z0, zbar[w2], xbar[w2]); bgz .= (1 - a) .* bgz .+ a .* bg2)
                x .= ρ .- bgz
                P1z[:, :, pos[n]] = p1_of!(out, x, ζ, h, dz0, φ1, okc)
                # s-level: the mean of the same s-index, no interpolation
                x .= ρ .- ((1 - a) .* xbar[w1] .+ a .* xbar[w2])
                P1s[:, :, pos[n]] = p1_of!(out, x, ζ, h, dz0, φ1, okc)
                done += 1
            end
            blk = nothing
            done % 40 < 4 && @printf("  %d / %d records, %.0f s\n", done, length(recs), time() - t0)
        end
        P1z = band_filter(P1z, band)[:, :, rw]; P1s = band_filter(P1s, band)[:, :, rw]

        # stored (heave-corrected) p1, ζ_wave and K1 of window w
        pst = NCDataset(d -> Float64.(d["p_n"].var[ix, jy, 1, :]), mfile("p_n_$HR_BAND", w))
        ζw = NCDataset(d -> Float64.(d["zeta_wave_$HR_BAND"].var[ix, jy, :]), mfile("zeta_wave_$HR_BAND", w))
        ρw = NCDataset(d -> d["rhoi_window"].var[ix, jy, :, 1], mfile("rhoi_window", w))
        K1 = Float64.(heave_K(ρw, G.ζbar[w][ix, jy], G.h[ix, jy], z0, dz0, reshape(Float32.(φ1), nx, ny, N, 1))[:, :, 1])
        size(pst, 3) == length(rw) || error("stored p_n has $(size(pst, 3)) records, window $w here $(length(rw))")
        f = hr_file(mean_root); mkpath(dirname(f))
        serialize(f, (; box = (ix, jy), ok = okc, P1z, P1s, pst, ζw, K1, t = win.td.tdate[recs[rw]]))
        println("saved ", f)
    end
    hr_compute()

elseif HR_STAGE == "plot"
    include("/home/hchen54/internalwave_julia/wave_meanflow/mode1_fft.jl")   # winfile, fftc-style helpers, savefig, GRID
    function hr_plot(w = HR_WIN)
        S = deserialize(hr_file(mean_root)); ix, jy = S.box; nx, ny = length(ix), length(jy); m = S.ok
        Ph = S.K1 .* S.ζw                                     # p1 of the barotropic heave
        routes = ["fixed z (no correction)" => S.P1z, "fixed z − K1 ζ_wave" => S.P1z .- Ph, "s-level ρ′_σ" => S.P1s]
        pv(X) = vec(X[repeat(m, 1, 1, size(X, 3))])
        rrms(a, b) = sqrt(sum(abs2, pv(a) .- pv(b)) / sum(abs2, pv(b)))
        function reg(y, x)                                    # y = β x: slope, R²
            yv, xv = pv(y), pv(x); β = sum(yv .* xv) / sum(xv .^ 2)
            β, 1 - sum(abs2, yv .- β .* xv) / sum(abs2, yv .- mean(yv))
        end
        stored_raw = S.pst .+ Ph
        βd, Rd = reg(S.P1z .- S.P1s, Ph)
        βs, Rs = reg(S.P1s, S.P1z .- Ph)

        # M2 amplitude of each route (mean + cos + sin fit) and its 2D spectrum (as mode1_fft.jl)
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

        txt = joinpath(fig_dir, "heave_routes_$(HR_BAND)_win$(w).txt")
        open(txt, "w") do io
            for o in (io, stdout)
                println(o, "# two routes to p1 ($HR_BAND, window $w, box h ≥ $(Int(HR_HMIN)) m outside the sponge, $(count(m)) columns x $(size(S.P1z, 3)) h)")
                println(o, "#   fixed z: ρ′_z = ρ − ρ̄(z_k(t)) (pipeline);  s-level: ρ′_σ = ρ − ρ̄_k (same s-index);  heave: K1 ζ_wave")
                @printf(o, "check, p1_z here vs stored + K1 ζ (pipeline order of filter / projection):  rel. rms diff %.3f\n", rrms(S.P1z, stored_raw))
                @printf(o, "p1_z − p1_σ  on  K1 ζ_wave:              slope %.2f  R² %.2f   (the route difference IS the heave)\n", βd, Rd)
                @printf(o, "p1_σ  on  p1_z − K1 ζ_wave:              slope %.2f  R² %.2f\n", βs, Rs)
                @printf(o, "rel. rms diff  p1_σ vs p1_z − K1 ζ (here) %.3f,  vs stored p1 %.3f,  vs p1_z (uncorrected) %.3f\n",
                        rrms(S.P1s, S.P1z .- Ph), rrms(S.P1s, S.pst), rrms(S.P1s, S.P1z))
                @printf(o, "rms: p1_z %.2f Pa, K1 ζ_wave %.2f Pa, p1_σ %.2f Pa\n", sqrt(mean(abs2, pv(S.P1z))), sqrt(mean(abs2, pv(Ph))), sqrt(mean(abs2, pv(S.P1s))))
                println(o, "M2 spectrum of P1, power relative to 'fixed z (no correction)':")
                for (q, (nm, _)) in enumerate(routes)
                    @printf(o, "  %-26s  k ≈ 0 (|k| < 0.5 k1): %.3f    mode-1 ring (0.6-1.4 k1): %.3f\n", nm, lowp[q], ringp[q])
                end
            end
        end
        CHECK_DIR === nothing || cp(txt, joinpath(CHECK_DIR, basename(txt)); force = true)

        # figure: M2 amplitude maps (row 1) and their spectra (row 2), one column per route, + difference
        lon = mod.(NCDataset(g -> Float64.(g["lon_rho"][ix, jy]), GRID), 360); lat = NCDataset(g -> Float64.(g["lat_rho"][ix, jy]), GRID)
        fig = Figure(size = (1500, 820), fontsize = 11)
        Label(fig[0, 1:5], "Two routes to the mode-1 pressure: fixed z minus the heave (pipeline) vs ρ′ on the s-levels, $HR_BAND, window $w";
              halign = :left, font = :bold, fontsize = 13)
        Label(fig[1, 1:5], "row 1: Re P1, the M2 amplitude of p1 (Pa);  row 2: log10 of its 2D power, one scale (relative to the max of (a));  " *
              "dashed ring: mode-1 wavenumber, dotted: 0.5 k1\n" *
              @sprintf("p1_z − p1_σ on K1 ζ_wave: slope %.2f, R² %.2f;   p1_σ on p1_z − K1 ζ_wave: slope %.2f, R² %.2f", βd, Rd, βs, Rs);
              halign = :left, justification = :left, fontsize = 10, color = :gray35)
        lim = 0.8 * maximum(abs, real.(A[1][m]))
        θ = range(0, 2π, 200)
        tl = [("(a) fixed z, no correction", "(e) k ≈ 0 power ×1.00"),
              ("(b) fixed z − K1 ζ_wave", @sprintf("(f) k ≈ 0 power ×%.2f", lowp[2])),
              ("(c) s-level ρ′_σ", @sprintf("(g) k ≈ 0 power ×%.2f", lowp[3]))]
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
        Colorbar(fig[2, 5], hm; label = "Re P1 (Pa)")
        # (e) route difference against the heave, hourly, subsampled columns
        ax = Axis(fig[3, 4]; title = "(h) p1_z − p1_σ vs K1 ζ_wave (hourly)", titlealign = :left, xlabel = "K1 ζ_wave (Pa)", ylabel = "p1_z − p1_σ (Pa)")
        idx = findall(m)[1:max(1, count(m) ÷ 4000):end]
        xs = vec([Ph[I, n] for I in idx, n in 1:size(Ph, 3)]); ys = vec([S.P1z[I, n] - S.P1s[I, n] for I in idx, n in 1:size(Ph, 3)])
        scatter!(ax, xs, ys; markersize = 1.5, color = (:black, 0.15))
        r = maximum(abs, xs); lines!(ax, [-r, r], [-r, r]; color = :tomato, linewidth = 1.5, label = "1 : 1")
        axislegend(ax; position = :lt, framevisible = false)
        Colorbar(fig[3, 5], hs; label = "log10 power")
        savefig("heave_routes_$(HR_BAND)_win$(w).png", fig)
    end
    hr_plot()
end
