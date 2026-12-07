#= mode1_heave.jl
Test of the barotropic-heave leak into p1, one window (mode1_leak.jl found that the large-scale part of p1 tracks p_bt
with a fixed α ≈ −6e-4 and makes the stripes of D1).
The s-levels are not the cause: step 5 takes ρ′ at fixed depth (bg_at_depth!, wave_bands.jl). The candidate is real:
the barotropic tide lifts the whole column by η0(z) = ζ (z + h) / H (vertical velocity linear from the bottom), so the
mean density profile is heaved at fixed z:
  ρ′_heave = −∂ρ̄/∂z η0,   p′_heave(z) = g ∫_z^0 ρ′_heave dz′ = ζ P̂(z),   P̂(z) = (g/H) ∫_z^0 (−∂ρ̄/∂z′)(z′ + h) dz′
Not depth-uniform, so p_bc keeps it (mode 0 here is φ0 = 1, exact only to O(N²H/g); the exact free-surface mode 0
would hold it). Its mode-1 part:
  p1_heave(t) = K1 ζ_wave(t),   K1 = (1/H) ∫ P̂ φ1 dz     (φ1 has zero depth mean, so the depth mean of P̂ drops out)
ρ̄ = rhoi_window, the in-situ density p_wave is built from (−∂ρ̄/∂z includes compressibility, ρ0 g/c² ≈ 4e-6 s⁻² as
large as the deep N²); K1 from the TEOS-10 N² (ρ0 N²/g, no compressibility) printed for comparison.
In the FFT box of mode1_fft.jl, every hourly record of window WMF_HEAVE_WIN (default 5):
  - regression of p1 and of its large-scale part p1_L (as mode1_leak.jl) on p1_heave: slope (1 = fully explained), R²
  - F1 = H⟨p1 u1⟩ with p1 − p1_heave and with p1 − p1_L: stripe amplitude of ∇·F at k_s and share of the D1 stripe,
    ∫D1 over the box
  WMF_RUN=design_1124_hycom_detide_2700 WMF_PLOT_MASK=h200_sp37 julia --project=. wave_meanflow/mode1_heave.jl
-> fft_mode1_heave_<band>_win<w>.txt, fft_mode1_heave_<band>_win<w>.png
=#
include("/home/hchen54/internalwave_julia/wave_meanflow/mode1_fft.jl")   # winfile, d1_terms, helpers of wave_mean_plotting.jl
include("/home/hchen54/internalwave_julia/wave_meanflow/mode_projection.jl")   # s_stretch

const HIS1 = BASE * "$RUN/after_joint/" * first(filter(f -> startswith(f, "roms_his."), readdir(BASE * "$RUN/after_joint")))
const WH = parse(Int, get(ENV, "WMF_HEAVE_WIN", "5"))

# P̂ (per unit ζ, Pa m⁻¹) on the rho levels of one column from a profile q = −∂ρ̄/∂z [kg m⁻⁴]; levels bottom (1) to top (N)
function heave_profile(q, zr, Hz, h, H; g = 9.81)
    N = length(q); P = similar(q); top = 0.0
    for k in N:-1:1
        d = g * q[k] * (zr[k] + h) / H * Hz[k]
        P[k] = top + 0.5d; top += d
    end
    return P
end

# −∂ρ/∂z on the rho levels: centred, one-sided at the ends
function mdrdz(r, zr)
    N = length(r); q = similar(r)
    q[1] = -(r[2] - r[1]) / (zr[2] - zr[1]); q[N] = -(r[N] - r[N-1]) / (zr[N] - zr[N-1])
    for k in 2:N-1; q[k] = -(r[k+1] - r[k-1]) / (zr[k+1] - zr[k-1]); end
    return q
end

function heave_main(band = BAND, w = WH)
    h, pm, pn, ang, latg, lon, lat = NCDataset(g -> (Float64.(g["h"][:, :]), Float64.(g["pm"][:, :]), Float64.(g["pn"][:, :]),
        Float64.(g["angle"][:, :]), Float64.(g["lat_rho"][:, :]), mod.(Float64.(g["lon_rho"][:, :]), 360), Float64.(g["lat_rho"][:, :])), GRID)
    mf = joinpath(mean_root, "mask", "mask_$MASK_TAG.nc")
    sp, dA = NCDataset(d -> ((d["sponge"][:, :] .== 1) .| (d["edge"][:, :] .== 1), Float64.(d["dA"][:, :])), mf)
    ok = .!sp .& (h .>= HMIN_FFT)
    I = findall(ok); i1, i2 = extrema(getindex.(I, 1)); j1, j2 = extrema(getindex.(I, 2))
    box = (i1:i2, j1:j2); nx, ny = length(box[1]), length(box[2]); m = ok[box...]
    dx = mean(1 ./ pm[box...][m]); dy = mean(1 ./ pn[box...][m]); a = mean(ang[box...][m])
    c1 = NCDataset(d -> median(filter(isfinite, Float64.(d["c"].var[:, :, 1][box...][m]))), winfile("modes10", w))
    fcor = 2 * 7.2921e-5 * sind(median(latg[box...][m]))
    k1 = sqrt(OMEGA^2 - fcor^2) / c1 / (2π) * 1e5
    kxi = fftfreq(nx, 1 / dx) .* 1e5; keta = fftfreq(ny, 1 / dy) .* 1e5
    lowk = [hypot(kx, ky) < 0.5k1 for kx in kxi, ky in keta]
    taper = [sin(π * (i - 0.5) / nx)^2 * sin(π * (j - 0.5) / ny)^2 for i in 1:nx, j in 1:ny]
    kes = fftshift([kx * cos(a) - ky * sin(a) for kx in kxi, ky in keta]); kns = fftshift([kx * sin(a) + ky * cos(a) for kx in kxi, ky in keta])
    LPm = real.(ifft(fft(Float64.(m)) .* lowk)); LPm[LPm .< 0.05] .= NaN
    lp(X) = real.(ifft(fft(ifelse.(m, X, 0.0)) .* lowk)) ./ LPm
    zf(X) = ifelse.(m .& isfinite.(X), X, 0.0)
    coef(F) = fftshift(fft(complex.(zf(F)) .* taper))
    pmb, pnb, hb = pm[box...], pn[box...], h[box...]

    # ---- K1 per column (window-mean levels)
    rho0 = NCDataset(d -> Float64(d.attrib["rho0"]), HIS1); g = 9.81
    ζbar = NCDataset(ds -> Float64.(ds["zeta_window"].var[:, :, 1][box...]), winfile("zeta_window", w))
    z0r, dz0 = s_stretch(HIS1, hb)
    ρi = NCDataset(ds -> Float64.(ds["rhoi_window"].var[box..., :, 1]), winfile("rhoi_window", w))
    N2 = NCDataset(ds -> Float64.(ds["N2"].var[box..., :, 1]), winfile("N2", w))
    φ1 = NCDataset(ds -> Float64.(ds["phi"].var[box..., :, 1]), winfile("modes10", w))
    K1 = fill(NaN, nx, ny); K1n = fill(NaN, nx, ny); Ns = size(ρi, 3)
    for j in 1:ny, i in 1:nx
        m[i, j] || continue
        H = hb[i, j] + ζbar[i, j]
        zr = ζbar[i, j] .+ H .* z0r[i, j, :]; Hz = H .* dz0[i, j, :]
        φ = φ1[i, j, :]; all(isfinite, φ) || continue
        Pi = heave_profile(mdrdz(ρi[i, j, :], zr), zr, Hz, hb[i, j], H)
        Pn = heave_profile(rho0 / g .* 0.5 .* (N2[i, j, 1:Ns] .+ N2[i, j, 2:Ns+1]), zr, Hz, hb[i, j], H)
        K1[i, j] = sum(Pi .* φ .* Hz) / H; K1n[i, j] = sum(Pn .* φ .* Hz) / H
    end
    ρi = N2 = φ1 = nothing

    # ---- p1, u1, v1, ζ_wave, p_bt of the window
    p = NCDataset(ds -> Float64.(ds["p_n"].var[box..., 1, :]), winfile("p_n_$band", w))
    u = NCDataset(ds -> Float64.(ds["u_n"].var[box..., 1, :]), winfile("u_n_$band", w))
    v = NCDataset(ds -> Float64.(ds["v_n"].var[box..., 1, :]), winfile("v_n_$band", w))
    ζw = NCDataset(ds -> Float64.(ds["zeta_wave_$band"].var[box..., :]), winfile("zeta_wave_$band", w))
    pb = NCDataset(ds -> Float64.(ds["p_bt_$band"].var[box..., :]), winfile("p_bt_$band", w))
    H = hb .+ ζbar; nt = size(p, 3)
    s = zeros(12)                    # regression sums: p1 on heave (1-3), p1_L on heave (4-6), p1 on p_bt (7-9)
    Fx = zeros(nx, ny, 3); Fy = zeros(nx, ny, 3)          # full, p1 − p1_heave, p1 − p1_L
    g2 = m .& isfinite.(K1)
    for t in 1:nt
        P = p[:, :, t]; U = u[:, :, t]; V = v[:, :, t]
        Ph = ifelse.(g2, K1 .* ζw[:, :, t], 0.0)
        PL = lp(P); gg = g2 .& isfinite.(PL); PL[.!gg] .= 0
        s[1] += sum(P[gg] .* Ph[gg]); s[2] += sum(Ph[gg] .^ 2); s[3] += sum(P[gg] .^ 2)
        s[4] += sum(PL[gg] .* Ph[gg]); s[5] += sum(Ph[gg] .^ 2); s[6] += sum(PL[gg] .^ 2)
        s[7] += sum(P[gg] .* pb[:, :, t][gg]); s[8] += sum(pb[:, :, t][gg] .^ 2); s[9] += sum(P[gg] .^ 2)
        s[10] += sum((P[gg] .- Ph[gg]) .^ 2); s[11] += sum((P[gg] .- PL[gg]) .^ 2)
        for (k, q) in enumerate((P, P .- Ph, P .- PL))
            @views Fx[:, :, k] .+= H .* q .* U ./ nt; @views Fy[:, :, k] .+= H .* q .* V ./ nt
        end
    end
    reg(a, b, c) = (β = a / b; (β, 1 - (c - 2β * a + β^2 * b) / c))
    β1, R1 = reg(s[1], s[2], s[3]); βL, RL = reg(s[4], s[5], s[6]); αp, Rp = reg(s[7], s[8], s[9])
    dv = [flux_div_fv(Fx[:, :, k], Fy[:, :, k], pmb, pnb) for k in 1:3]
    T = d1_terms(band, w); D = sum(last.(T))[box...]; dvs = T[2][2][box...]; T = nothing; GC.gc()
    Dk = coef(D)
    S = abs2.(Dk); S[.!(0.6k1 .< hypot.(kes, kns) .< 1.4k1)] .= 0; S[(kes .* 0.6 .+ kns .* 0.8) .< 0] .= 0
    i0, j0 = Tuple(argmax(S)); N = (i0-1:i0+1, j0-1:j0+1)
    amp(F) = sqrt(sum(abs2.(coef(F)[N...])))
    share(F) = sum(real.(conj.(Dk[N...]) .* coef(F)[N...])) / sum(abs2.(Dk[N...]))
    ig(F) = (q = m .& isfinite.(F); sum(F[q] .* dA[box...][q]) / 1e9)
    Dh = D .- dvs .+ dv[2]; DL = D .- dvs .+ dv[3]
    kq = K1[g2] ./ (rho0 * g); kqn = K1n[g2] ./ (rho0 * g)

    io = open(joinpath(fig_dir, "fft_mode1_heave_$(band)_win$(w).txt"), "w")
    for o in (io, stdout)
        println(o, "# barotropic-heave test, $band, window $w; box h ≥ $(HMIN_FFT) m outside the sponge; p1_heave = K1 ζ_wave")
        @printf(o, "K1/(ρ0 g), in-situ ρ̄ (used):  median %.5f, 10-90%% %.5f .. %.5f\n", median(kq), quantile(kq, 0.1), quantile(kq, 0.9))
        @printf(o, "K1/(ρ0 g), TEOS N², no compr.: median %.5f, 10-90%% %.5f .. %.5f\n", median(kqn), quantile(kqn, 0.1), quantile(kqn, 0.9))
        @printf(o, "p1 on p_bt (mode1_leak.jl):  α %.5f  R² %.2f\n", αp, Rp)
        @printf(o, "p1   on p1_heave: slope %.2f  R² %.2f   (rms p1_heave / rms p1 = %.2f)\n", β1, R1, sqrt(s[2] / s[3]))
        @printf(o, "p1_L on p1_heave: slope %.2f  R² %.2f\n", βL, RL)
        @printf(o, "rms after removal / rms p1:  p1 − p1_heave %.3f,  p1 − p1_L %.3f\n", sqrt(s[10] / s[3]), sqrt(s[11] / s[3]))
        @printf(o, "stripe at k_s (λ %.0f km toward %.0f°T), amplitude of ∇·F rel. to full: stored %.2f  −heave %.2f  −p1_L %.2f\n",
                100 / hypot(kes[i0, j0], kns[i0, j0]), mod(rad2deg(atan(kes[i0, j0], kns[i0, j0])), 360), amp(dvs) / amp(dv[1]), amp(dv[2]) / amp(dv[1]), amp(dv[3]) / amp(dv[1]))
        @printf(o, "share of the D1 stripe:  full %.2f  −heave %.2f  −p1_L %.2f\n", share(dv[1]), share(dv[2]), share(dv[3]))
        @printf(o, "∫D1 box [GW]:  orig %.2f  −heave %.2f  −p1_L %.2f\n", ig(D), ig(Dh), ig(DL))
    end
    close(io)
    CHECK_DIR === nothing || cp(joinpath(fig_dir, "fft_mode1_heave_$(band)_win$(w).txt"), joinpath(CHECK_DIR, "fft_mode1_heave_$(band)_win$(w).txt"); force = true)

    full(X) = (Y = fill(NaN, size(h)); Y[box...] .= ifelse.(m, X, NaN); Y)
    fig = Figure(; figkw(22, 17)..., backgroundcolor = :white)
    Label(fig[0, 1:4], "Barotropic heave of the mean density as a source of the D1 stripes, $band, window $w"; halign = :left, font = :bold, fontsize = 11)
    Label(fig[1, 1:4], "p1_heave = K1 ζ_wave: mode-1 part of the pressure of the mean density lifted by ζ (z + h)/H\n" *
          "(c) D1 with p1 − p1_heave in F1;  (d) with p1 − p1_L (large-scale part, mode1_leak.jl)\ngrey: sponge or h < $(round(Int, HMIN_FFT)) m;  contours h = 200, 1000, 3000 m";
          halign = :left, justification = :left, fontsize = 8, color = INK2)
    panels = (("(a) K1 / (ρ0 g)", full(K1 ./ (rho0 * g)) .* 1e4, (-15, 15), "10⁻⁴"), ("(b) D1 as in the budget", 1e3 .* full(D), (-25, 25), "mW m⁻²"),
              ("(c) D1, p1 − p1_heave in F1", 1e3 .* full(Dh), (-25, 25), "mW m⁻²"), ("(d) D1, p1 − p1_L in F1", 1e3 .* full(DL), (-25, 25), "mW m⁻²"))
    for (k, (ttl, F, cr, lb)) in enumerate(panels)
        r, c = 2 + (k - 1) ÷ 2, 1 + 2 * ((k - 1) % 2)
        ax = topdown_axis(fig[r, c]; title = ttl, titlealign = :left, titlesize = 10, ylabel = c == 1 ? "Latitude" : "",
                          yticklabelsvisible = c == 1, xticklabelsize = 8, yticklabelsize = 8)
        hm = plot_curvilinear!(ax, lon, lat, F; colormap = Reverse(:RdBu), colorrange = cr, nan_color = RGBf(0.86, 0.86, 0.86),
                               highclip = colorant"#67001f", lowclip = colorant"#053061")
        contour!(ax, lon, lat, h; levels = [200, 1000, 3000], color = (:black, 0.35), linewidth = 0.4)
        k == 1 && Colorbar(fig[2, 2], hm; label = lb, labelsize = 9, ticklabelsize = 8, width = 8)
        k == 2 && Colorbar(fig[2:3, 4], hm; label = lb, labelsize = 9, ticklabelsize = 8, width = 8)
    end
    colgap!(fig.layout, 6)
    savefig("fft_mode1_heave_$(band)_win$(w).png", fig)
end
abspath(PROGRAM_FILE) == (@__FILE__) && heave_main()
