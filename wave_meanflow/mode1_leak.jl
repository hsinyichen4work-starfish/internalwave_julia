#= mode1_leak.jl
Leakage test for the stripes of the mode-1 residual D1 (mode1_fft.jl: they come from ∇·F1, at the wavevector k_s of the
main mode-1 wave). Hypothesis: p1 or u1 holds a large-scale part (k ≈ 0, e.g. barotropic signal left in the projection);
its cross term with the wave in F1 = H⟨p1 u1⟩ varies like the wave crests, and so does its divergence.
Per window (TWIN), per hourly record, in the FFT box of mode1_fft.jl (h ≥ WMF_FFT_HMIN outside the sponge):
  - large-scale part X_L = low-pass of X (|k| < 0.5 k1, mask-normalised: LP(X m) / LP(m)) for X = p1, u1, v1
  - regression of p1_L on p_bt, (u1_L, v1_L) on (u_bt, v_bt): α and R² (is the large-scale part barotropic?)
  - F1 recomputed from p1, u1, v1: full, without the large-scale part of p only, of u only, of both;
    stripe amplitude of each ∇·F at k_s (3 x 3 bins, Hann taper) relative to the full one, and its share of the D1 stripe
  - D1 with ∇·F1 replaced by the cleaned one: maps (mean of windows) and area integrals over the box
  WMF_RUN=design_1124_hycom_detide_2700 WMF_PLOT_MASK=h200_sp37 julia --project=. wave_meanflow/mode1_leak.jl
-> fft_mode1_leak_<band>.txt, fft_mode1_leak_<band>.png
=#
include("/home/hchen54/internalwave_julia/wave_meanflow/mode1_fft.jl")   # winfile, d1_terms, helpers of wave_mean_plotting.jl

function leak_main(band = BAND)
    h, pm, pn, ang, latg, lon, lat = NCDataset(g -> (Float64.(g["h"][:, :]), Float64.(g["pm"][:, :]), Float64.(g["pn"][:, :]),
        Float64.(g["angle"][:, :]), Float64.(g["lat_rho"][:, :]), mod.(Float64.(g["lon_rho"][:, :]), 360), Float64.(g["lat_rho"][:, :])), GRID)
    mf = joinpath(mean_root, "mask", "mask_$MASK_TAG.nc")
    sp, dA = NCDataset(d -> ((d["sponge"][:, :] .== 1) .| (d["edge"][:, :] .== 1), Float64.(d["dA"][:, :])), mf)
    ok = .!sp .& (h .>= HMIN_FFT)
    I = findall(ok); i1, i2 = extrema(getindex.(I, 1)); j1, j2 = extrema(getindex.(I, 2))
    box = (i1:i2, j1:j2); nx, ny = length(box[1]), length(box[2]); m = ok[box...]
    dx = mean(1 ./ pm[box...][m]); dy = mean(1 ./ pn[box...][m]); a = mean(ang[box...][m])
    c1 = NCDataset(d -> median(filter(isfinite, Float64.(d["c"].var[:, :, 1][box...][m]))), winfile("modes10", first(TWIN)))
    fcor = 2 * 7.2921e-5 * sind(median(latg[box...][m]))
    k1 = sqrt(OMEGA^2 - fcor^2) / c1 / (2π) * 1e5
    kxi = fftfreq(nx, 1 / dx) .* 1e5; keta = fftfreq(ny, 1 / dy) .* 1e5             # unshifted, cycles per 100 km
    lowk = [hypot(kx, ky) < 0.5k1 for kx in kxi, ky in keta]
    taper = [sin(π * (i - 0.5) / nx)^2 * sin(π * (j - 0.5) / ny)^2 for i in 1:nx, j in 1:ny]
    kes = fftshift([kx * cos(a) - ky * sin(a) for kx in kxi, ky in keta]); kns = fftshift([kx * sin(a) + ky * cos(a) for kx in kxi, ky in keta])
    mm = Float64.(m); LPm = real.(ifft(fft(mm) .* lowk)); LPm[LPm .< 0.05] .= NaN
    lp(X) = real.(ifft(fft(ifelse.(m, X, 0.0)) .* lowk)) ./ LPm                    # mask-normalised low-pass, NaN far from data
    zf(X) = ifelse.(m .& isfinite.(X), X, 0.0)
    coef(F) = fftshift(fft(complex.(zf(F)) .* taper))
    pmb, pnb, hb = pm[box...], pn[box...], h[box...]
    nw = length(TWIN)
    io = open(joinpath(fig_dir, "fft_mode1_leak_$(band).txt"), "w")
    hdr = "# win  α_p     R²_p   α_u     R²_u  | size of the large-scale part | stripe amplitude of ∇·F at k_s rel. to full: stored  noLp  noLu  noLboth | " *
          "share of D1 stripe: full  noLboth | ∫D1 box [GW]: orig  clean"
    println(io, "# mode-1 leakage test, $band; box h ≥ $(HMIN_FFT) m outside the sponge; large scale = |k| < 0.5 k1 (λ > $(round(Int, 200 / k1)) km)")
    println(io, "# α, R²: regression of the large-scale part of p1 on p_bt (and of u1, v1 on u_bt, v_bt), all records and points")
    println(io, hdr); println(hdr)
    Dorig = zeros(nx, ny); Dclean = zeros(nx, ny); Dcross = zeros(nx, ny)
    for w in TWIN
        rd(dir, v; sel = (box..., 1)) = NCDataset(ds -> Float64.(ds[v].var[box..., 1, :]), winfile(dir, w))
        p = NCDataset(ds -> Float64.(ds["p_n"].var[box..., 1, :]), winfile("p_n_$band", w))
        u = NCDataset(ds -> Float64.(ds["u_n"].var[box..., 1, :]), winfile("u_n_$band", w))
        v = NCDataset(ds -> Float64.(ds["v_n"].var[box..., 1, :]), winfile("v_n_$band", w))
        pb = NCDataset(ds -> Float64.(ds["p_bt_$band"].var[box..., :]), winfile("p_bt_$band", w))
        ub = NCDataset(ds -> (x = Float64.(ds["u_bt_$band"].var[:, :, :]); y = similar(x, size(x, 1) + 1, size(x, 2), size(x, 3));
                              y[2:end-1, :, :] .= 0.5 .* (x[1:end-1, :, :] .+ x[2:end, :, :]); y[1, :, :] .= x[1, :, :]; y[end, :, :] .= x[end, :, :]; y[box..., :]), winfile("u_bt_$band", w))
        vb = NCDataset(ds -> (x = Float64.(ds["v_bt_$band"].var[:, :, :]); y = similar(x, size(x, 1), size(x, 2) + 1, size(x, 3));
                              y[:, 2:end-1, :] .= 0.5 .* (x[:, 1:end-1, :] .+ x[:, 2:end, :]); y[:, 1, :] .= x[:, 1, :]; y[:, end, :] .= x[:, end, :]; y[box..., :]), winfile("v_bt_$band", w))
        ζ = NCDataset(ds -> Float64.(ds["zeta_window"].var[:, :, 1][box...]), winfile("zeta_window", w)); H = hb .+ ζ
        nt = size(p, 3)
        sums = zeros(10); Fx = zeros(nx, ny, 4); Fy = zeros(nx, ny, 4)              # 4 variants: full, noLp, noLu, noLboth
        for t in 1:nt
            P = p[:, :, t]; U = u[:, :, t]; V = v[:, :, t]
            PL = lp(P); UL = lp(U); VL = lp(V); g = m .& isfinite.(PL) .& isfinite.(UL) .& isfinite.(VL)
            PL[.!g] .= 0; UL[.!g] .= 0; VL[.!g] .= 0
            B = pb[:, :, t]; Bu = ub[:, :, t]; Bv = vb[:, :, t]
            sums[1] += sum(PL[g] .* B[g]); sums[2] += sum(B[g] .^ 2); sums[3] += sum(PL[g] .^ 2)
            sums[7] += sum(P[g] .^ 2); sums[8] += sum(B[g] .^ 2) / max(1, count(g)) / nt
            sums[4] += sum(UL[g] .* Bu[g] .+ VL[g] .* Bv[g]); sums[5] += sum(Bu[g] .^ 2 .+ Bv[g] .^ 2); sums[6] += sum(UL[g] .^ 2 .+ VL[g] .^ 2)
            for (k, (q, a_, b_)) in enumerate(((P, U, V), (P .- PL, U, V), (P, U .- UL, V .- VL), (P .- PL, U .- UL, V .- VL)))
                @views Fx[:, :, k] .+= H .* q .* a_ ./ nt; @views Fy[:, :, k] .+= H .* q .* b_ ./ nt
            end
        end
        αp = sums[1] / sums[2]; R2p = 1 - (sums[3] - 2αp * sums[1] + αp^2 * sums[2]) / sums[3]
        αu = sums[4] / sums[5]; R2u = 1 - (sums[6] - 2αu * sums[4] + αu^2 * sums[5]) / sums[6]
        dv = [flux_div_fv(Fx[:, :, k], Fy[:, :, k], pmb, pnb) for k in 1:4]
        T = d1_terms(band, w); D = sum(last.(T))[box...]; dvs = T[2][2][box...]; T = nothing; GC.gc()
        Dk = coef(D)
        # stripe wavevector: strongest D1 bin near the mode-1 ring, on the side of the main wave (positive k_east · k_north side)
        S = abs2.(Dk); S[.!(0.6k1 .< hypot.(kes, kns) .< 1.4k1)] .= 0; S[(kes .* 0.6 .+ kns .* 0.8) .< 0] .= 0
        i0, j0 = Tuple(argmax(S)); N = (i0-1:i0+1, j0-1:j0+1)
        amp(F) = sqrt(sum(abs2.(coef(F)[N...])))
        share(F) = sum(real.(conj.(Dk[N...]) .* coef(F)[N...])) / sum(abs2.(Dk[N...]))
        a0 = amp(dv[1])
        Dc = D .- dvs .+ dv[4]                                                     # D1 with the cleaned ∇·F1
        ig(F) = (g = m .& isfinite.(F); sum(F[g] .* dA[box...][g]) / 1e9)
        Dorig .+= zf(D) ./ nw; Dclean .+= zf(Dc) ./ nw; Dcross .+= zf(dv[1] .- dv[4]) ./ nw
        l = @sprintf("  %-3d %8.5f %5.2f  %7.4f %5.2f  | rms p1_L/p1 %.2f, rms p_bt %.0f Pa | %5.2f %5.2f %5.2f %7.2f | %25.2f %8.2f | %20.2f %6.2f", w, αp, R2p, αu, R2u, sqrt(sums[3] / sums[7]), sqrt(sums[8]),
                     amp(dvs) / a0, amp(dv[2]) / a0, amp(dv[3]) / a0, amp(dv[4]) / a0, share(dv[1]), share(dv[4]), ig(D), ig(Dc))
        println(io, l); println(l)
        @printf("      k_s: λ %.0f km toward %.0f°T\n", 100 / hypot(kes[i0, j0], kns[i0, j0]), mod(rad2deg(atan(kes[i0, j0], kns[i0, j0])), 360))
        p = u = v = pb = ub = vb = nothing; GC.gc()
    end
    close(io)
    CHECK_DIR === nothing || cp(joinpath(fig_dir, "fft_mode1_leak_$(band).txt"), joinpath(CHECK_DIR, "fft_mode1_leak_$(band).txt"); force = true)
    # maps, mean of windows
    full(X) = (Y = fill(NaN, size(h)); Y[box...] .= ifelse.(m, X, NaN); Y)
    fig = Figure(; figkw(22, 9.5)..., backgroundcolor = :white)
    Label(fig[0, 1:4], "Mode-1 residual D1 with and without the large-scale part of p1, u1 in the flux, $band, mean of windows $(first(TWIN))–$(last(TWIN))";
          halign = :left, font = :bold, fontsize = 11)
    Label(fig[1, 1:4], "large-scale part: |k| < 0.5 k1 (λ > $(round(Int, 200 / k1)) km), per hourly record;  (c) = (a) − (b): divergence of its cross terms with the waves\n" *
          "grey: sponge or h < $(round(Int, HMIN_FFT)) m;  contours h = 200, 1000, 3000 m";
          halign = :left, justification = :left, fontsize = 8, color = INK2)
    hm = nothing
    for (c, (ttl, F)) in enumerate((("(a) D1 as in the budget", Dorig), ("(b) D1, ∇·F1 from wave part only", Dclean),
                                    ("(c) (a) − (b): cross terms", Dorig .- Dclean)))
        ax = topdown_axis(fig[2, c]; title = ttl, titlealign = :left, titlesize = 10, ylabel = c == 1 ? "Latitude" : "",
                          yticklabelsvisible = c == 1, xticklabelsize = 8, yticklabelsize = 8)
        hm = plot_curvilinear!(ax, lon, lat, 1e3 .* full(F); colormap = Reverse(:RdBu), colorrange = (-25, 25),
                               nan_color = RGBf(0.86, 0.86, 0.86), highclip = colorant"#67001f", lowclip = colorant"#053061")
        contour!(ax, lon, lat, h; levels = [200, 1000, 3000], color = (:black, 0.35), linewidth = 0.4)
        add_moorings!(ax; ms = 2.5, alpha = 0.5)
    end
    Colorbar(fig[2, 4], hm; label = "mW m⁻²", labelsize = 9, ticklabelsize = 8, width = 8)
    colgap!(fig.layout, 6)
    savefig("fft_mode1_leak_$(band).png", fig)
end
leak_main()
