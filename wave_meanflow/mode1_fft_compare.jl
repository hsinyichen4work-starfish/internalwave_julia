#= mode1_fft_compare.jl
Leakage and its heave fix in wavenumber space: 2D spectra of the mode-1 M2 pressure amplitude P1 and of the mode-1
residual D1 (as mode1_fft.jl), averaged over the windows TWIN, before (outputs in L72h_ov0.00_noheave, read through
WMF_ALT_ROOT) and after the heave correction of p_n (mean_root).
Before and after share one colour scale per row (normalised by the "before" maximum), so a drop in power shows:
  P1: leaked barotropic pressure = power at k ≈ 0 (|k| < 0.5 k1, λ > 2 λ1)
  D1: stripes = power around the stripe wavevector k_s (3 x 3 bins at the strongest "before" peak near the mode-1 ring)
  WMF_RUN=design_1124_hycom_detide_2700 WMF_PLOT_MASK=h200_sp37 julia --project=. wave_meanflow/mode1_fft_compare.jl
-> fft_mode1_compare_heave_<band>.png, fft_mode1_compare_heave_<band>.txt
=#
include("/home/hchen54/internalwave_julia/wave_meanflow/mode1_fft.jl")   # p1_amp, d1_terms, winfile (data_dir), helpers

const OLD_ROOT = mean_root * "_noheave"

function compare_main(band = BAND)
    isdir(OLD_ROOT) || error("no $OLD_ROOT")
    h, pm, pn, ang, latg = NCDataset(g -> (Float64.(g["h"][:, :]), Float64.(g["pm"][:, :]), Float64.(g["pn"][:, :]),
                                           Float64.(g["angle"][:, :]), Float64.(g["lat_rho"][:, :])), GRID)
    sp = NCDataset(d -> (d["sponge"][:, :] .== 1) .| (d["edge"][:, :] .== 1), joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    ok = .!sp .& (h .>= HMIN_FFT)
    I = findall(ok); i1, i2 = extrema(getindex.(I, 1)); j1, j2 = extrema(getindex.(I, 2))
    box = (i1:i2, j1:j2); nx, ny = length(box[1]), length(box[2]); m = ok[box...]
    dx = mean(1 ./ pm[box...][m]); dy = mean(1 ./ pn[box...][m]); a = mean(ang[box...][m])
    c1 = NCDataset(d -> median(filter(isfinite, Float64.(d["c"].var[:, :, 1][box...][m]))), winfile("modes10", first(TWIN)))
    fcor = 2 * 7.2921e-5 * sind(median(latg[box...][m]))
    k1 = sqrt(OMEGA^2 - fcor^2) / c1 / (2π) * 1e5
    taper = [sin(π * (i - 0.5) / nx)^2 * sin(π * (j - 0.5) / ny)^2 for i in 1:nx, j in 1:ny]
    kxi = fftshift(fftfreq(nx, 1 / dx)) .* 1e5; keta = fftshift(fftfreq(ny, 1 / dy)) .* 1e5
    ke = [kx * cos(a) - ky * sin(a) for kx in kxi, ky in keta]; kn = [kx * sin(a) + ky * cos(a) for kx in kxi, ky in keta]
    kk = hypot.(ke, kn)
    spec(F) = (Fb = F[box...]; g = m .& isfinite.(Fb); abs2.(fftshift(fft(ComplexF64.(ifelse.(g, Fb, zero(eltype(Fb)))) .* taper))))
    nw = length(TWIN)
    SP = Dict{String, Matrix{Float64}}(); SD = Dict{String, Matrix{Float64}}()
    for (tag, alt) in (("before", OLD_ROOT), ("after", ""))
        ENV["WMF_ALT_ROOT"] = alt
        SP[tag] = zeros(nx, ny); SD[tag] = zeros(nx, ny)
        for w in TWIN
            SP[tag] .+= spec(p1_amp(band, w)) ./ nw
            SD[tag] .+= spec(sum(last.(d1_terms(band, w)))) ./ nw
            GC.gc(); @printf("%s window %d done\n", tag, w)
        end
    end
    ENV["WMF_ALT_ROOT"] = ""
    # measures: P1 power at k ≈ 0; D1 power at the stripe peak (strongest "before" bin in 0.6-1.4 k1, ke > 0 side)
    low = kk .< 0.5k1; ring = 0.6k1 .< kk .< 1.4k1
    S = copy(SD["before"]); S[.!ring] .= 0; S[ke .< 0] .= 0
    i0, j0 = Tuple(argmax(S)); N = (i0-1:i0+1, j0-1:j0+1)
    pl(t) = sum(SP[t][low]); pr(t) = sum(SP[t][ring]); ds(t) = sum(SD[t][N...]); dt(t) = sum(SD[t][kk .< KMAX])
    io = open(joinpath(fig_dir, "fft_mode1_compare_heave_$(band).txt"), "w")
    for o in (io, stdout)
        println(o, "# mode-1 spectra before / after the heave correction, $band, mean of windows $(first(TWIN))-$(last(TWIN)); box h ≥ $(HMIN_FFT) m outside the sponge")
        @printf(o, "P1 power at |k| < 0.5 k1 (λ > %.0f km):  after / before = %.3f;  share of P1 power: before %.3f, after %.3f\n",
                200 / k1, pl("after") / pl("before"), pl("before") / sum(SP["before"]), pl("after") / sum(SP["after"]))
        @printf(o, "P1 power on the mode-1 ring (0.6-1.4 k1):  after / before = %.3f\n", pr("after") / pr("before"))
        @printf(o, "D1 power at the stripe peak k_s (λ %.0f km toward %.0f°T, 3 x 3 bins):  after / before = %.3f\n",
                100 / kk[i0, j0], mod(rad2deg(atan(ke[i0, j0], kn[i0, j0])), 360), ds("after") / ds("before"))
        @printf(o, "D1 total power (|k| < %.1f):  after / before = %.3f\n", KMAX, dt("after") / dt("before"))
    end
    close(io)
    CHECK_DIR === nothing || cp(joinpath(fig_dir, "fft_mode1_compare_heave_$(band).txt"), joinpath(CHECK_DIR, "fft_mode1_compare_heave_$(band).txt"); force = true)

    th = range(0, 2π; length = 181)
    fig = Figure(; figkw(19, 18.5)..., backgroundcolor = :white)
    Label(fig[0, 1:3], "Mode-1 spectra before and after the heave correction, $band, mean of windows $(first(TWIN))–$(last(TWIN))";
          halign = :left, font = :bold, fontsize = 11)
    Label(fig[1, 1:3], "before: pₙ with the barotropic heave left in;  after: pₙ − Kₙ ζ_wave;  colour: log10 power, one scale per row (rel. to the 'before' maximum)\n" *
          "dashed ring: mode-1 wavenumber (λ = $(round(Int, 100 / k1)) km);  dotted: 0.5 k1 (inside: large scale);  circle: stripe peak k_s\nFFT box: h ≥ $(round(Int, HMIN_FFT)) m outside the sponge, Hann taper";
          halign = :left, justification = :left, fontsize = 8, color = INK2)
    rows = (("P1", SP, "P1 (mode-1 M2 pressure)", @sprintf("power at k ≈ 0: ×%.2f", pl("after") / pl("before"))),
            ("D1", SD, "D1 (mode-1 residual)", @sprintf("power at the stripe peak: ×%.2f", ds("after") / ds("before"))))
    hm = nothing
    for (r, (nm, Sx, ttl, chg)) in enumerate(rows)
        ref = maximum(Sx["before"])
        for (c, t) in enumerate(("before", "after"))
            ax = Axis(fig[1 + r, c]; aspect = DataAspect(), title = "($(('a':'d')[2(r-1)+c])) $ttl, $t" * (t == "after" ? "\n" * chg : "\n "),
                      titlealign = :left, titlesize = 9, xlabel = r == 2 ? "k east (cyc / 100 km)" : "", ylabel = c == 1 ? "k north (cyc / 100 km)" : "",
                      xticklabelsvisible = r == 2, yticklabelsvisible = c == 1, xticklabelsize = 8, yticklabelsize = 8, xlabelsize = 9, ylabelsize = 9)
            Z = log10.(max.(Sx[t] ./ ref, 1e-12))
            hm = surface!(ax, ke, kn, zeros(size(Z)); color = Z, colorrange = (-3, 0), colormap = :viridis, shading = NoShading)   # rotated k grid
            lines!(ax, k1 .* cos.(th), k1 .* sin.(th); color = :white, linestyle = :dash, linewidth = 1)
            lines!(ax, 0.5k1 .* cos.(th), 0.5k1 .* sin.(th); color = :white, linestyle = :dot, linewidth = 1)
            nm == "D1" && scatter!(ax, [ke[i0, j0]], [kn[i0, j0]]; marker = :circle, color = :transparent, strokecolor = :white, strokewidth = 1, markersize = 14)
            hlines!(ax, 0; color = (:white, 0.3), linewidth = 0.5); vlines!(ax, 0; color = (:white, 0.3), linewidth = 0.5)
            limits!(ax, -KMAX, KMAX, -KMAX, KMAX)
        end
        Colorbar(fig[1 + r, 3], hm; label = "log10 power (rel. to 'before' max)", labelsize = 9, ticklabelsize = 8, width = 8)
    end
    colgap!(fig.layout, 6); rowgap!(fig.layout, 6)
    savefig("fft_mode1_compare_heave_$(band).png", fig)
end
compare_main()
