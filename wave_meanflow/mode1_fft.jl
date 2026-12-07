#= mode1_fft.jl
Direction of the stripes in the mode-1 residual D1 (budget_windows_D figure): 2D wavenumber spectra per window.
  - P1(x, y): complex semidiurnal amplitude of the mode-1 pressure p_1(t) (p_n_<band> files, hourly, 72 h per window),
    least-squares fit of mean + cos + sin at ω = M2. p_1 = Re(P1 e^{-iωt}), so a wave e^{i(k·x − ωt)} gives a peak at +k
    in the FFT of P1: the spectrum of P1 shows the propagation directions of the mode-1 waves.
  - D1(x, y): the per-window residual of the mode-1 budget (as fig_budget_windows). Real, so its spectrum is symmetric;
    the peak k_D is normal to the stripes. Two crossing mode-1 waves k_a, k_b give stripes at k_D = k_a − k_b.
FFT over the interior (outside the sponge, h ≥ WMF_FFT_HMIN, default 1000 m; zero elsewhere) with a 2D Hann taper, in grid
index space; wavevectors rotated to east / north with the mean grid angle. Ring: mode-1 wavenumber √(ω² − f²)/c1 (median
c1, f over the box). Windows TWIN.
  WMF_RUN=design_1124_hycom_detide_2700 WMF_PLOT_MASK=h200_sp37 julia --project=. wave_meanflow/mode1_fft.jl
-> fft_mode1_<P1|D1>_<band>_windows.png, fft_mode1_<band>_peaks.txt (fig_dir and ~/figure_check)
=#
ENV["WMF_PLOT_FIGS"] = "none"
include("/home/hchen54/internalwave_julia/wave_meanflow/wave_mean_plotting.jl")   # helpers: anrn_map, flux_map, savefig, ...
using FFTW

const OMEGA = 2π / (12.4206 * 3600)
const HMIN_FFT = parse(Float64, get(ENV, "WMF_FFT_HMIN", "1000"))
const KMAX = parse(Float64, get(ENV, "WMF_FFT_KMAX", "2.0"))         # plot range, cycles per 100 km

winfile(dir, w) = (d = joinpath(mean_root, dir); joinpath(d, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d)))))

# complex M2 amplitude of p_1 (mean + cos + sin fit)
function p1_amp(band, w)
    f = winfile("p_n_$band", w)
    p, t = NCDataset(ds -> (ds["p_n"].var[:, :, 1, :], Float64.(ds["ocean_time"][:] .|> x -> x isa DateTime ? Dates.value(x) / 1000 : x)), f)
    t = t .- t[1]
    G = hcat(ones(length(t)), cos.(OMEGA .* t), sin.(OMEGA .* t)); Gp = (G' * G) \ G'   # 3 × nt
    nx, ny, nt = size(p); P = fill(complex(NaN), nx, ny)
    for j in 1:ny, i in 1:nx
        x = @view p[i, j, :]; isfinite(x[1]) || continue
        c = Gp * Float64.(x); P[i, j] = complex(c[2], c[3])                    # p = Re(P e^{-iωt}) = a cos + b sin
    end
    P
end
# per-window mode-1 residual D1 (as fig_budget_windows), split into its terms: D1 = Σ of the returned contributions
function d1_terms(band, w; n = 1)
    f = winfile("flux_$band", w)
    dv, dE, WI = NCDataset(ds -> Tuple(Float64.(ds[v].var[:, :, n+1]) for v in ("divF", "dEdt", "WI")), f)
    AR = anrn_map(band, ["An1", "An2", "An3", "An4", "An5", "Rn1", "Rn2", "Rn3"], n; windows = [w])
    TC = anrn_map(band, ["TC"], n; windows = [w]); EC = anrn_map(band, ["EC1", "EC2", "EC3"], n; windows = [w])
    G = NCDataset(ds -> Float64.(ds["TC_$band"].var[:, :, 1, n+1]), winfile("TC_$band", w))
    ["dE/dt" => dE, "∇·F" => dv, "−(A+R)" => .-AR, "−TC[0,1]" => .-G, "−scat" => .-(TC .- G), "−EC" => .-EC,
     "−WI" => .-ifelse.(isnan.(WI), 0.0, WI)]
end

function main(band = BAND)
    h, pm, pn, ang, latg = NCDataset(g -> (Float64.(g["h"][:, :]), Float64.(g["pm"][:, :]), Float64.(g["pn"][:, :]),
                                           Float64.(g["angle"][:, :]), Float64.(g["lat_rho"][:, :])), GRID)
    sp = NCDataset(d -> (d["sponge"][:, :] .== 1) .| (d["edge"][:, :] .== 1), joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    ok = .!sp .& (h .>= HMIN_FFT)
    I = findall(ok); i1, i2 = extrema(getindex.(I, 1)); j1, j2 = extrema(getindex.(I, 2))
    box = (i1:i2, j1:j2); nx, ny = length(box[1]), length(box[2])
    dx = mean(1 ./ pm[box...][ok[box...]]); dy = mean(1 ./ pn[box...][ok[box...]]); a = mean(ang[box...][ok[box...]])
    c1 = NCDataset(d -> median(filter(isfinite, Float64.(d["c"].var[:, :, 1][box...][ok[box...]]))), winfile("modes10", first(TWIN)))
    fcor = 2 * 7.2921e-5 * sind(median(latg[box...][ok[box...]]))
    k1 = sqrt(OMEGA^2 - fcor^2) / c1 / (2π) * 1e5                            # cycles per 100 km
    @printf("box %d x %d points, dx %.2f dy %.2f km, angle %.1f°, c1 %.2f m/s, f %.2e, mode-1 λ = %.0f km\n",
            nx, ny, dx / 1e3, dy / 1e3, rad2deg(a), c1, fcor, 100 / k1)
    taper = [sin(π * (i - 0.5) / nx)^2 * sin(π * (j - 0.5) / ny)^2 for i in 1:nx, j in 1:ny]
    kxi = fftshift(fftfreq(nx, 1 / dx)) .* 1e5; keta = fftshift(fftfreq(ny, 1 / dy)) .* 1e5   # cycles per 100 km
    ke = [kx * cos(a) - ky * sin(a) for kx in kxi, ky in keta]; kn = [kx * sin(a) + ky * cos(a) for kx in kxi, ky in keta]
    fftc(F; tp = taper) = (m = ok[box...] .& isfinite.(F[box...]); Fb = F[box...];
                           fftshift(fft(ComplexF64.(ifelse.(m, Fb, zero(eltype(Fb)))) .* tp)))
    spec(F) = abs2.(fftc(F))
    # local maxima (7 x 7) inside |k| < KMAX, strongest first
    function peaks(S; np = 4, kmin = 0.15)
        out = Tuple{Float64, Float64, Float64}[]
        for j in 4:ny-3, i in 4:nx-3
            kk = hypot(ke[i, j], kn[i, j]); (kmin < kk < KMAX) || continue
            S[i, j] == maximum(@view S[i-3:i+3, j-3:j+3]) && push!(out, (S[i, j], ke[i, j], kn[i, j]))
        end
        sort!(out; by = first, rev = true); out[1:min(np, end)]
    end
    dirstr(e, n) = @sprintf("k = (%+.2f, %+.2f) cyc/100km, λ %3.0f km, toward %3.0f°T", e, n, 100 / hypot(e, n), mod(rad2deg(atan(e, n)), 360))
    nw = length(TWIN); SP = Vector{Matrix{Float64}}(undef, nw); SD = similar(SP); t0 = DateTime[]
    Pout = zeros(nx, ny); Pret = zeros(nx, ny); mdir = Float64[]; shares = []; kstripe = Tuple{Float64, Float64}[]
    io = open(joinpath(fig_dir, "fft_mode1_$(band)_peaks.txt"), "w")
    println(io, "# mode-1 wavenumber peaks per window, $band; box h ≥ $(HMIN_FFT) m outside the sponge; mode-1 λ = $(round(100 / k1)) km")
    println(io, "# P1: propagation directions (°T, toward); D1: stripe wavevector (± ambiguous; stripes run normal to it)")
    for (k, w) in enumerate(TWIN)
        push!(t0, DateTime(match(r"_(\d{8}T\d{2})\.nc$", winfile("flux_$band", w))[1], dateformat"yyyymmddTHH"))
        P = p1_amp(band, w); SP[k] = spec(P)
        pp = peaks(SP[k])
        # direction split of P1 (no taper): waves with k along the main wave (outgoing) / against it (returning), ring band only
        Pk = fftc(P; tp = 1.0); dhat = (pp[1][2], pp[1][3]) ./ hypot(pp[1][2], pp[1][3]); kk = hypot.(ke, kn)
        band_ = (0.5k1 .< kk .< 1.6k1); fw = band_ .& ((ke .* dhat[1] .+ kn .* dhat[2]) .> 0); bw = band_ .& .!fw
        Pout .+= abs2.(ifft(ifftshift(Pk .* fw))) ./ nw; Pret .+= abs2.(ifft(ifftshift(Pk .* bw))) ./ nw
        push!(mdir, mod(rad2deg(atan(dhat...)), 360)); P = nothing; Pk = nothing; GC.gc()
        T = d1_terms(band, w); D = sum(last.(T)); Dk = fftc(D); SD[k] = abs2.(Dk)
        pd = peaks(SD[k]; np = 6)
        # stripe wavevector: the strongest D1 peak, on the side of the main P1 wave; share of each term (3 x 3 bins)
        _, e0, n0 = first(filter(q -> q[2] * dhat[1] + q[3] * dhat[2] > 0, pd))
        i0, j0 = Tuple(argmin(hypot.(ke .- e0, kn .- n0))); N = (i0-1:i0+1, j0-1:j0+1)
        den = sum(abs2.(Dk[N...]))
        sh = [first(t) => sum(real.(conj.(Dk[N...]) .* fftc(last(t))[N...])) / den for t in T]
        push!(shares, sh); push!(kstripe, (e0, n0)); T = nothing; D = nothing; GC.gc()
        println(io, "window $w"); println("window $w")
        for (s, e, n) in pp; l = "  P1 " * dirstr(e, n) * @sprintf("  (%.2f of max)", s / pp[1][1]); println(io, l); println(l); end
        for (s, e, n) in pd; l = "  D1 " * dirstr(e, n) * @sprintf("  (%.2f of max)", s / pd[1][1]); println(io, l); println(l); end
        # differences of the P1 peaks: which pair would give the D1 stripes
        for a_ in 1:length(pp), b_ in a_+1:length(pp)
            e, n = pp[a_][2] - pp[b_][2], pp[a_][3] - pp[b_][3]
            l = @sprintf("  P1 peak %d − peak %d: ", a_, b_) * dirstr(e, n); println(io, l); println(l)
        end
    end
    println(io, "\n# share of each term in the stripe signal of D1 at the stripe wavevector k_s (3 x 3 bins):")
    println(io, "# Re(conj(D̂) T̂) / |D̂|², sums to 1; D1 = dE/dt + ∇·F − (A+R) − TC[0,1] − scat − EC − WI")
    names = first.(shares[1])
    hdr = @sprintf("# %-4s %-30s", "win", "k_s") * join([@sprintf("%9s", nm) for nm in names]); println(io, hdr); println(hdr)
    for k in 1:nw
        l = @sprintf("  %-4d %-30s", TWIN[k], @sprintf("λ %3.0f km, %3.0f°T", 100 / hypot(kstripe[k]...), mod(rad2deg(atan(kstripe[k]...)), 360))) *
            join([@sprintf("%9.2f", last(x)) for x in shares[k]]); println(io, l); println(l)
    end
    l = @sprintf("  %-35s", "mean") * join([@sprintf("%9.2f", mean(last(shares[k][i]) for k in 1:nw)) for i in eachindex(names)])
    println(io, l); println(l)
    close(io)
    # direction split map of P1: rms amplitude of outgoing / returning mode-1 waves, mean of windows
    lon, lat = NCDataset(g -> (mod.(Float64.(g["lon_rho"][:, :]), 360), Float64.(g["lat_rho"][:, :])), GRID)
    Fo = fill(NaN, size(h)); Fr = fill(NaN, size(h)); Fo[box...] .= sqrt.(Pout); Fr[box...] .= sqrt.(Pret)
    out = .!ok; Fo[out] .= NaN; Fr[out] .= NaN
    md = round(Int, mean(mdir))
    fig = Figure(; figkw(22, 9.5)..., backgroundcolor = :white)
    Label(fig[0, 1:5], "Mode-1 waves split by direction, $band, mean of windows $(first(TWIN))–$(last(TWIN))"; halign = :left, font = :bold, fontsize = 11)
    Label(fig[1, 1:5], "P1 filtered in wavenumber space to the mode-1 band (0.5–1.6 k1), then into k along the main wave (outgoing, ≈ $(md)°T) and against it (returning)\n" *
          "rms of the M2 amplitude of the mode-1 pressure;  grey: sponge or h < $(round(Int, HMIN_FFT)) m;  contours h = 200, 1000, 3000 m (grey), 3500 m (green)";
          halign = :left, justification = :left, fontsize = 8, color = INK2)
    pmax = round(quantile(filter(isfinite, Fo), 0.99); sigdigits = 1)
    for (c, (ttl, F, cm, cr, cl)) in enumerate((("(a) outgoing (along ≈ $(md)°T)", Fo, :amp, (0, pmax), "Pa"),
                                                ("(b) returning (against it)", Fr, :amp, (0, pmax), "Pa"),
                                                ("(c) returning / outgoing", Fr ./ Fo, :viridis, (0, 1), "ratio")))
        ax = topdown_axis(fig[2, 2c - 1]; title = ttl, titlealign = :left, titlesize = 10, ylabel = c == 1 ? "Latitude" : "",
                          yticklabelsvisible = c == 1, xticklabelsize = 8, yticklabelsize = 8)
        hm = plot_curvilinear!(ax, lon, lat, F; colormap = cm, colorrange = cr, nan_color = RGBf(0.86, 0.86, 0.86), highclip = cm == :amp ? :black : :yellow)
        contour!(ax, lon, lat, h; levels = [200, 1000, 3000], color = (:black, 0.35), linewidth = 0.4)
        contour!(ax, lon, lat, h; levels = [3500], color = colorant"#00a651", linewidth = 0.6)
        add_moorings!(ax; ms = 2.5, alpha = 0.5)
        Colorbar(fig[2, 2c], hm; label = cl, labelsize = 9, ticklabelsize = 8, width = 7)
    end
    colgap!(fig.layout, 5)
    savefig("fft_mode1_P1_direction_$(band).png", fig)
    # figures: log10 spectra (normalised per window) in (k_east, k_north), ring = mode-1 wavenumber
    for (tag, S, ttl, sub) in (("P1", SP, "Mode-1 pressure P1 (M2 amplitude): 2D wavenumber spectrum per window, $band",
                                "peak at k = propagation direction (wave e^{i(k·x − ωt)});  dashed ring: mode-1 wavenumber (λ = $(round(Int, 100 / k1)) km)"),
                               ("D1", SD, "Mode-1 residual D1: 2D wavenumber spectrum per window, $band",
                                "real field: symmetric, ±k;  stripes run normal to k;  dashed ring: mode-1 wavenumber, dotted: 2× (half-wavelength interference)"))
        fig = Figure(; figkw(22, 13)..., backgroundcolor = :white)
        Label(fig[0, 1:5], ttl; halign = :left, font = :bold, fontsize = 11)
        Label(fig[1, 1:5], sub * "\nbox: h ≥ $(round(Int, HMIN_FFT)) m outside the sponge, Hann taper;  colour: log10 power, normalised per window";
              halign = :left, justification = :left, fontsize = 8, color = INK2)
        hm = nothing; th = range(0, 2π; length = 200)
        for k in 1:nw
            r, c = fldmod1(k, 4)
            ax = Axis(fig[1 + r, c]; aspect = DataAspect(), title = @sprintf("win %d: %s – %s", TWIN[k], Dates.format(t0[k], "mm-dd"),
                      Dates.format(t0[k] + Hour(72), "mm-dd")), titlealign = :left, titlesize = 9,
                      xlabel = r == 2 ? "k east (cyc / 100 km)" : "", ylabel = c == 1 ? "k north (cyc / 100 km)" : "",
                      xticklabelsvisible = r == 2, yticklabelsvisible = c == 1, xticklabelsize = 8, yticklabelsize = 8, xlabelsize = 9, ylabelsize = 9)
            L = log10.(S[k] ./ maximum(S[k][hypot.(ke, kn) .> 0.15]))
            hm = surface!(ax, ke, kn, zeros(size(L)); color = L, shading = NoShading, colormap = :viridis, colorrange = (-3, 0))
            lines!(ax, k1 .* cos.(th), k1 .* sin.(th); color = :white, linestyle = :dash, linewidth = 0.8)
            tag == "D1" && lines!(ax, 2k1 .* cos.(th), 2k1 .* sin.(th); color = :white, linestyle = :dot, linewidth = 0.8)
            hlines!(ax, 0; color = (:white, 0.4), linewidth = 0.5); vlines!(ax, 0; color = (:white, 0.4), linewidth = 0.5)
            limits!(ax, -KMAX, KMAX, -KMAX, KMAX)
        end
        Colorbar(fig[2:3, 5], hm; label = "log10 power (normalised)", labelsize = 9, ticklabelsize = 8, width = 8)
        colgap!(fig.layout, 6); rowgap!(fig.layout, 4)
        savefig("fft_mode1_$(tag)_$(band)_windows.png", fig)
    end
    CHECK_DIR === nothing || cp(joinpath(fig_dir, "fft_mode1_$(band)_peaks.txt"), joinpath(CHECK_DIR, "fft_mode1_$(band)_peaks.txt"); force = true)
end
abspath(PROGRAM_FILE) == (@__FILE__) && main()
