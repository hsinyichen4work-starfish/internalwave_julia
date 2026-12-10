#= mode_shapes_mooring.jl
Vertical mode shapes at a mooring (default the French mooring), from the window modes of step 4 (modes10/, TEOS-10 N²):
  left: N² and N (cph) of the window mean;  top row: Φn (w / displacement), bottom row: φn (u, v, p), modes 1..WMF_MS_NMODE (4).
Each profile normalised to max |·| = 1; thin lines: windows 2–9, thick line: their mean; cn (mean over the windows) in
the panel. The nearest rho point to the mooring (fractional index <name>_mor of the mooring file).
  WMF_RUN=design_1124_hycom_detide_2700 WMF_PLOT_MASK=h200_sp37 [WMF_MS_MOOR=french] julia --project=. wave_meanflow/mode_shapes_mooring.jl
-> fig_dir/mode_shapes_<moor>.png, mode_table_<moor>.txt (cn, M2 λn, grid points per λ)
=#
ENV["WMF_PLOT_FIGS"] = "none"
include("/home/hchen54/internalwave_julia/wave_meanflow/wave_mean_plotting.jl")   # GRID, mean_root, TWIN, savefig, data_dir

const OMEGA_M2 = 2π / (12.4206 * 3600)                                          # M2 [s⁻¹]
function fig_mode_shapes(; moor = get(ENV, "WMF_MS_MOOR", "french"), nm = parse(Int, get(ENV, "WMF_MS_NMODE", "4")))
    fi, fj = NCDataset(g -> g["$(moor)_mor"][1:2], RUN_FILES[RUN].moor)
    i, j = round(Int, fi) + 1, round(Int, fj) + 1                                       # 0-based fractional -> Julia
    h, lon, lat = NCDataset(g -> (Float64(g["h"][i, j]), mod(Float64(g["lon_rho"][i, j]), 360), Float64(g["lat_rho"][i, j])), GRID)
    his = let d = BASE * "$RUN/after_joint/"; d * first(filter(startswith("roms_his."), readdir(d))) end
    hc, Cr, Cw = NCDataset(d -> (Float64(d.attrib["hc"]), Float64.(d.attrib["Cs_r"]), Float64.(d.attrib["Cs_w"])), his)
    Ns = length(Cr); sr = ((1:Ns) .- Ns .- 0.5) ./ Ns; sw = ((0:Ns) .- Ns) ./ Ns            # as s_stretch (mode_projection.jl)
    fw(nm_, w) = (d = data_dir(nm_); joinpath(d, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d)))))
    nw = length(TWIN)
    φ = zeros(length(sr), nm, nw); Φ = zeros(length(sw), nm, nw); c = zeros(nm, nw); N2 = zeros(length(sw), nw)
    zr = zeros(length(sr), nw); zw = zeros(length(sw), nw)
    for (k, w) in enumerate(TWIN)
        ζ = NCDataset(d -> Float64(d["zeta_window"].var[i, j, 1]), fw("zeta_window", w)); H = h + ζ
        zr[:, k] .= ζ .+ H .* (hc .* sr .+ h .* Cr) ./ (hc + h); zw[:, k] .= ζ .+ H .* (hc .* sw .+ h .* Cw) ./ (hc + h)
        NCDataset(fw("modes10", w)) do d
            φ[:, :, k] .= d["phi"].var[i, j, :, 1:nm]; Φ[:, :, k] .= d["Phi"].var[i, j, :, 1:nm]; c[:, k] .= d["c"].var[i, j, 1:nm]
        end
        N2[:, k] .= NCDataset(d -> Float64.(d["N2"].var[i, j, :, 1]), fw("N2", w))
    end
    nrm(X) = X ./ maximum(abs, X)
    # signs: φn > 0 at the surface (file convention, φn = dΦn/dz) makes Φ1 < 0; −Φn is drawn so that mode 1 is positive
    fig = Figure(size = (165 * (nm + 1) + 60, 900), fontsize = 15)
    Label(fig[0, 1:nm+1], @sprintf("Vertical modes, %s mooring\n%.2f°E, %.2f°N, h = %.0f m, windows %d–%d",
          moor, lon - 360, lat, h, first(TWIN), last(TWIN)); font = :bold, fontsize = 16, halign = :left, justification = :left)
    zmax = h / 1e3
    cph(x) = sqrt(max(x, 0.0)) * 3600 / (2π)                                              # N in cycles per hour
    for (q, (f, ttl, xl)) in enumerate(((x -> 1e5 * x, "N²", "N² (10⁻⁵ s⁻²)"), (cph, "N(z)", "N (cph)")))
        axn = Axis(fig[q, 1]; title = ttl, xlabel = xl, ylabel = "depth (km)", yreversed = true, limits = (nothing, (0, zmax)))
        for k in 1:nw; lines!(axn, f.(N2[:, k]), -zw[:, k] ./ 1e3; color = (:gray, 0.4), linewidth = 1); end
        lines!(axn, f.(vec(mean(N2; dims = 2))), -vec(mean(zw; dims = 2)) ./ 1e3; color = :black, linewidth = 2.5)
    end
    col = colorant"#e8743b"
    for (r, (X, z, lab)) in enumerate(((.-Φ, zw, "−Φn (w, displacement)"), (φ, zr, "φn (u, v, p)")))
        for n in 1:nm
            ax = Axis(fig[r, n+1]; title = r == 1 ? @sprintf("mode %d\nc = %.2f m/s", n, mean(c[n, :])) : "", ylabel = n == 1 ? lab * "\ndepth (km)" : "",
                      yreversed = true, limits = ((-1.1, 1.1), (0, zmax)), xticks = [-1, 0, 1], yticklabelsvisible = n == 1,
                      xlabel = r == 2 ? "normalised" : "")
            vlines!(ax, 0; color = (:black, 0.3), linewidth = 0.8)
            for k in 1:nw; lines!(ax, nrm(X[:, n, k]), -z[:, k] ./ 1e3; color = (col, 0.35), linewidth = 1); end
            lines!(ax, nrm(vec(mean(X[:, n, :]; dims = 2))), -vec(mean(z; dims = 2)) ./ 1e3; color = col, linewidth = 3)
        end
    end
    colgap!(fig.layout, 6)
    # M2 wavelength λn = 2π cn / √(ω² − f²) and grid points per λ (nominal 2.7 km and the local grid spacing)
    pm, pn = NCDataset(g -> (Float64(g["pm"][i, j]), Float64(g["pn"][i, j])), GRID)
    dxl = 0.5 * (1 / pm + 1 / pn) / 1e3; f = 2 * 7.2921e-5 * sind(lat)
    open(joinpath(fig_dir, "mode_table_$(moor).txt"), "w") do io
        for o in (io, stdout)
            @printf(o, "# %s mooring (%.2f°E, %.2f°N, h = %.0f m), cn = mean over windows %d–%d; M2 ω = %.4e s⁻¹, f = %.3e s⁻¹\n",
                    moor, lon - 360, lat, h, first(TWIN), last(TWIN), OMEGA_M2, f)
            @printf(o, "# λn = 2π cn / √(ω² − f²); local grid spacing %.2f km\n", dxl)
            println(o, "mode\tcₙ (m/s)\tM2 wavelength λₙ (km)\tgrid points per λ (2.7 km)\tgrid points per λ (local $(round(dxl; digits = 2)) km)")
            for n in 1:nm
                λ = 2π * mean(c[n, :]) / sqrt(OMEGA_M2^2 - f^2) / 1e3
                @printf(o, "%d\t%.2f\t%.0f\t%.0f\t%.0f\n", n, mean(c[n, :]), λ, λ / 2.7, λ / dxl)
            end
        end
    end
    CHECK_DIR === nothing || cp(joinpath(fig_dir, "mode_table_$(moor).txt"), joinpath(CHECK_DIR, "mode_table_$(moor).txt"); force = true)
    @printf("%s (i %d, j %d): h %.0f m, c1-%d %s m/s\n", moor, i, j, h, nm, join((@sprintf("%.2f", mean(c[n, :])) for n in 1:nm), " "))
    savefig("mode_shapes_$(moor).png", fig)
end
fig_mode_shapes()
