#= flux_map_bands.jl
Baroclinic energy flux maps |F| with arrows (as DFF/DFF_ploting_bcef.jl "|F all|"), for the semidiurnal band bp9_15 and the
9 h high-pass hp9: F_n = H⟨p_n u_n⟩ of flux_<band> (Fns.jl), time mean of windows TWIN, rotated from (ξ, η) to (east, north).
  columns: bp9_15, hp9;  rows: mode 1, modes 1-10 (sum)
Shelf h < 200 m and the sponge masked (mask_<MASK_TAG>); colour range per panel to its 99th percentile; arrows: a vector of
the colour-bar maximum is 1° long, one every WMF_FLUXMAP_SKIP (16) points; moorings ● and CPIES ▲.
  WMF_RUN=design_1124_hycom_detide_2700 WMF_PLOT_MASK=h200_sp37 julia --project=. wave_meanflow/flux_map_bands.jl
-> fig_dir/flux_map_bands_<MASK_TAG>.png
=#
ENV["WMF_PLOT_FIGS"] = "none"
include("/home/hchen54/internalwave_julia/wave_meanflow/wave_mean_plotting.jl")   # flux_map, savefig, add_moorings!, GRID

function fig_flux_bands(; bands = [("bp9_15", "semidiurnal (9-15 h)"), ("hp9", "high-pass 9 h")],
                        rows = [("mode 1", 1:1), ("modes 1-10", 1:10)], skip = parse(Int, get(ENV, "WMF_FLUXMAP_SKIP", "16")))
    lon, lat, h, ang = NCDataset(g -> (mod.(Float64.(g["lon_rho"][:, :]), 360), Float64.(g["lat_rho"][:, :]),
                                       Float64.(g["h"][:, :]), Float64.(g["angle"][:, :])), GRID)
    mk = NCDataset(d -> d["mask"][:, :] .== 1, joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
    lims = (extrema(lon[mk]) .+ (-0.1, 0.1), extrema(lat[mk]) .+ (-0.1, 0.1))
    fig = Figure(size = (650 * length(bands), 620 * length(rows)), fontsize = 12)
    Label(fig[0, 1:length(bands)], "Baroclinic energy flux F = H⟨p u⟩, mean of windows $(first(TWIN))–$(last(TWIN)) ($MASK_TXT)";
          font = :bold, fontsize = 15)
    for (c, (band, bdesc)) in enumerate(bands), (r, (rdesc, modes)) in enumerate(rows)
        Fx = sum(flux_map(band, "Fx", n) for n in modes); Fy = sum(flux_map(band, "Fy", n) for n in modes)
        Fe = Fx .* cos.(ang) .- Fy .* sin.(ang); Fn = Fx .* sin.(ang) .+ Fy .* cos.(ang)
        Fe[.!mk] .= NaN; Fn[.!mk] .= NaN
        A = hypot.(Fe, Fn) ./ 1e3                                         # kW/m
        amax = round(quantile(filter(isfinite, A), 0.99), RoundUp; sigdigits = 2)
        ax = topdown_axis(fig[2r - 1, c]; title = "|F| $bdesc, $rdesc", ylabel = c == 1 ? "Latitude" : "", backgroundcolor = :gray80)
        hm = plot_curvilinear!(ax, lon, lat, A; colormap = :thermal, colorrange = (0, amax))
        contour!(ax, lon, lat, h; levels = [200, 1000, 3000], color = (:gray85, 0.6), linewidth = 0.6)
        sc = 1.0 / (amax * 1e3)
        quiver_curvilinear!(ax, lon, lat, Fe, Fn; skip, lengthscale = sc, color = :white, shaftwidth = 1.2, tipwidth = 6, tiplength = 6)
        add_moorings!(ax)
        x0 = lims[1][1] + 0.05 * (lims[1][2] - lims[1][1]); y0 = lims[2][2] - 0.08 * (lims[2][2] - lims[2][1]); aref = round(amax / 3; sigdigits = 1)
        arrows2d!(ax, [x0], [y0], [aref * 1e3 * sc], [0.0]; color = :black, shaftwidth = 1.5, tipwidth = 6, tiplength = 6)
        text!(ax, x0, y0; text = "$aref kW/m", align = (:left, :top), offset = (0, -6), fontsize = 11)
        limits!(ax, lims...)
        Colorbar(fig[2r, c], hm; vertical = false, label = "|F| [kW/m]", flipaxis = false, width = Relative(0.8))
        ok = mk .& isfinite.(A)
        @printf("%s %s: |F| median %.2f, 99%% %.2f kW/m\n", band, rdesc, median(A[ok]), amax)
        GC.gc()
    end
    savefig("flux_map_bands_$(MASK_TAG).png", fig)
end
fig_flux_bands()
