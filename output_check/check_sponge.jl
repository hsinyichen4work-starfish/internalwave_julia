# check_sponge.jl
#
# Map of the sponge layer written by ROMS (SPONGE_WRITE -> sponge_wrt in the
# roms_rnd output): the viscosity added on top of visc2/diff2, v_sponge * wrk,
# with wrk = (isp - ibnd)/isp, 1 at the open boundary -> 0 at the inner edge.
# Left: sponge_wrt over the whole grid; right: profile along the middle row/column.
# Dotted line = inner edge of the sponge (sponge_wrt > 0).
#
#     julia output_check/check_sponge.jl

using NCDatasets, CairoMakie
include(joinpath(@__DIR__, "..", "function", "plotting_fun.jl"))
include(joinpath(@__DIR__, "..", "function", "fig_setup.jl"))

run_name = "design_1124_hycom_detide_2700"
rnd_file = "/expanse/lustre/projects/uso102/hchen54/$run_name/after_joint/roms_rnd.20220803000000.nc"
grd_file = "/expanse/lustre/projects/uso102/hchen54/new_design_fix/roms_grd_2700m_1104.nc"
path_figure = expanduser("~/figure_check")

sp, sponge_size, v_sponge = NCDataset(rnd_file) do ds
    Float64.(ds["sponge_wrt"][:, :, 1]), ds.attrib["sponge_size"], ds.attrib["v_sponge"]
end                                                   # (xi, eta), static in time
lon, lat, mask, h = NCDataset(grd_file) do ds
    ds["lon_rho"][:, :], ds["lat_rho"][:, :], ds["mask_rho"][:, :], ds["h"][:, :]
end
lon = mod.(lon .+ 180, 360) .- 180

sp_plot = copy(sp); sp_plot[mask .== 0] .= NaN       # land blank
edge_level = 0.5 * v_sponge / (sponge_size + 1)       # half of the smallest nonzero value

fig = Figure(; figkw(18, 11)...)
ax = topdown_axis(fig[1, 1]; title = "sponge_wrt, $run_name\nsponge_size = $sponge_size, v_sponge = $v_sponge m²/s")
hm = plot_curvilinear!(ax, lon, lat, sp_plot; colormap = :viridis, colorrange = (0, v_sponge), nan_color = :gray80)
contour!(ax, lon, lat, h; levels = [200, 1000, 3000], color = (:white, 0.6), linewidth = 0.6)
contour!(ax, lon, lat, sp; levels = [edge_level], color = :red, linestyle = :dot, linewidth = 1.5)
lines!(ax, grid_boundary(lon, lat)...; color = :black, linewidth = 0.8)
Colorbar(fig[1, 2], hm; label = "added viscosity [m²/s]")

# ramp vs. grid points from each open boundary, along the middle row/column
jm, im = size(sp, 2) ÷ 2, size(sp, 1) ÷ 2
np = sponge_size + 10
ax2 = Axis(fig[1, 3]; xlabel = "points from boundary", ylabel = "sponge_wrt [m²/s]", title = "ramp (mid row/col)")
scatterlines!(ax2, 0:np-1, sp[1:np, jm]; label = "West", markersize = 3)
scatterlines!(ax2, 0:np-1, sp[end:-1:end-np+1, jm]; label = "East", markersize = 3, linestyle = :dash)
scatterlines!(ax2, 0:np-1, sp[im, end:-1:end-np+1]; label = "North", markersize = 3, linestyle = :dot)
vlines!(ax2, [sponge_size + 1]; color = :red, linestyle = :dot)
axislegend(ax2; position = :rt, framevisible = false)
colsize!(fig.layout, 3, Relative(0.3))

mkpath(path_figure)
out = joinpath(path_figure, "sponge_check_$run_name.png")
figsave(out, fig)
println("saved ", out)
nw = count(>(0), sp[:, jm][1:end÷2]); ne = count(>(0), sp[:, jm][end÷2:end]); nn = count(>(0), sp[im, :][end÷2:end])
println("sponge width at mid row/col (points incl. boundary): W $nw, E $ne, N $nn, S $(count(>(0), sp[im, :][1:end÷2]))")
