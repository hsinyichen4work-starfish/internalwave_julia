#= test_rn1_beat.jl
Is the Rn1 sym(2,1) pattern (modes 1 and 2, bp9_15) a real exchange with the background or the mode-1 / mode-2 beat?

T = ∫ ∇U φ1 φ2 dz is symmetric in the mode indices, so
  sym(2,1) = X[2,1] + X[1,2] = −2 ρ0 T : S,   S = ½ (⟨u1 u2⟩ + ⟨u2 u1⟩)   (outer products of u_n = (u_n, v_n))
            = −2 ρ0 (T11 Suu + (T12 + T21) Suv + T22 Svv),   Suv = ½ (⟨u1 v2⟩ + ⟨v1 u2⟩)
T (background): the horizontal velocity-gradient tensor weighted by φ1 φ2 over depth; slowly varying.
S (waves): the mode-1 / mode-2 cross-covariance; oscillates with the ~190 km beat.
Only the symmetric part of T enters (S is symmetric): Tsym = [T11, (T12+T21)/2; ., T22], i.e. divergence and strain,
not vorticity. Norms: ‖Tsym‖ = √(T11² + T22² + (T12+T21)²/2), ‖S‖ = √(Suu² + 2 Suv² + Svv²).

Fig A, rn1_beat_TS_sym21: windows WMF_BEAT_WINDOWS (default 5, 6, 9), columns ‖Tsym‖, ‖S‖, −2ρ0 T:S and the step-11 file
  map of sym(2,1) (check: must match). A hotspot of ‖Tsym‖ where sym(2,1) is large = real mean-flow interaction; Tsym
  smooth and only ‖S‖ peaking there = the beat maximum.
Fig B, rn1_beat_running_sym21: running integral of sym(2,1) along the beam: the axis is the line fitted through the
  moorings M1-M4 and CPIES1-7 (toward the open ocean), s = 0 where it crosses h = 200 m; integrate over the mask in
  a ±WMF_BEAT_HALFW km strip (default 200) in 5 km bins of s, then cumulative sum with s. Interference only: a wiggle
  around a flat line (beat half-length ~95 km); a real exchange: a step, at the s where it happens.
  julia --project=. wave_meanflow/tests/test_rn1_beat.jl          (WMF_PLOT_MASK = h200_sp55 default, h500_sp55)
=#
ENV["WMF_PLOT_FIGS"] = "none"                     # reuse the settings / helpers of the plotting script, no figures
include("/home/hchen54/internalwave_julia/wave_meanflow/wave_mean_plotting.jl")
using LinearAlgebra
include("/home/hchen54/internalwave_julia/wave_meanflow/gradients.jl")          # rho_spacing, hor_deriv
include("/home/hchen54/internalwave_julia/wave_meanflow/mode_projection.jl")    # s_stretch, u2rho!, v2rho!

const WB    = parse.(Int, split(get(ENV, "WMF_BEAT_WINDOWS", "5,6,9"), ","))
const HALFW = parse(Float64, get(ENV, "WMF_BEAT_HALFW", "200"))     # half width of the strip [km]
const DS    = 5.0                                                   # bin of s [km]
const M1, M2 = 1, 2                                                 # the mode pair
const HIS   = let d = BASE * "$RUN/after_joint/"; d * first(filter(startswith("roms_his."), readdir(d))) end
const RHO0  = NCDataset(d -> Float64(d.attrib["rho0"]), HIS)
wfile(v, w) = (d = joinpath(mean_root, v); joinpath(d, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d)))))

# T (4 maps) and S (3 maps) of window w, and sym(2,1) from them
function tensor_TS(w, h, dx, dy, z0r, dz0)
    ζ = NCDataset(d -> Float64.(d["zeta_window"].var[:, :, 1]), wfile("zeta_window", w))
    dz = Float32.((ζ .+ h) .* dz0); zr = Float32.(ζ .+ (ζ .+ h) .* z0r)
    U = NCDataset(d -> d["U"].var[:, :, :, 1], wfile("U", w)); V = NCDataset(d -> d["V"].var[:, :, :, 1], wfile("V", w))
    nx, ny = size(h); N = size(U, 3)
    Ur = Array{Float32}(undef, nx, ny, N); Vr = similar(Ur); u2rho!(Ur, U); v2rho!(Vr, V); U = V = nothing
    Ux, Uy, _ = hor_deriv(Ur, zr, dx, dy); Vx, Vy, _ = hor_deriv(Vr, zr, dx, dy); Ur = Vr = nothing
    φ = NCDataset(d -> d["phi"].var[:, :, :, [M1, M2]], wfile("modes10", w))
    wgt = φ[:, :, :, 1] .* φ[:, :, :, 2] .* dz                                  # φ1 φ2 dz
    vsum(a) = Float64.(dropdims(sum(a .* wgt, dims = 3), dims = 3))
    T11, T12, T21, T22 = vsum(Ux), vsum(Uy), vsum(Vx), vsum(Vy)
    u = NCDataset(d -> d["u_n"].var[:, :, [M1, M2], :], wfile("u_n_$BAND", w))
    v = NCDataset(d -> d["v_n"].var[:, :, [M1, M2], :], wfile("v_n_$BAND", w))
    nt = size(u, 4); Suu = zeros(nx, ny); Svv = zeros(nx, ny); Suv = zeros(nx, ny)
    @inbounds for t in 1:nt, j in 1:ny, i in 1:nx
        u1, u2, v1, v2 = Float64(u[i, j, 1, t]), Float64(u[i, j, 2, t]), Float64(v[i, j, 1, t]), Float64(v[i, j, 2, t])
        Suu[i, j] += u1 * u2; Svv[i, j] += v1 * v2; Suv[i, j] += (u1 * v2 + v1 * u2) / 2
    end
    Suu ./= nt; Svv ./= nt; Suv ./= nt; u = v = nothing
    chk = -2RHO0 .* (T11 .* Suu .+ (T12 .+ T21) .* Suv .+ T22 .* Svv)
    Tn = sqrt.(T11 .^ 2 .+ T22 .^ 2 .+ (T12 .+ T21) .^ 2 ./ 2)
    Sn = sqrt.(Suu .^ 2 .+ 2 .* Suv .^ 2 .+ Svv .^ 2)
    return (; Tn, Sn, chk, div = T11 .+ T22)
end
sym21(w) = NCDataset(d -> (v = "Rn1_$BAND"; Float64.(d[v].var[:, :, M1+1, M2+1] .+ d[v].var[:, :, M2+1, M1+1])), wfile("Rn1_$BAND", w))
sym21_mean() = NCDataset(d -> (v = "Rn1_$BAND"; Float64.(d[v].var[:, :, M1+1, M2+1] .+ d[v].var[:, :, M2+1, M1+1])),
                         joinpath(mean_root, "tmean", "Rn1_$(BAND)_tmean_win$(@sprintf("%02d-%02d", first(TWIN), last(TWIN))).nc"))

lon, lat, h, mk, dA = pair_geo(); h = Float64.(h)
pm, pn = NCDataset(g -> (g["pm"].var[:, :], g["pn"].var[:, :]), GRID)
dx, dy = Float32.(rho_spacing(pm, pn)[1]), Float32.(rho_spacing(pm, pn)[2])
z0r, dz0 = s_stretch(HIS, h)
wcor(a, b) = (w = dA[mk] ./ sum(dA[mk]); a = a[mk] .- sum(w .* a[mk]); b = b[mk] .- sum(w .* b[mk]);
              sum(w .* a .* b) / sqrt(sum(w .* a .^ 2) * sum(w .* b .^ 2)))

# ---------------------------------------------------------------- Fig A: ‖T‖, ‖S‖, −2ρ0 T:S, file, per window
R = Dict{Int, Any}()
for w in WB
    t0 = time(); R[w] = (tensor_TS(w, h, dx, dy, z0r, dz0)..., file = sym21(w)); GC.gc()
    r = R[w]
    @printf("win %d: corr(−2ρ0 T:S, file sym(2,1)) = %.4f, rms ratio %.4f, ∫ %.4f vs %.4f GW  (%.1f min)\n", w, wcor(r.chk, r.file),
            sqrt(sum(r.chk[mk] .^ 2 .* dA[mk]) / sum(r.file[mk] .^ 2 .* dA[mk])), sum(r.chk[mk] .* dA[mk]) / 1e9,
            sum(r.file[mk] .* dA[mk]) / 1e9, (time() - t0) / 60)
end
q98(f) = quantile(abs.(vcat([f(R[w])[mk] for w in WB]...)), 0.98)
limT = q98(r -> r.Tn); limS = 1e4 * q98(r -> r.Sn); limR = round(1e3 * q98(r -> r.file); sigdigits = 1)
fig = Figure(; figkw(18, 4.6 * length(WB) + 2.6)..., backgroundcolor = :white)
Label(fig[0, 1:4], "Rn1 sym(2,1) = −2ρ₀ T : S, background T vs wave cross-covariance S, $BAND"; halign = :left, font = :bold, fontsize = 11)
Label(fig[1, 1:4], "‖T‖ = |sym. part of ∫∇U φ₁φ₂ dz| (divergence + strain; vorticity drops out of T:S);  ‖S‖ = |½(⟨u₁u₂⟩ + ⟨u₂u₁⟩)|\n" *
      "hotspot of ‖T‖ under the sym(2,1) signal: real exchange; smooth ‖T‖ and only ‖S‖ peaks: the mode 1–2 beat\n$MASK_TXT; $MOOR_TXT";
      halign = :left, justification = :left, fontsize = 8, color = INK2)
cols = [("‖T‖  [m s⁻¹]", r -> r.Tn, 1.0, (0, limT), :Blues), ("‖S‖  [cm² s⁻²]", r -> r.Sn, 1e4, (0, limS), :Oranges),
        ("−2ρ₀ T:S  [mW m⁻²]", r -> r.chk, 1e3, (-limR, limR), Reverse(:RdBu)), ("file sym(2,1)  [mW m⁻²]", r -> r.file, 1e3, (-limR, limR), Reverse(:RdBu))]
hms = Any[nothing for _ in 1:4]; nr = length(WB)
for (k, w) in enumerate(WB), (c, (ttl, f, sc, cr, cm)) in enumerate(cols)
    r = R[w]; lastrow = k == nr
    ax = topdown_axis(fig[1 + k, c]; title = c == 1 ? "win $w   $ttl" : ttl, titlealign = :left, titlesize = 9,
                      xlabel = "", ylabel = "", xticklabelsvisible = lastrow, yticklabelsvisible = c == 1, xticklabelsize = 7.5, yticklabelsize = 7.5)
    clip = cm isa Symbol ? (; highclip = cm == :Blues ? colorant"#08306b" : colorant"#7f2704") : (; highclip = colorant"#67001f", lowclip = colorant"#053061")
    hms[c] = plot_curvilinear!(ax, lon, lat, ifelse.(mk, sc .* f(r), NaN); colormap = cm, colorrange = cr, nan_color = RGBf(0.86, 0.86, 0.86), clip...)
    contour!(ax, lon, lat, h; levels = [500, 1000, 3000], color = (:black, 0.4), linewidth = 0.5)
    add_moorings!(ax; ms = 5)
end
for (c, (ttl, _, _, _, _)) in enumerate(cols)
    Colorbar(fig[nr + 2, c], hms[c]; vertical = false, flipaxis = false, label = ttl, labelsize = 8, ticklabelsize = 7, height = 6)
end
colgap!(fig.layout, 5); rowgap!(fig.layout, 3)
savefig("rn1_beat_TS_sym21_$(BAND)_$MASK_TAG.png", fig)

# ---------------------------------------------------------------- Fig B: running integral along the beam
# beam axis: principal axis of the moorings on the line (local km coordinates), pointing offshore (+lat)
on = [n in ("M1", "M2", "M3", "M4") || n in ["CPIES$k" for k in 1:7] for n in MOOR.name]
lon0, lat0 = mean(MOOR.lon[on]), mean(MOOR.lat[on])
km(lo, la) = ((lo .- lon0) .* 111.32 .* cosd(lat0), (la .- lat0) .* 110.57)
mx, my = km(MOOR.lon[on], MOOR.lat[on])
ev = svd(hcat(mx .- mean(mx), my .- mean(my))).V[:, 1]; ev[2] < 0 && (ev = -ev)      # along-beam unit vector
X, Y = km(lon, lat); sa = X .* ev[1] .+ Y .* ev[2]; da = -X .* ev[2] .+ Y .* ev[1]  # along / across [km]
near = abs.(da) .< 3
sh = filter(k -> h[k] < 200, findall(near)); s0 = maximum(sa[sh])                  # last shelf point on the axis
sa .-= s0
strip = mk .& (abs.(da) .<= HALFW)
edges = floor(minimum(sa[strip]) / DS) * DS : DS : ceil(maximum(sa[strip]) / DS) * DS
sc = (edges[1:end-1] .+ edges[2:end]) ./ 2
bin = clamp.(floor.(Int, (sa .- edges[1]) ./ DS) .+ 1, 1, length(sc))
function running(F)
    b = zeros(length(sc))
    for k in findall(strip); b[bin[k]] += F[k] * dA[k]; end
    return b ./ 1e9, cumsum(b) ./ 1e9                                                # GW per bin, cumulative GW
end
ms_ = (km(MOOR.lon, MOOR.lat)[1] .* ev[1] .+ km(MOOR.lon, MOOR.lat)[2] .* ev[2]) .- s0     # moorings along s
RB = Dict(w => running(sym21(w)) for w in TWIN); Rm = running(sym21_mean())
@printf("beam axis: %.1f° from east, s = 0 at h = 200 m; strip ±%g km, %d mask points\n", atand(ev[2], ev[1]), HALFW, count(strip))
@printf("time mean: total %.4f GW; running integral at s = 0, 100, 200, 300, 400 km: %s GW\n", Rm[2][end],
        join([@sprintf("%.4f", Rm[2][argmin(abs.(sc .- s))]) for s in 0:100:400], ", "))
for w in TWIN; @printf("  win %d: total %+.4f GW, max |step| over 50 km %.4f GW\n", w, RB[w][2][end],
                       maximum(abs.(RB[w][2][11:end] .- RB[w][2][1:end-10]))); end

pal = [colorant"#257de0", colorant"#f47230", colorant"#00b894", colorant"#f2a600", colorant"#ee7fac", colorant"#6a4ce2"]
fig = Figure(; figkw(18, 13)..., backgroundcolor = :white)
Label(fig[0, 1:2], "Running integral of Rn1 sym(2,1) along the beam, $BAND, ±$(Int(HALFW)) km strip"; halign = :left, font = :bold, fontsize = 11)
Label(fig[1, 1:2], @sprintf("axis: line through M1–M4, CPIES1–7 (%.0f° from east), s = 0 at h = 200 m, s [km] marked on the left strip edge\n%s;  thin vertical lines in (b, c): moorings\n", atand(ev[2], ev[1]), MASK_TXT) *
      "interference only (beat ½-length ~95 km): wiggle around a flat line;  a real exchange: a step at the s where it happens";
      halign = :left, justification = :left, fontsize = 8, color = INK2)
# (a) map: time mean with the strip
axm = topdown_axis(fig[2:3, 1]; title = "(a) sym(2,1), mean of windows $(first(TWIN))–$(last(TWIN))", titlealign = :left, titlesize = 9.5,
                   xticklabelsize = 7.5, yticklabelsize = 7.5)
F = sym21_mean(); limm = round(1e3 * quantile(abs.(F[mk]), 0.98); sigdigits = 1)
hm = plot_curvilinear!(axm, lon, lat, ifelse.(mk, 1e3 .* F, NaN); colormap = Reverse(:RdBu), colorrange = (-limm, limm),
                       nan_color = RGBf(0.86, 0.86, 0.86), highclip = colorant"#67001f", lowclip = colorant"#053061")
contour!(axm, lon, lat, h; levels = [200, 1000, 3000], color = (:black, 0.4), linewidth = 0.5)
beam_ll(s, d) = (x = s .* ev[1] .- d .* ev[2]; y = s .* ev[2] .+ d .* ev[1]; (lon0 .+ x ./ (111.32 * cosd(lat0)), lat0 .+ y ./ 110.57))
sext = (edges[1] + s0, edges[end] + s0)
for d in (-HALFW, HALFW); lines!(axm, beam_ll(collect(sext), d)...; color = INK, linewidth = 0.8, linestyle = :dash); end
lines!(axm, beam_ll(collect(sext), 0.0)...; color = INK, linewidth = 1)
for s in 0:200:floor(Int, edges[end] / 200) * 200
    scatter!(axm, beam_ll(s + s0, HALFW)...; color = :white, strokecolor = INK, strokewidth = 1, markersize = 5)
    text!(axm, beam_ll(s + s0, HALFW)...; text = "$s", fontsize = 7, align = (:right, :bottom), offset = (-2, 1), color = INK)
end
add_moorings!(axm; ms = 5)
Colorbar(fig[4, 1], hm; vertical = false, flipaxis = false, label = "mW m⁻²", labelsize = 8, ticklabelsize = 7, height = 6)
# (b) cumulative, (c) per-km density
axk = (; xgridvisible = false, ygridcolor = (:black, 0.08), rightspinevisible = false, topspinevisible = false,
       leftspinecolor = INK2, bottomspinecolor = INK2, titlealign = :left, titlesize = 9.5)
axb = Axis(fig[2, 2]; title = "(b) cumulative ∫ from the shelf", ylabel = "GW", xticklabelsvisible = false, axk...)
axc = Axis(fig[3, 2]; title = "(c) per km of s", ylabel = "MW km⁻¹", xlabel = "s, distance along the beam from h = 200 m [km]", axk...)
for ax in (axb, axc)
    hlines!(ax, [0]; color = INK2, linewidth = 0.6)
    vlines!(ax, ms_[on]; color = (:black, 0.25), linewidth = 0.6)
end
for w in TWIN
    w in WB && continue
    lines!(axb, sc, RB[w][2]; color = (:black, 0.18), linewidth = 0.8); lines!(axc, sc, 1e3 .* RB[w][1] ./ DS; color = (:black, 0.18), linewidth = 0.8)
end
for (k, w) in enumerate(WB)
    lines!(axb, sc, RB[w][2]; color = pal[k], linewidth = 1.5, label = "win $w")
    lines!(axc, sc, 1e3 .* RB[w][1] ./ DS; color = pal[k], linewidth = 1.2)
end
lines!(axb, sc, Rm[2]; color = INK, linewidth = 2.2, label = "mean $(first(TWIN))–$(last(TWIN))")
lines!(axc, sc, 1e3 .* Rm[1] ./ DS; color = INK, linewidth = 2)
lines!(axb, [NaN], [NaN]; color = (:black, 0.18), linewidth = 0.8, label = "other windows")
linkxaxes!(axb, axc); xlims!(axc, max(edges[1], -100), edges[end])
Legend(fig[4, 2], axb; orientation = :horizontal, framevisible = false, labelsize = 8, patchsize = (16, 6), nbanks = 2)
colsize!(fig.layout, 1, Relative(0.42)); rowgap!(fig.layout, 4)
savefig("rn1_beat_running_sym21_$(BAND)_$MASK_TAG.png", fig)
