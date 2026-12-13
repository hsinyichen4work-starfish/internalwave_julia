#= rho_check_mooring.jl
Is the his "rho" in-situ or surface-pressure density?  At a mooring (default french), one his record:
  his rho + rho0 vs UNESCO (EOS-80) density from the his T, S at p = 0 and at the in-situ pressure, and the split-EOS
  in-situ density rho_is = rho1 + qp1 dpth (1 − qp2 dpth) (insitu_rho.jl) that the pipeline uses.
If his rho matches ρ(T, S, 0) the his field is rho1 (no compressibility) and the pipeline's rhoi is needed.
  WMF_RUN=design_1124_hycom_detide_2700 WMF_PLOT_MASK=h200_sp37 [WMF_MS_MOOR=french] julia --project=. wave_meanflow/rho_check_mooring.jl
-> fig_dir/rho_check_<moor>.png / .txt
=#
ENV["WMF_PLOT_FIGS"] = "none"
include("/home/hchen54/internalwave_julia/wave_meanflow/wave_mean_plotting.jl")
include("/home/hchen54/internalwave_julia/wave_meanflow/insitu_rho.jl")

# UNESCO 1981 (EOS-80): density at p = 0 and secant bulk modulus K(S, T, p), p in bar
function unesco_rho(S, T, p)
    rw = 999.842594 + T * (6.793952e-2 + T * (-9.095290e-3 + T * (1.001685e-4 + T * (-1.120083e-6 + T * 6.536332e-9))))
    r0 = rw + S * (0.824493 + T * (-4.0899e-3 + T * (7.6438e-5 + T * (-8.2467e-7 + T * 5.3875e-9)))) +
         S^1.5 * (-5.72466e-3 + T * (1.0227e-4 - 1.6546e-6T)) + 4.8314e-4 * S^2
    Kw = 19652.21 + T * (148.4206 + T * (-2.327105 + T * (1.360477e-2 - 5.155288e-5T)))
    K0 = Kw + S * (54.6746 + T * (-0.603459 + T * (1.09987e-2 - 6.1670e-5T))) + S^1.5 * (7.944e-2 + T * (1.6483e-2 - 5.3009e-4T))
    A = 3.239908 + T * (1.43713e-3 + T * (1.16092e-4 - 5.77905e-7T)) + S * (2.2838e-3 + T * (-1.0981e-5 - 1.6078e-6T)) + 1.91075e-4 * S^1.5
    B = 8.50935e-5 + T * (-6.12293e-6 + 5.2787e-8T) + S * (-9.9348e-7 + T * (2.0816e-8 + 9.1697e-10T))
    r0 / (1 - p / (K0 + p * (A + B * p)))
end

function rho_check(; moor = get(ENV, "WMF_MS_MOOR", "french"), rec = 1)
    fi, fj = NCDataset(g -> g["$(moor)_mor"][1:2], RUN_FILES[RUN].moor)
    i, j = round(Int, fi) + 1, round(Int, fj) + 1
    h = NCDataset(g -> Float64(g["h"][i, j]), GRID)
    his = let d = BASE * "$RUN/after_joint/"; d * first(filter(startswith("roms_his."), readdir(d))) end
    hc, Cr, rho0, r1, T, S, ζ, tt = NCDataset(his) do d
        (Float64(d.attrib["hc"]), Float64.(d.attrib["Cs_r"]), Float64(d.attrib["rho0"]), Float64.(d["rho"].var[i, j, :, rec]),
         Float64.(d["temp"].var[i, j, :, rec]), Float64.(d["salt"].var[i, j, :, rec]), Float64(d["zeta"].var[i, j, rec]), d["ocean_time"][rec])
    end
    N = length(Cr); sr = ((1:N) .- N .- 0.5) ./ N
    z0 = (hc .* sr .+ h .* Cr) ./ (hc + h); z = ζ .+ (ζ + h) .* z0; dpth = -z
    p = 0.1 .* rho0 .* 9.81 .* dpth ./ 1e5 .* 10        # bar (ρ0 g dpth, 1 bar = 1e5 Pa)
    ρhis = r1 .+ rho0
    ρ0u = unesco_rho.(S, T, 0.0); ρpu = unesco_rho.(S, T, p)
    ρis = similar(r1); rho_insitu!(reshape(ρis, 1, 1, N), reshape(r1, 1, 1, N), reshape(T, 1, 1, N), reshape(S, 1, 1, N), fill(ζ, 1, 1), fill(h, 1, 1), reshape(z0, 1, 1, N), rho0)
    ρis .+= rho0

    txt = joinpath(fig_dir, "rho_check_$(moor).txt")
    open(txt, "w") do io
        for o in (io, stdout)
            @printf(o, "# %s mooring (i %d, j %d), h = %.0f m, %s, rho0 = %.1f\n", moor, i, j, h, tt, rho0)
            println(o, "#  depth(m)   T      S     his rho+ρ0  UNESCO p=0  UNESCO in-situ  split-EOS rho_is  his−UNESCO0  his−UNESCOp  rho_is−UNESCOp")
            for k in N:-max(1, N ÷ 25):1
                @printf(o, "%9.1f %6.2f %6.3f %11.3f %11.3f %13.3f %15.3f %12.3f %12.3f %14.3f\n", dpth[k], T[k], S[k], ρhis[k], ρ0u[k], ρpu[k], ρis[k],
                        ρhis[k] - ρ0u[k], ρhis[k] - ρpu[k], ρis[k] - ρpu[k])
            end
            @printf(o, "rms over the column:  his − UNESCO(p=0) %.3f,  his − UNESCO(in situ) %.3f,  split-EOS rho_is − UNESCO(in situ) %.3f kg m⁻³\n",
                    sqrt(mean(abs2, ρhis .- ρ0u)), sqrt(mean(abs2, ρhis .- ρpu)), sqrt(mean(abs2, ρis .- ρpu)))
        end
    end
    CHECK_DIR === nothing || cp(txt, joinpath(CHECK_DIR, basename(txt)); force = true)

    fig = Figure(size = (1100, 750), fontsize = 14)
    Label(fig[0, 1:2], @sprintf("Is the ROMS his \"rho\" in situ?  %s mooring, h = %.0f m, %s", moor, h, tt); font = :bold, halign = :left)
    ax = Axis(fig[1, 1]; title = "(a) density profiles", xlabel = "ρ (kg m⁻³)", ylabel = "depth (m)", yreversed = true)
    lines!(ax, ρhis, dpth; color = :black, linewidth = 3, label = "his rho + ρ0")
    lines!(ax, ρ0u, dpth; color = :dodgerblue, linestyle = :dash, linewidth = 2, label = "UNESCO, p = 0")
    lines!(ax, ρpu, dpth; color = :tomato, linewidth = 2, label = "UNESCO, in-situ p")
    lines!(ax, ρis, dpth; color = :orange, linestyle = :dot, linewidth = 2.5, label = "split EOS ρ_is (pipeline rhoi)")
    axislegend(ax; position = :lb)
    ax2 = Axis(fig[1, 2]; title = "(b) differences", xlabel = "Δρ (kg m⁻³)", yreversed = true)
    lines!(ax2, ρhis .- ρ0u, dpth; color = :dodgerblue, linewidth = 2, label = "his − UNESCO(p = 0)")
    lines!(ax2, ρhis .- ρpu, dpth; color = :tomato, linewidth = 2, label = "his − UNESCO(in situ)")
    lines!(ax2, ρis .- ρpu, dpth; color = :orange, linewidth = 2, label = "ρ_is − UNESCO(in situ)")
    vlines!(ax2, 0; color = :gray60)
    axislegend(ax2; position = :lb)
    hideydecorations!(ax2; ticks = false, ticklabels = false, grid = false)
    savefig("rho_check_$(moor).png", fig)
end
rho_check()
