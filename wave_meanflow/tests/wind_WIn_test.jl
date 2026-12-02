#= wind_WIn_test.jl
Is the wind work on the modes needed to close the mode-n budget of Fns.jl (step 16)?
  WI_n = ⟨un τξ + vn τη⟩ φn(0)          [W m-2]   (wind stress τ in N m-2 against the mode-n surface velocity un φn(0))
  u, v: hourly modal amplitudes of the band (mode 0 = u_bt, v_bt moved to rho, φ0 = 1; modes ≥ 1 = u_n, v_n of step 9)
  φn(0): φn at the top rho level (modes10 of the window); τ: sustr, svstr of the run's ERA5 forcing
         (input_cmems/frc_era5/roms_era5_frc_2700m_<yyyymmdd>00.nc, hourly, u / v points -> rho), raw (not band-passed):
         the window mean keeps only the part of τ that is coherent with the band's velocity.
  ⟨⟩ the window mean (72 h), area integral over the mask (mask_<tag>.nc: kept points, dA), per window, modes 0..MMAX.
Decision (mode 1): |WI_1| < 0.01 GW in every window -> wind work is neglected in the budget. Also compared with the
grouped mode-1 terms of step 12 (A = Σ An, R = Σ Rn, Σ_{m<=MMAX} X[m, 1]).
  julia --project=. wave_meanflow/tests/wind_WIn_test.jl                       # bp9_15, h200_sp55
  WMF_PLOT_BAND=hp28 WMF_PLOT_MASK=h500_sp55 julia --project=. wave_meanflow/tests/wind_WIn_test.jl
-> prints the table; mean_root/budget/wind_WI_<band>_<mask>.txt
=#
using NCDatasets, Printf, Statistics, Dates

const RUN       = get(ENV, "WMF_RUN", "amazon_2700m_cmems_0801")
const BASE      = "/expanse/lustre/projects/uso102/hchen54/"
const mean_root = BASE * "$RUN/meanflowdata/L72h_ov0.00"
const FRC_DIR   = BASE * "input_cmems/frc_era5"
const BAND      = get(ENV, "WMF_PLOT_BAND", "bp9_15")
const MASK_TAG  = get(ENV, "WMF_PLOT_MASK", "h200_sp55")
const MMAX      = parse(Int, get(ENV, "WMF_PLOT_MMAX", "4"))
const NMODE     = 10
const T_REF     = DateTime(1994, 1, 1)
const LIMIT     = 0.01e9                                              # [W]: the 0.01 GW threshold for mode 1

wf(v, w) = (d = joinpath(mean_root, v); joinpath(d, first(filter(x -> occursin(@sprintf("_win%03d_", w), x), readdir(d)))))
u2r(a) = (nx = size(a, 1) + 1; r = similar(a, nx, size(a, 2), size(a, 3)); r[1, :, :] .= a[1, :, :]; r[nx, :, :] .= a[end, :, :];
          r[2:nx-1, :, :] .= 0.5f0 .* (a[1:end-1, :, :] .+ a[2:end, :, :]); r)
v2r(a) = (ny = size(a, 2) + 1; r = similar(a, size(a, 1), ny, size(a, 3)); r[:, 1, :] .= a[:, 1, :]; r[:, ny, :] .= a[:, end, :];
          r[:, 2:ny-1, :] .= 0.5f0 .* (a[:, 1:end-1, :] .+ a[:, 2:end, :]); r)

# τξ, τη at rho points for the hourly times ts: from the daily forcing files (records 00..24 h, the 24 h one = next day's 00 h)
function wind_stress(ts)
    nt = length(ts); tx = nothing; ty = nothing
    for day in unique(floor.(ts, Day))
        f = joinpath(FRC_DIR, "roms_era5_frc_2700m_$(Dates.format(day, "yyyymmdd"))00.nc"); isfile(f) || error("missing $f")
        NCDataset(f) do d
            tf = T_REF .+ Millisecond.(round.(Int64, d["sms_time"].var[:] .* 86_400_000))
            for (k, t) in enumerate(ts)
                floor(t, Day) == day || continue
                r = findfirst(==(t), tf); r === nothing && error("$t not in $f")
                sx = u2r(d["sustr"].var[:, :, r:r]); sy = v2r(d["svstr"].var[:, :, r:r])
                tx === nothing && (tx = zeros(Float32, size(sx, 1), size(sx, 2), nt); ty = similar(tx))
                tx[:, :, k] .= sx[:, :, 1]; ty[:, :, k] .= sy[:, :, 1]
            end
        end
    end
    return tx, ty
end

mk, dA = NCDataset(d -> (d["mask"].var[:, :] .== 1, Float64.(d["dA"].var[:, :])), joinpath(mean_root, "mask", "mask_$MASK_TAG.nc"))
windows = 1:10; nm = MMAX + 1
WI = fill(NaN, nm, length(windows)); TAU = fill(NaN, length(windows))
for w in windows
    ts = T_REF .+ Millisecond.(round.(Int64, 1000 .* NCDataset(d -> d["ocean_time"].var[:], wf("u_n_$BAND", w))))
    tx, ty = wind_stress(ts)
    TAU[w] = mean(sqrt.(dropdims(mean(tx .^ 2 .+ ty .^ 2, dims = 3), dims = 3))[mk])                # rms |τ| over the mask [N m-2]
    φs = NCDataset(d -> d["phi"].var[:, :, end, 1:MMAX], wf("modes$NMODE", w))   # φn at the top rho level
    for n in 0:MMAX
        if n == 0
            u = u2r(NCDataset(d -> d["u_bt_$BAND"].var[:, :, :], wf("u_bt_$BAND", w)))
            v = v2r(NCDataset(d -> d["v_bt_$BAND"].var[:, :, :], wf("v_bt_$BAND", w))); φ = ones(Float32, size(mk))
        else
            u = NCDataset(d -> d["u_n"].var[:, :, n, :], wf("u_n_$BAND", w)); v = NCDataset(d -> d["v_n"].var[:, :, n, :], wf("v_n_$BAND", w))
            φ = φs[:, :, n]
        end
        size(u, 3) == length(ts) || error("window $w mode $n: $(size(u, 3)) records, $(length(ts)) times")
        wi = dropdims(mean(u .* tx .+ v .* ty, dims = 3), dims = 3) .* φ          # [W m-2]
        ok = mk .& .!isnan.(wi)
        WI[n+1, w] = sum(wi[ok] .* dA[ok])
    end
    @printf("  window %2d: rms|τ| %.3f N/m², WI modes 0-%d: %s GW\n", w, TAU[w], MMAX, join([@sprintf("%9.5f", 1e-9 * x) for x in WI[:, w]], ""))
end

# grouped mode-1 terms of step 12 (Σ_{m<=MMAX} X[m, 1]) for comparison
A1, R1 = NCDataset(joinpath(mean_root, "mask", "AnRn_area_$MASK_TAG.nc")) do d
    g(ts) = [sum(sum(d["$(t)_$(BAND)_int"][1:MMAX+1, 2, i]) for t in ts) for i in 1:length(windows)]
    g(["An1", "An2", "An3", "An4", "An5"]), g(["Rn1", "Rn2", "Rn3"])
end
small = min.(abs.(A1), abs.(R1))
ok1 = all(abs.(WI[2, :]) .< LIMIT)
od = joinpath(mean_root, "budget"); mkpath(od); fo = joinpath(od, "wind_WI_$(BAND)_$(MASK_TAG).txt")
open(fo, "w") do io
    for o in (stdout, io)
        println(o, "\nwind work WI_n = <un τξ + vn τη> φn(0) over mask_$MASK_TAG, band $BAND [GW]; τ: ERA5 forcing of the run (raw)")
        @printf(o, "  %-4s %8s %s %10s %10s %8s\n", "win", "rms|τ|", join([@sprintf("%9s", "WI$n") for n in 0:MMAX]), "A1", "R1", "|WI1|/min")
        for w in windows
            @printf(o, "  %-4d %8.3f %s %10.4f %10.4f %7.1f%%\n", w, TAU[w], join([@sprintf("%9.5f", 1e-9 * x) for x in WI[:, w]]),
                    1e-9 * A1[w], 1e-9 * R1[w], 100 * abs(WI[2, w]) / small[w])
        end
        @printf(o, "  max |WI1| = %.5f GW (window %d); max |WI_n|, n = 0..%d: %.5f GW\n", 1e-9 * maximum(abs, WI[2, :]),
                argmax(abs.(WI[2, :])), MMAX, 1e-9 * maximum(abs, WI))
        println(o, ok1 ? "  -> |WI1| < 0.01 GW in every window: wind work on the $BAND modes is negligible for the budget" :
                         "  -> |WI1| reaches 0.01 GW: keep the wind work in the budget")
    end
end
println("wrote $fo")
