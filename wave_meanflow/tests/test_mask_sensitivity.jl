#= test_mask_sensitivity.jl
Mask sensitivity of the An / Rn terms: area integrals over h >= 200 m (the step-12 mask) against h >= 500 m, both
outside the 55-point sponge, from the time-mean maps (step 13, windows 2-9; the area integral of the time mean = the
time mean of the area integrals). Rn3 (∇B) and An5 (∇c) depend on horizontal gradients that are largest on the slope:
if their integrals change much more than the area does, a few slope points dominate them.
Printed per term: integral over h >= 200 and h >= 500 [GW], the slope band 200-500 m (integral, % of the h >= 200
total, and the band's share of the area), area means [mW m-2] over both masks, and the rms of the band vs the deep part.
  julia --project=. wave_meanflow/tests/test_mask_sensitivity.jl              # bp9_15, modes 0-4
  WMF_PLOT_BAND=hp28 WMF_PLOT_MMAX=10 WMF_HCUT=1000 julia --project=. wave_meanflow/tests/test_mask_sensitivity.jl
=#
using NCDatasets, Printf, Statistics

const R     = "/expanse/lustre/projects/uso102/hchen54/amazon_2700m_cmems_0801/meanflowdata/L72h_ov0.00/"
const BAND  = get(ENV, "WMF_PLOT_BAND", "bp9_15")
const MMAX  = parse(Int, get(ENV, "WMF_PLOT_MMAX", "4"))
const HCUT  = parse(Float64, get(ENV, "WMF_HCUT", "500"))
const TERMS = ["An1", "An2", "An3", "An4", "An5", "Rn1", "Rn2", "Rn3"]

mk, sp, h, dA = NCDataset(d -> (d["mask"][:, :] .== 1, d["sponge"][:, :] .== 1, Float64.(d["h"][:, :]), Float64.(d["dA"][:, :])),
                          R * "mask/mask_h200_sp55.nc")
m200 = mk                                   # h >= 200 m, outside the sponge (step 12)
mcut = mk .& (h .>= HCUT)                   # h >= HCUT, outside the sponge
band = m200 .& .!mcut                       # the slope band 200 m <= h < HCUT
A200, Acut, Ab = sum(dA[m200]), sum(dA[mcut]), sum(dA[band])
@printf("%s, modes 0-%d, time mean of windows 2-9. Area: h >= 200 m %.3e m2 (%d pts), h >= %g m %.3e m2 (%d pts), band 200-%g m = %.1f%% of the area\n\n",
        BAND, MMAX, A200, count(m200), HCUT, Acut, count(mcut), HCUT, 100 * Ab / A200)
@printf("%-4s | %9s %9s | %9s %7s | %11s %11s | %9s %9s %6s\n", "term", "∫h≥200", "∫h≥$(Int(HCUT))", "∫band", "%tot",
        "mean h≥200", "mean h≥$(Int(HCUT))", "rms band", "rms deep", "ratio")
@printf("%-4s | %9s %9s | %9s %7s | %11s %11s | %9s %9s %6s\n", "", "GW", "GW", "GW", "", "mW/m2", "mW/m2", "mW/m2", "mW/m2", "")
for t in TERMS
    v = "$(t)_$BAND"
    F = NCDataset(d -> dropdims(sum(Float64.(d[v].var[:, :, 1:MMAX+1, 1:MMAX+1]), dims = (3, 4)), dims = (3, 4)),
                  R * "tmean/$(v)_tmean_win02-09.nc")
    I200 = sum(F[m200] .* dA[m200]); Icut = sum(F[mcut] .* dA[mcut]); Ib = I200 - Icut
    rb = sqrt(sum(F[band] .^ 2 .* dA[band]) / Ab); rd = sqrt(sum(F[mcut] .^ 2 .* dA[mcut]) / Acut)
    @printf("%-4s | %9.4f %9.4f | %9.4f %6.0f%% | %11.4f %11.4f | %9.3f %9.3f %6.1f\n", t, I200 / 1e9, Icut / 1e9, Ib / 1e9,
            100 * Ib / I200, 1e3 * I200 / A200, 1e3 * Icut / Acut, 1e3 * rb, 1e3 * rd, rb / rd)
end
@printf("\n%%tot: share of the h >= 200 m integral from the band (the band is %.1f%% of the area). ratio = rms band / rms deep.\n", 100 * Ab / A200)
