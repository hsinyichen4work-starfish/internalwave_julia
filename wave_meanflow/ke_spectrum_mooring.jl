#= ke_spectrum_mooring.jl
KE frequency spectrum at the French mooring (3.95 N, 45.13 W): model vs ADCP, velocity averaged over 150-300 m
(the ADCP has no good data near the surface; its 16-m bins cover ~46-360 m, all the time in 150-300 m).
  ADCP   /home/hchen54/French_mooring/adcp_newalgo_raw_corr_angle.nc: 30-min u, v (angle-corrected, east / north),
         bin depth z (m below the surface) changes with the mooring's tilt: at each time step the mean of the bins with
         WMF_KE_ZTOP <= z <= WMF_KE_ZBOT (at least 3 bins, else a gap); short gaps (<= 3 h) filled linearly
  model  mooring_extract/<run>/<run>_french.nc: 6-min u, v (east / north) on 5-m z levels; mean over the same depths,
         then block-averaged to 30 min (5 samples) to match the ADCP
Same period for both (default 2022-08-24 .. end of the run); the whole ADCP record (2021-10 .. 2023-11, longest gap-free
stretch) is drawn faint as context.
Per series: mean and linear trend removed; KE = (S_u + S_v)/2, one-sided [m² s⁻² / cpd]; Welch, Hann, WMF_KE_SEG-day
segments (15), 50 % overlap; Parseval check printed.
  WMF_RUN=design_1124_hycom_detide_2700 julia --project=. wave_meanflow/ke_spectrum_mooring.jl
Figure -> BASE/figure/<run>/wave_meanflow/ke_spectrum_mooring_french_<ztop>_<zbot>m.png (+ .txt, + ~/figure_check).
=#
using NCDatasets, CairoMakie, Printf, Statistics, Dates, DSP
include("/home/hchen54/internalwave_julia/function/fig_setup.jl")        # figkw, figsave

const RUN       = get(ENV, "WMF_RUN", "design_1124_hycom_detide_2700")
const BASE      = "/expanse/lustre/projects/uso102/hchen54/"
const ADCP      = "/home/hchen54/French_mooring/adcp_newalgo_raw_corr_angle.nc"
const MODEL     = BASE * "mooring_extract/$RUN/$(RUN)_french.nc"
const fig_dir   = BASE * "figure/$RUN/wave_meanflow"
const CHECK_DIR = expanduser("~/figure_check/$RUN")
const ZTOP      = parse(Float64, get(ENV, "WMF_KE_ZTOP", "150"))
const ZBOT      = parse(Float64, get(ENV, "WMF_KE_ZBOT", "300"))
const TSTART    = DateTime(get(ENV, "WMF_KE_TSTART", "2022-08-24"))
const SEG_DAYS  = parse(Float64, get(ENV, "WMF_KE_SEG", "15"))
const DT_MIN    = 30                                     # common sampling [min]
const fs        = 24 * 60 / DT_MIN                       # samples per day -> frequency in cpd
const INK, INK2 = colorant"#1a1a1a", colorant"#6b6b6b"
const C_OBS, C_MOD = colorant"#1a1a1a", colorant"#f47230" # ADCP: ink, model: categorical slot 2
const LAT       = 3.95
const Ω         = 7.2921e-5
const SUP       = Dict(zip("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
const POW10     = (10.0 .^ (-9:1), ["10" * map(c -> SUP[c], string(k)) for k in -9:1])

# ---------------------------------------------------------------- ADCP: depth mean on its own 30-min clock
to, uo, vo = NCDataset(ADCP) do d
    t = d["time"][:]; z = coalesce.(d["z"][:, :], NaN); u = coalesce.(d["u"][:, :], NaN); v = coalesce.(d["v"][:, :], NaN)
    nt = length(t); ua = fill(NaN, nt); va = fill(NaN, nt)
    for n in 1:nt
        k = [b for b in axes(z, 1) if ZTOP <= z[b, n] <= ZBOT && isfinite(u[b, n]) && isfinite(v[b, n])]
        length(k) >= 3 && (ua[n] = mean(u[k, n]); va[n] = mean(v[k, n]))
    end
    t, ua, va
end
dto = median(diff(Dates.value.(to))) / 60000
dto ≈ DT_MIN || error("ADCP sampling $dto min, expected $DT_MIN")

# fill gaps up to maxgap samples linearly; return the longest run without (remaining) gaps
function fill_short!(x, maxgap)
    n = length(x); i = 1
    while i <= n
        if isnan(x[i])
            j = i; while j <= n && isnan(x[j]); j += 1; end
            if i > 1 && j <= n && j - i <= maxgap
                for k in i:j-1; x[k] = x[i-1] + (x[j] - x[i-1]) * (k - i + 1) / (j - i + 1); end
            end
            i = j
        else
            i += 1
        end
    end
    x
end
function longest_run(ok)
    best = 1:0; s = 0
    for i in eachindex(ok)
        if ok[i]; s == 0 && (s = i); (i - s + 1 > length(best)) && (best = s:i)
        else s = 0 end
    end
    best
end
fill_short!(uo, 6); fill_short!(vo, 6)

# ---------------------------------------------------------------- model: depth mean, 6 min -> 30 min block means
tm, um, vm, hm = NCDataset(MODEL) do d
    t = d["time"][:]; z = d["z"][:]; k = findall(zz -> ZTOP <= -zz <= ZBOT, z)
    u = Float64.(d["u"][k, :]); v = Float64.(d["v"][k, :])                       # (z, time)
    t, vec(mean(u; dims = 1)), vec(mean(v; dims = 1)), d["h"][]
end
dtm = Dates.value(tm[2] - tm[1]) / 60000; nb = round(Int, DT_MIN / dtm)
nb * dtm ≈ DT_MIN || error("model sampling $dtm min does not divide $DT_MIN")
k0 = findfirst(>=(TSTART), tm); nblk = (length(tm) - k0 + 1) ÷ nb
blk(x) = [mean(x[k0+(b-1)*nb:k0+b*nb-1]) for b in 1:nblk]
tM = [tm[k0+(b-1)*nb] + Millisecond(round(Int, (nb - 1) * dtm * 30000)) for b in 1:nblk]     # block centres
uM = blk(um); vM = blk(vm)
any(isnan, uM) && error("NaN in the model depth mean")

# ADCP over the model period
ko = findall(t -> tM[1] - Minute(15) <= t <= tM[end] + Minute(15), to)
ok = isfinite.(uo[ko]) .& isfinite.(vo[ko])
all(ok) || @printf("ADCP: %d of %d records in the model period still missing after filling <= 3 h gaps; using the longest gap-free run\n",
                   count(!, ok), length(ok))
ko = ko[longest_run(ok)]
# whole ADCP record: longest gap-free run
kall = longest_run(isfinite.(uo) .& isfinite.(vo))

# ---------------------------------------------------------------- spectra
function detrend(x)
    t = collect(1.0:length(x)); t .-= mean(t)
    x .- mean(x) .- t .* (sum(t .* (x .- mean(x))) / sum(t .^ 2))
end
nseg = round(Int, SEG_DAYS * fs)
function kespec(u, v)
    ud, vd = detrend(u), detrend(v)
    su = welch_pgram(ud, nseg, nseg ÷ 2; fs, window = hanning); sv = welch_pgram(vd, nseg, nseg ÷ 2; fs, window = hanning)
    f = freq(su); E = (power(su) .+ power(sv)) ./ 2
    (; f, E, KV = (var(ud) + var(vd)) / 2, int = sum(E) * (f[2] - f[1]), nseg = (length(u) - nseg) ÷ (nseg ÷ 2) + 1)
end
S = [(name = "ADCP", txt = "ADCP (French mooring)", t = to[ko], u = uo[ko], v = vo[ko], color = C_OBS),
     (name = "model", txt = "model ($RUN)", t = tM, u = uM, v = vM, color = C_MOD)]
SP = [kespec(s.u, s.v) for s in S]
SPall = kespec(uo[kall], vo[kall])

CONST  = [("O1", 24 / 25.819), ("K1", 24 / 23.934), ("M2", 24 / 12.4206), ("S2", 2.0), ("M4", 2 * 24 / 12.4206), ("M6", 3 * 24 / 12.4206)]
finert = 2Ω * sind(LAT) * 86400 / 2π
BANDS  = [("< 0.5 cpd", 0.0, 0.5), ("diurnal 0.8–1.2", 0.8, 1.2), ("semidiurnal 1.7–2.2", 1.7, 2.2), ("> 2.2 cpd", 2.2, fs / 2 + 1)]
bandKE(s, f1, f2) = sum(s.E[(s.f .>= f1) .& (s.f .< f2)]) * (s.f[2] - s.f[1])
peak(s, fc) = s.E[argmin(abs.(s.f .- fc))]

mkpath(fig_dir); CHECK_DIR === nothing || mkpath(CHECK_DIR)
name = @sprintf("ke_spectrum_mooring_french_%d_%dm", ZTOP, ZBOT)
fmt(t) = Dates.format(t, "yyyy-mm-dd HH:MM")
open(joinpath(fig_dir, name * ".txt"), "w") do io
    for out in (stdout, io)
        @printf(out, "French mooring KE spectra, velocity averaged over %g-%g m, %d-min sampling; Welch %.0f-day Hann, 50%% overlap (df %.4f cpd)\n",
                ZTOP, ZBOT, DT_MIN, SEG_DAYS, SP[1].f[2] - SP[1].f[1])
        @printf(out, "model point h = %.0f m; f = %.3f cpd\n", hm, finert)
        for (s, p) in zip(vcat(S, [(txt = "ADCP whole record (longest gap-free run)", t = to[kall], u = uo[kall], v = vo[kall])]), vcat(SP, [SPall]))
            @printf(out, "\n%s: %s .. %s (%.1f days, %d segments)\n", s.txt, fmt(s.t[1]), fmt(s.t[end]), length(s.t) / fs, p.nseg)
            @printf(out, "  mean u %.3f, v %.3f m/s; Parseval: (var u + var v)/2 = %.5f, ∫KE df = %.5f m²/s² (%.1f %%)\n",
                    mean(s.u), mean(s.v), p.KV, p.int, 100 * p.int / p.KV)
            for (bn, f1, f2) in BANDS; @printf(out, "  %-22s %.5f m²/s²\n", bn, bandKE(p, f1, f2)); end
            for (cn, fc) in CONST; @printf(out, "  %-3s %.3f cpd: KE %.3e m²s⁻²/cpd\n", cn, fc, peak(p, fc)); end
        end
        @printf(out, "\nmodel / ADCP (same period), band KE:")
        for (bn, f1, f2) in BANDS; @printf(out, "  %s %.2f;", bn, bandKE(SP[2], f1, f2) / bandKE(SP[1], f1, f2)); end
        println(out)
    end
end

# ---------------------------------------------------------------- figure
t0 = S[2].t[1]; day(t) = Dates.value.(t .- t0) ./ 86_400_000
fig = Figure(; figkw(18, 17)..., backgroundcolor = :white)
Label(fig[0, 1:2], @sprintf("KE spectrum at the French mooring, %g–%g m mean: model vs ADCP", ZTOP, ZBOT); halign = :left, font = :bold, fontsize = 11)
Label(fig[1, 1:2], @sprintf("3.95°N, 45.13°W (h ≈ %.0f m);  same period: %s – %s\nboth at %d-min sampling (model: 6-min output, block-averaged)\n",
                            hm, Dates.format(S[2].t[1], "yyyy-mm-dd"), Dates.format(S[2].t[end], "yyyy-mm-dd"), DT_MIN) *
      @sprintf("ADCP: mean of the 16-m bins inside %g–%g m at each time (bin depths move with the mooring)\nmodel: mean of its 5-m z levels in the same range\n", ZTOP, ZBOT) *
      @sprintf("mean and linear trend removed;  KE = (S_u + S_v)/2;  Welch, Hann, %.0f-day segments, 50%% overlap;  dotted: f", SEG_DAYS);
      halign = :left, justification = :left, fontsize = 8, color = INK2)
Legend(fig[2, 1:2], [LineElement(color = C_OBS, linewidth = 1.5), LineElement(color = C_MOD, linewidth = 1.5),
                     LineElement(color = (C_OBS, 0.35), linewidth = 1)],
       ["ADCP, same period", "model", @sprintf("ADCP, whole record (%.0f days)", length(kall) / fs)];
       orientation = :horizontal, halign = :left, tellwidth = false, framevisible = false, labelsize = 8, patchsize = (16, 6), padding = (0, 0, 0, 0))
axs = [Axis(fig[2 + k, 1:2]; title = "($('a' + k - 1)) $comp, $(Int(ZTOP))–$(Int(ZBOT)) m mean", titlealign = :left, titlesize = 10,
            ylabel = "m/s", xlabel = k == 2 ? "days since $(Dates.format(t0, "yyyy-mm-dd"))" : "", xgridvisible = false,
            ygridcolor = (:black, 0.08), rightspinevisible = false, topspinevisible = false, leftspinecolor = INK2, bottomspinecolor = INK2)
       for (k, comp) in enumerate(["u (east)", "v (north)"])]
for (k, ax) in enumerate(axs)
    for s in S
        lines!(ax, day(s.t), k == 1 ? s.u : s.v; color = s.color, linewidth = 0.6)
    end
    xlims!(ax, 0, day(S[2].t)[end])
end
linkxaxes!(axs...)

axE = Axis(fig[5, 1]; title = "(c) KE spectrum", titlealign = :left, titlesize = 10, xscale = log10, yscale = log10,
           xlabel = "frequency [cpd]", ylabel = "KE [m² s⁻² / cpd]", xgridcolor = (:black, 0.06), ygridcolor = (:black, 0.06),
           rightspinevisible = false, topspinevisible = false, leftspinecolor = INK2, bottomspinecolor = INK2,
           xticks = [0.1, 0.2, 0.5, 1, 2, 4, 8, 16], xtickformat = v -> string.(v), yticks = POW10)
kf = SPall.f .> 0; lines!(axE, SPall.f[kf], SPall.E[kf]; color = (C_OBS, 0.35), linewidth = 1)
for (s, p) in zip(S, SP)
    k = p.f .> 0; lines!(axE, p.f[k], p.E[k]; color = s.color, linewidth = 1.6)
end
ymax = maximum(maximum(p.E[2:end]) for p in vcat(SP, [SPall]))
for (cn, fc) in CONST; vlines!(axE, [fc]; color = (:black, 0.25), linewidth = 0.6, linestyle = :dash); end
for (lab, fc, al) in (("O1", CONST[1][2], :right), ("K1", CONST[2][2], :left), ("M2", CONST[3][2], :right), ("S2", CONST[4][2], :left),
                      ("M4", CONST[5][2], :center), ("M6", CONST[6][2], :center))
    text!(axE, fc, ymax * 3; text = lab, align = (al, :bottom), fontsize = 7, color = INK2, offset = (al == :right ? -1 : al == :left ? 1 : 0, 0))
end
vlines!(axE, [finert]; color = (:black, 0.5), linewidth = 0.8, linestyle = :dot)
xlims!(axE, 1 / SEG_DAYS, fs / 2); ylims!(axE, nothing, ymax * 12)

axb = Axis(fig[5, 2]; title = "(d) KE per band (∫KE df)", titlealign = :left, titlesize = 10, yscale = log10, yticks = POW10,
           ylabel = "m² s⁻²", xticks = (1:length(BANDS), ["< 0.5\ncpd", "diurnal", "semi-\ndiurnal", "> 2.2\ncpd"]), xticklabelsize = 7.5,
           xgridvisible = false, ygridcolor = (:black, 0.06), rightspinevisible = false, topspinevisible = false,
           leftspinecolor = INK2, bottomspinecolor = INK2)
vals = [bandKE(p, b[2], b[3]) for b in BANDS, p in SP]; wbar = 0.38
for (c, s) in enumerate(S)
    xb = (1:length(BANDS)) .+ (c - 1.5) * wbar
    barplot!(axb, xb, vals[:, c]; width = wbar, color = s.color, fillto = 1e-6, strokecolor = :white, strokewidth = 1)
end
for b in eachindex(BANDS)
    text!(axb, b, maximum(vals[b, :]); text = @sprintf("×%.2f", vals[b, 2] / vals[b, 1]), align = (:center, :bottom), fontsize = 7,
          color = INK2, offset = (0, 3))
end
ylims!(axb, 1e-5, 5 * maximum(vals))
text!(axb, 0.02, 0.98; text = "label: model / ADCP", space = :relative, align = (:left, :top), fontsize = 7, color = INK2)
colsize!(fig.layout, 2, Relative(0.36)); rowsize!(fig.layout, 5, Relative(0.5)); rowgap!(fig.layout, 4); colgap!(fig.layout, 10)

figsave(joinpath(fig_dir, name * ".png"), fig)
CHECK_DIR === nothing || cp(joinpath(fig_dir, name * ".png"), joinpath(CHECK_DIR, name * ".png"); force = true)
println("saved ", joinpath(fig_dir, name * ".png"))
