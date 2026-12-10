#= heave_compress.jl
Which −∂ρ̄/∂z belongs in P̂ of heave_K (baroclinic_modes.jl)?
Under a pure barotropic lift ξ = ζ (z + h)/H the s-level follows the parcel: T, S, rho1 at level k are unchanged and
only dpth = −z_k moves, so rho_is(t, k) = ρ̄_is(k) − c(k) ξ with c = ∂rho_is/∂dpth|_{T,S} = qp1 (1 − 2 qp2 dpth).
The fixed-z route subtracts ρ̄_is(z_k(t)) = ρ̄_is(k) + ∂zρ̄_is ξ, so
  ρ′_heave = (−∂zρ̄_is − c) ξ        (locally referenced, ≈ ρ0 N²/g)
not −∂zρ̄_is ξ (in-situ gradient, used by heave_K): the excess c ξ ≈ (ρ0 g/c_s²) ξ is the parcel's decompression.
c from the window means: qp1 dpth (1 − qp2 dpth) = ρ̄_is − ρ̄1 (rhoi_window − rho_window), to O(ζ/H).
Box h ≥ 1000 m (mode1_fft.jl), window WMF_HEAVE_WIN (default 5), modes 1..10:
  K_n from  (A) in-situ gradient (stored correction)  (B) −∂zρ̄_is − c  (C) TEOS-10 ρ0 N²/g
  per mode: median K/(ρ0 g), median B/A, rms((K_A − K_B) ζ_wave) / rms(p_n stored), rms(K_A ζ_wave) / rms(p_n)
  P̂(z) profile of the deepest column for A, B, C
-> heave_compress_<band>_win<w>.txt
=#
using Printf, Statistics
include("/home/hchen54/internalwave_julia/wave_meanflow/mode1_heave.jl")       # heave_profile, mdrdz
include("/home/hchen54/internalwave_julia/wave_meanflow/insitu_rho.jl")         # EOS_QP2

const WC = parse(Int, get(ENV, "WMF_HEAVE_WIN", "5"))

function compress_main(band = BAND, w = WC)
    h = NCDataset(g -> Float64.(g["h"][:, :]), GRID)
    mf = joinpath(mean_root, "mask", "mask_$MASK_TAG.nc")
    sp = NCDataset(d -> (d["sponge"][:, :] .== 1) .| (d["edge"][:, :] .== 1), mf)
    ok = .!sp .& (h .>= HMIN_FFT)
    I = findall(ok); i1, i2 = extrema(getindex.(I, 1)); j1, j2 = extrema(getindex.(I, 2))
    box = (i1:i2, j1:j2); nx, ny = length(box[1]), length(box[2]); m = ok[box...]; hb = h[box...]
    rho0 = NCDataset(d -> Float64(d.attrib["rho0"]), HIS1); g = 9.81
    ζbar = NCDataset(ds -> Float64.(ds["zeta_window"].var[:, :, 1][box...]), winfile("zeta_window", w))
    z0r, dz0 = s_stretch(HIS1, hb)
    ρi = NCDataset(ds -> Float64.(ds["rhoi_window"].var[box..., :, 1]), winfile("rhoi_window", w))
    ρ1 = NCDataset(ds -> Float64.(ds["rho_window"].var[box..., :, 1]), winfile("rho_window", w))
    N2 = NCDataset(ds -> Float64.(ds["N2"].var[box..., :, 1]), winfile("N2", w))
    φ = NCDataset(ds -> Float64.(ds["phi"].var[box..., :, :]), winfile("modes10", w))
    Ns = size(ρi, 3); nm = size(φ, 4)
    KA = fill(NaN, nx, ny, nm); KB = fill(NaN, nx, ny, nm); KC = fill(NaN, nx, ny, nm)
    hmax = 0.0; prof = nothing
    for j in 1:ny, i in 1:nx
        m[i, j] || continue
        H = hb[i, j] + ζbar[i, j]
        zr = ζbar[i, j] .+ H .* z0r[i, j, :]; Hz = H .* dz0[i, j, :]
        all(isfinite, φ[i, j, :, 1]) && all(isfinite, ρi[i, j, :]) || continue
        dp = -zr
        c = (ρi[i, j, :] .- ρ1[i, j, :]) ./ (dp .* (1 .- EOS_QP2 .* dp)) .* (1 .- 2EOS_QP2 .* dp)   # ∂rho_is/∂dpth at fixed T, S
        qA = mdrdz(ρi[i, j, :], zr); qB = qA .- c
        qC = rho0 / g .* 0.5 .* (N2[i, j, 1:Ns] .+ N2[i, j, 2:Ns+1])
        PA = heave_profile(qA, zr, Hz, hb[i, j], H); PB = heave_profile(qB, zr, Hz, hb[i, j], H)
        PC = heave_profile(qC, zr, Hz, hb[i, j], H)
        for n in 1:nm
            f = φ[i, j, :, n]
            KA[i, j, n] = sum(PA .* f .* Hz) / H; KB[i, j, n] = sum(PB .* f .* Hz) / H; KC[i, j, n] = sum(PC .* f .* Hz) / H
        end
        hb[i, j] > hmax && (hmax = hb[i, j]; prof = (zr, PA, PB, PC, c, qA, qB, qC))
    end
    ρi = ρ1 = N2 = φ = nothing; GC.gc()

    ζw = NCDataset(ds -> Float32.(ds["zeta_wave_$band"].var[box..., :]), winfile("zeta_wave_$band", w))
    nt = size(ζw, 3)
    io = open(joinpath(fig_dir, "heave_compress_$(band)_win$(w).txt"), "w")
    for o in (io, stdout)
        println(o, "# which −∂ρ̄/∂z in heave_K: $band, window $w, box h ≥ $(HMIN_FFT) m outside the sponge, $(count(m)) columns × $nt h")
        println(o, "# A in-situ gradient (stored), B −∂zρ̄_is − ∂ρ_is/∂dpth|TS (parcel decompression removed), C TEOS ρ0N²/g")
        println(o, "# mode  K_A/(ρ0g)  K_B/(ρ0g)  K_C/(ρ0g)   med B/A   med C/A   rms(K_Aζ)/rms(p_n)  rms((K_A−K_B)ζ)/rms(p_n)")
    end
    for n in 1:nm
        p = NCDataset(ds -> Float32.(ds["p_n"].var[box..., n, :]), winfile("p_n_$band", w))
        gq = m .& isfinite.(KA[:, :, n]) .& isfinite.(KB[:, :, n])
        sp2 = 0.0; sa = 0.0; sd = 0.0
        for t in 1:nt
            P = @view p[:, :, t]; Z = @view ζw[:, :, t]
            @inbounds for j in 1:ny, i in 1:nx
                gq[i, j] && isfinite(P[i, j]) || continue
                sp2 += P[i, j]^2; sa += (KA[i, j, n] * Z[i, j])^2; sd += ((KA[i, j, n] - KB[i, j, n]) * Z[i, j])^2
            end
        end
        a = KA[:, :, n][gq] ./ (rho0 * g); b = KB[:, :, n][gq] ./ (rho0 * g); cc = KC[:, :, n][gq] ./ (rho0 * g)
        for o in (io, stdout)
            @printf(o, "%4d  %10.5f %10.5f %10.5f   %7.3f   %7.3f   %12.3f   %18.3f\n", n, median(a), median(b), median(cc),
                    median(b ./ a), median(cc ./ a), sqrt(sa / sp2), sqrt(sd / sp2))
        end
        p = nothing; GC.gc()
    end
    zr, PA, PB, PC, c, qA, qB, qC = prof
    for o in (io, stdout)
        @printf(o, "\n# P̂(z) [Pa per m of ζ], deepest column h = %.0f m; c = ∂ρ_is/∂dpth [kg m⁻⁴]\n", hmax)
        println(o, "#      z      P_A      P_B      P_C   P_A−P_B        c      q_A      q_B      q_C")
        for k in length(zr):-3:1
            @printf(o, "%8.0f %8.3f %8.3f %8.3f %9.3f   %.2e %.2e %.2e %.2e\n", zr[k], PA[k], PB[k], PC[k], PA[k] - PB[k], c[k], qA[k], qB[k], qC[k])
        end
    end
    close(io)
end
abspath(PROGRAM_FILE) == (@__FILE__) && compress_main()
