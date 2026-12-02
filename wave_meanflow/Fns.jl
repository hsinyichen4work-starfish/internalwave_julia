#= Fns.jl
Steps 15-16 of wave_mean_flow.jl: the modal energy flux, its divergence and the energy, then the mode-n budget
(Siyanbola et al., JPO-D-26-0018-R2, Eqs. 9-11), modes n = 0..NMODE (mode 0 = u_bt, v_bt, p_bt; c0 = √(g H)).
Needs Ans.jl / ECs.jl (modal_amplitudes), gradients.jl, mode_projection.jl, meanflow_window.jl, mask_terms.jl.

Step 15, per window and band:
  Fn   = H ⟨pn un⟩                                   (Eq. 11)  [W m-1]   Fx, Fy along xi / eta
  ∇·Fn = pm pn [ ∂ξ(Fx / pn) + ∂η(Fy / pm) ]         flux form on the u / v faces (metric terms kept), so that
         Σ ∇·Fn dA over any set of cells = the flux through its edge exactly (Gauss): the area integral of −∇·Fn
         over the mask is the net flux into the mask, with no discretisation leak.
  En   = ⟨ ρ0 H |un|² / 2 + H pn² / (2 ρ0 cn²) ⟩       (Eq. 10)  [J m-2]
  ∂En/∂t within the window: (Ē_last − Ē_first) / Δt, Ē_first / Ē_last = mean of the instantaneous
         En(t) = ρ0 H |un(t)|² / 2 + H pn(t)² / (2 ρ0 cn²) over the first / last LT records (default 25 h ≈ two M2
         periods, which removes the KE <-> APE swing at 2ω), Δt = (nt − LT) records between the centres of the two blocks
         (72 − 25 = 47 h). This is the tendency that belongs with the window-mean terms; it follows the spring-neap cycle.
  H = h + ζbar (window mean), as in the An / Rn / EC terms. (mode_check.jl used H(t) inside the mean: differs by
  O(ζ/H), small off the shelf.)
  WIn  = ⟨un τξ + vn τη⟩ φn(0)                       [W m-2]   wind work on mode n (φ0 = 1; φn(0) at the top rho
         level of the window's modes). τ = sustr, svstr of the run's forcing (frc_dir/<frc_prefix><yyyymmdd>00.nc,
         hourly, u / v points -> rho), raw: the window mean keeps the part coherent with the band's velocity.
         The run's τ is prescribed ERA5 stress (absolute wind, no current feedback), so WIn has no fixed sign.
         Small (|WI1| < 0.005 GW over h200, tests/wind_WIn_test.jl) but cheap, so kept. frc_dir = nothing: no WI.
         A flux file written without WI gets it added (the other fields are not recomputed).
  -> mean_root/flux_<band>/flux_<band>_win<NNN>_<t0>.nc: Fx, Fy, divF, E, dEdt, WI (xi_rho, eta_rho, mode = 0..NMODE)

Step 16, the budget of each mode over the mask (mask_terms.jl), per window:
  ∂En/∂t = −∇·Fn + An + Rn + ECn + WIn + Dn
    ∂En/∂t   ∫ dEdt dA from step 15 (within-window tendency); if the files have none, the centred difference of
             ∫En dA between windows w−1 and w+1 (6 days apart: damps the spring-neap swing by ~25%)
    An, Rn, ECn = Σ_{m = 0..M} X[m, n] from step 12's AnRn_area_<tag>.nc (M = MRES: the resolved modes, as the paper;
             exchanges with m > M fall into Dn)
    WIn      ∫ WI dA from step 15 (NaN, and left out of Dn, for a window whose flux file has no WI)
    Dn       residual (dissipation + transfers to unresolved modes / other frequencies + errors)
  -> mean_root/budget/budget_<band>_<tag>_M<M>.txt and .nc (term, mode, window) [W]
=#

# ∇·F in flux form on a curvilinear grid: F at rho points, faces by averaging, metric pm = 1/dx, pn = 1/dy
function flux_div(Fx, Fy, pm, pn)
    nx, ny = size(Fx)
    fu = 0.5 .* (Fx[1:end-1, :] .+ Fx[2:end, :]) .* (2 ./ (pn[1:end-1, :] .+ pn[2:end, :]))   # Fξ dη on u faces (nx-1, ny)
    fv = 0.5 .* (Fy[:, 1:end-1] .+ Fy[:, 2:end]) .* (2 ./ (pm[:, 1:end-1] .+ pm[:, 2:end]))   # Fη dξ on v faces (nx, ny-1)
    d = fill(NaN, nx, ny)
    @views d[2:nx-1, 2:ny-1] .= pm[2:nx-1, 2:ny-1] .* pn[2:nx-1, 2:ny-1] .*
                                ((fu[2:nx-1, 2:ny-1] .- fu[1:nx-2, 2:ny-1]) .+ (fv[2:nx-1, 2:ny-1] .- fv[2:nx-1, 1:ny-2]))
    return d
end

# wind stress τξ, τη at rho points for the hourly times ts, from the daily forcing files (25 records 00..24 h)
function wind_stress_rho(ts, nx, ny; frc_dir, frc_prefix, t_ref)
    nt = length(ts); tx = zeros(Float32, nx, ny, nt); ty = similar(tx); got = falses(nt)
    for day in unique(floor.(ts, Day))
        f = joinpath(frc_dir, frc_prefix * Dates.format(day, "yyyymmdd") * "00.nc"); isfile(f) || error("missing $f")
        NCDataset(f) do d
            tf = t_ref .+ Millisecond.(round.(Int64, d["sms_time"].var[:] .* 86_400_000))
            for (k, t) in enumerate(ts)
                (got[k] || floor(t, Day) != day) && continue
                r = findfirst(==(t), tf); r === nothing && error("$t not in $f")
                u2rho!(view(tx, :, :, k:k), d["sustr"].var[:, :, r:r]); v2rho!(view(ty, :, :, k:k), d["svstr"].var[:, :, r:r])
                got[k] = true
            end
        end
    end
    all(got) || error("wind stress missing for $(count(!, got)) records")
    return tx, ty
end

# WIn = ⟨un τξ + vn τη⟩ φn(0) [W m-2] (xi_rho, eta_rho, mode = 0..nmode)
function wind_work(u, v, fw, bn, nmode; frc_dir, frc_prefix, t_ref)
    nx, ny, nm, nt = size(u)
    ts = t_ref .+ Millisecond.(round.(Int64, 1000 .* NCDataset(d -> d["ocean_time"].var[:], fw("u_n_$bn"))))
    length(ts) == nt || error("u_n has $(length(ts)) times, amplitudes $nt records")
    tx, ty = wind_stress_rho(ts, nx, ny; frc_dir, frc_prefix, t_ref)
    φ0 = NCDataset(d -> d["phi"].var[:, :, end, 1:nmode], fw("modes$nmode"))      # φn at the top rho level
    WI = zeros(nx, ny, nm)
    @inbounds for n in 1:nm, j in 1:ny, i in 1:nx
        s = 0.0
        for t in 1:nt; s += Float64(u[i, j, n, t]) * tx[i, j, t] + Float64(v[i, j, n, t]) * ty[i, j, t]; end
        WI[i, j, n] = s / nt * (n == 1 ? 1.0 : Float64(φ0[i, j, n-1]))
    end
    return WI
end
const WI_LONG = "<un taux + vn tauy> phin(0), wind work on mode n (forcing stress, raw)"

# step 15 driver
function window_flux(win, data_folder, mean_root; band, grid_file, nmode, windows = 1:win.nwin, LT = 25, dt = 3600,
                     t_ref = DateTime(1994, 1, 1), frc_dir = nothing, frc_prefix = "roms_era5_frc_2700m_", verbose = true)
    bn = band.name; nm = nmode + 1; tag = "flux_$bn"; od = joinpath(mean_root, tag); mkpath(od)
    his1 = joinpath(data_folder, win.td.files[1]); rho0 = NCDataset(d -> Float64(d.attrib["rho0"]), his1)
    h, pm, pn = NCDataset(g -> (Float64.(g["h"].var[:, :]), Float64.(g["pm"].var[:, :]), Float64.(g["pn"].var[:, :])), grid_file)
    nx, ny = size(h)
    tunits = "seconds since " * Dates.format(t_ref, "yyyy-mm-dd HH:MM:SS"); sec(t) = Dates.value(Millisecond(t - t_ref)) / 1000
    own = wave_owner(win); t0 = time(); wind = frc_dir !== nothing
    for w in windows
        fo = window_file(od, tag, w, win.t0[w])
        fw(name) = window_file(joinpath(mean_root, name), name, w, win.t0[w])
        if isfile(fo)
            if !wind || NCDataset(d -> haskey(d, "WI"), fo)
                verbose && println("  $tag window $w: done"); continue
            end
            u, v, _, _ = modal_amplitudes(fw, bn, nmode, nx, ny)              # done without WI: add it
            WI = wind_work(u, v, fw, bn, nmode; frc_dir, frc_prefix, t_ref)
            NCDataset(fo, "a") do ds
                defVar(ds, "WI", Float32.(WI), ("xi_rho", "eta_rho", "mode"); attrib = ["units" => "W m-2", "long_name" => WI_LONG])
            end
            verbose && @printf("  %s window %d: WI added, %.1f min\n", tag, w, (time() - t0) / 60)
            u = v = nothing; GC.gc(); continue
        end
        u, v, p, nt = modal_amplitudes(fw, bn, nmode, nx, ny)
        ζbar = NCDataset(d -> Float64.(d["zeta_window"].var[:, :, 1]), fw("zeta_window")); H = h .+ ζbar
        c = Array{Float64}(undef, nx, ny, nm); c[:, :, 1] .= sqrt.(G_ACC .* H)
        c[:, :, 2:end] .= NCDataset(d -> d["c"].var[:, :, 1:nmode], fw("modes$nmode"))
        nt > 2LT || error("window $w: $nt records, need > 2 LT = $(2LT) for the tendency")
        Fx = zeros(nx, ny, nm); Fy = similar(Fx); E = similar(Fx); D = similar(Fx); dEdt = similar(Fx)
        @inbounds for n in 1:nm, j in 1:ny, i in 1:nx
            pu = 0.0; pv = 0.0; es = 0.0; e1 = 0.0; e2 = 0.0
            ak = rho0 * H[i, j] / 2; ap = H[i, j] / (2rho0 * c[i, j, n]^2)
            for t in 1:nt
                q = Float64(p[i, j, n, t]); a = Float64(u[i, j, n, t]); b = Float64(v[i, j, n, t])
                pu += q * a; pv += q * b
                e = ak * (a^2 + b^2) + ap * q^2                       # instantaneous En(t)
                es += e; t <= LT && (e1 += e); t > nt - LT && (e2 += e)
            end
            Fx[i, j, n] = H[i, j] * pu / nt; Fy[i, j, n] = H[i, j] * pv / nt
            E[i, j, n] = es / nt
            dEdt[i, j, n] = (e2 - e1) / LT / ((nt - LT) * dt)
        end
        for n in 1:nm; D[:, :, n] .= flux_div(Fx[:, :, n], Fy[:, :, n], pm, pn); end
        WI = wind ? wind_work(u, v, fw, bn, nmode; frc_dir, frc_prefix, t_ref) : nothing
        rs = findall(==(w), own)
        NCDataset(fo * ".tmp", "c"; attrib = ["title" => "$tag: modal energy flux H<pn un>, its divergence and energy (Fns.jl)",
                                              "rho0" => rho0, "window" => w, "created" => string(now())]) do ds
            defDim(ds, "xi_rho", nx); defDim(ds, "eta_rho", ny); defDim(ds, "mode", nm); defDim(ds, "one", 1)
            defVar(ds, "mode", Int32.(0:nmode), ("mode",))
            for (name, a, un, ln) in (("Fx", Fx, "W m-1", "H <pn un>, along xi"), ("Fy", Fy, "W m-1", "H <pn vn>, along eta"),
                                      ("divF", D, "W m-2", "div of (Fx, Fy), flux form with metrics"),
                                      ("E", E, "J m-2", "rho0 H <|un|^2>/2 + H <pn^2>/(2 rho0 cn^2)"),
                                      ("dEdt", dEdt, "W m-2", "(mean E over the last LT records - over the first LT) / ((nt - LT) dt)"))
                defVar(ds, name, Float32.(a), ("xi_rho", "eta_rho", "mode"); attrib = ["units" => un, "long_name" => ln])
            end
            WI === nothing || defVar(ds, "WI", Float32.(WI), ("xi_rho", "eta_rho", "mode"); attrib = ["units" => "W m-2", "long_name" => WI_LONG])
            defVar(ds, "t_start", [sec(win.td.tdate[rs[1]])], ("one",); attrib = ["units" => tunits])
            defVar(ds, "t_end", [sec(win.td.tdate[rs[end]])], ("one",); attrib = ["units" => tunits])
            defVar(ds, "nrec", Int32[nt], ("one",))
        end
        mv(fo * ".tmp", fo; force = true)
        verbose && @printf("  %s window %d written, %.1f min\n", tag, w, (time() - t0) / 60)
        u = v = p = nothing; GC.gc()
    end
    return [window_file(od, tag, w, win.t0[w]) for w in windows]
end

# step 16: budget of modes 0..M over the mask, per window [W]
function modal_budget(win, mean_root; band, nmode, mres = 4, mask_tag = "h200_sp55",
                      an = ["An1", "An2", "An3", "An4", "An5"], rn = ["Rn1", "Rn2", "Rn3"], ec = ["EC1", "EC2", "EC3", "TC"],
                      verbose = true)
    bn = band.name; nw = win.nwin; M = mres
    mk, dA = NCDataset(d -> (d["mask"].var[:, :] .== 1, Float64.(d["dA"].var[:, :])), joinpath(mean_root, "mask", "mask_$mask_tag.nc"))
    # ∫ −∇·Fn dA and ∫ En dA per window
    divI = fill(NaN, nmode + 1, nw); EI = fill(NaN, nmode + 1, nw); dEdt = fill(NaN, nmode + 1, nw); inwin = true
    WIi = fill(NaN, nmode + 1, nw)
    for w in 1:nw
        f = window_file(joinpath(mean_root, "flux_$bn"), "flux_$bn", w, win.t0[w]); isfile(f) || continue
        D, E, T, Wd = NCDataset(f) do d
            opt(k) = haskey(d, k) ? d[k].var[:, :, :] : nothing
            d["divF"].var[:, :, :], d["E"].var[:, :, :], opt("dEdt"), opt("WI")
        end
        T === nothing && (inwin = false)
        Wd === nothing && @warn "flux_$bn window $w has no WI (run step 15 with the forcing): left out of D"
        for n in 1:nmode+1
            dn = view(D, :, :, n); en = view(E, :, :, n); ok = mk .& .!isnan.(dn)
            divI[n, w] = -sum(dn[ok] .* dA[ok]); EI[n, w] = sum(en[ok] .* dA[ok])
            T === nothing || (dEdt[n, w] = sum(view(T, :, :, n)[ok] .* dA[ok]))
            if Wd !== nothing
                wn = view(Wd, :, :, n); okw = ok .& .!isnan.(wn); WIi[n, w] = sum(wn[okw] .* dA[okw])
            end
        end
    end
    if !inwin                                                                 # old files: between-window difference
        tm = Dates.value.(win.tmid .- win.tmid[1]) ./ 1000                    # window centres [s]
        fill!(dEdt, NaN)
        for w in 2:nw-1; dEdt[:, w] .= (EI[:, w+1] .- EI[:, w-1]) ./ (tm[w+1] - tm[w-1]); end
    end
    # Σ_{m ≤ M} X[m, n] of every term, from step 12
    terms = [an; rn; ec]; X = Dict{String, Matrix{Float64}}()
    NCDataset(joinpath(mean_root, "mask", "AnRn_area_$mask_tag.nc")) do d
        for t in terms
            k = "$(t)_$(bn)_int"; haskey(d, k) || (@warn "no $k in AnRn_area_$mask_tag.nc (run step 12 with $t)"; continue)
            I = d[k][:, :, :]                                               # (mode_m, mode_n, window)
            X[t] = dropdims(sum(I[1:M+1, :, :], dims = 1), dims = 1)        # (mode_n, window)
        end
    end
    grp(ts) = sum((X[t] for t in ts if haskey(X, t)); init = zeros(nmode + 1, nw))
    A = grp(an); R = grp(rn); EC = grp(ec)
    Dres = dEdt .- divI .- A .- R .- EC .- ifelse.(isnan.(WIi), 0.0, WIi)
    od = joinpath(mean_root, "budget"); mkpath(od); fo = joinpath(od, "budget_$(bn)_$(mask_tag)_M$M.txt")
    wr = inwin ? (1:nw) : (2:nw-1)                     # windows with a tendency
    open(fo, "w") do io
        println(io, "# mode-n budget over mask_$mask_tag, band $bn, Σ_{m<=$M} X[m,n] [GW]; > 0 = mode n gains; D = residual")
        println(io, "# dE/dt = -div F + A + R + EC + WI + D;  TC included in EC (TC row 0 = generation); WI = wind work")
        @printf(io, "# %-4s %-4s %9s %9s %9s %9s %9s %9s %9s %9s\n", "win", "mode", "dE/dt", "-divF", "A", "R", "EC", "  TC", "WI", "D")
        for w in wr, n in 1:M+1
            tcn = haskey(X, "TC") ? X["TC"][n, w] : NaN
            @printf(io, "  %-4d %-4d %9.4f %9.4f %9.4f %9.4f %9.4f %9.4f %9.4f %9.4f\n", w, n - 1,
                    (1e-9 .* (dEdt[n, w], divI[n, w], A[n, w], R[n, w], EC[n, w], tcn, WIi[n, w], Dres[n, w]))...)
        end
    end
    # same in NetCDF: budget terms (mode, window) [W], energy [J], and each term's Σ_{m<=M} X[m, n]
    fn = replace(fo, r"\.txt$" => ".nc")
    NCDataset(fn * ".tmp", "c"; attrib = ["title" => "mode-n budget over mask_$mask_tag, band $bn (Fns.jl)",
                                          "budget" => "dEdt = -divF + A + R + EC + WI + D;  A, R, EC = sum_{m<=$M} X[m,n];  TC is part of EC",
                                          "dEdt_method" => inwin ? "within window: last - first $(25) h block means of E(t)" :
                                                                   "between windows: centred difference of E, w-1 to w+1",
                                          "mres" => M, "created" => string(now())]) do ds
        defDim(ds, "mode", nmode + 1); defDim(ds, "window", nw)
        defVar(ds, "mode", Int32.(0:nmode), ("mode",)); defVar(ds, "window", Int32.(1:nw), ("window",))
        for (name, a, ln) in (("dEdt", dEdt, "tendency of the mode-n energy over the mask"), ("divF", divI, "-int div Fn dA: net flux into the mask"),
                              ("A", A, "An1-An5"), ("R", R, "Rn1-Rn3"), ("EC", EC, "EC1-EC3 + TC"),
                              ("WI", WIi, "int WI dA: wind work on mode n (NaN = not computed, left out of D)"), ("D", Dres, "residual"))
            defVar(ds, name, a, ("mode", "window"); attrib = ["units" => "W", "long_name" => ln])
        end
        defVar(ds, "E", EI, ("mode", "window"); attrib = ["units" => "J", "long_name" => "window-mean mode-n energy over the mask"])
        for t in sort(collect(keys(X)))
            defVar(ds, t, X[t], ("mode", "window"); attrib = ["units" => "W", "long_name" => "sum_{m<=$M} $t[m,n]"])
        end
    end
    mv(fn * ".tmp", fn; force = true)
    verbose && println("wrote $fo\n      $fn")
    return (; dEdt, divI, A, R, EC, WI = WIi, X, D = Dres, E = EI)
end
