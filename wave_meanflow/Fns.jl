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
  H = h + ζbar (window mean), as in the An / Rn / EC terms. (mode_check.jl used H(t) inside the mean: differs by
  O(ζ/H), small off the shelf.)
  -> mean_root/flux_<band>/flux_<band>_win<NNN>_<t0>.nc: Fx, Fy, divF, E (xi_rho, eta_rho, mode = 0..NMODE)

Step 16, the budget of each mode over the mask (mask_terms.jl), per window:
  ∂En/∂t = −∇·Fn + An + Rn + ECn + Dn          (wind terms left out: small for the tides; WI only matters for NIWs)
    ∂En/∂t   centred difference of ∫En dA between windows w−1 and w+1 (window means, 2 x 72 h apart);
             windows 1 and nwin get no tendency and no budget
    An, Rn, ECn = Σ_{m = 0..M} X[m, n] from step 12's AnRn_area_<tag>.nc (M = MRES: the resolved modes, as the paper;
             exchanges with m > M fall into Dn)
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

# step 15 driver
function window_flux(win, data_folder, mean_root; band, grid_file, nmode, windows = 1:win.nwin,
                     t_ref = DateTime(1994, 1, 1), verbose = true)
    bn = band.name; nm = nmode + 1; tag = "flux_$bn"; od = joinpath(mean_root, tag); mkpath(od)
    his1 = joinpath(data_folder, win.td.files[1]); rho0 = NCDataset(d -> Float64(d.attrib["rho0"]), his1)
    h, pm, pn = NCDataset(g -> (Float64.(g["h"].var[:, :]), Float64.(g["pm"].var[:, :]), Float64.(g["pn"].var[:, :])), grid_file)
    nx, ny = size(h)
    tunits = "seconds since " * Dates.format(t_ref, "yyyy-mm-dd HH:MM:SS"); sec(t) = Dates.value(Millisecond(t - t_ref)) / 1000
    own = wave_owner(win); t0 = time()
    for w in windows
        fo = window_file(od, tag, w, win.t0[w]); isfile(fo) && (verbose && println("  $tag window $w: done"); continue)
        fw(name) = window_file(joinpath(mean_root, name), name, w, win.t0[w])
        u, v, p, nt = modal_amplitudes(fw, bn, nmode, nx, ny)
        ζbar = NCDataset(d -> Float64.(d["zeta_window"].var[:, :, 1]), fw("zeta_window")); H = h .+ ζbar
        c = Array{Float64}(undef, nx, ny, nm); c[:, :, 1] .= sqrt.(G_ACC .* H)
        c[:, :, 2:end] .= NCDataset(d -> d["c"].var[:, :, 1:nmode], fw("modes$nmode"))
        Fx = zeros(nx, ny, nm); Fy = similar(Fx); E = similar(Fx); D = similar(Fx)
        @inbounds for n in 1:nm, j in 1:ny, i in 1:nx
            pu = 0.0; pv = 0.0; ke = 0.0; pe = 0.0
            for t in 1:nt
                q = Float64(p[i, j, n, t]); a = Float64(u[i, j, n, t]); b = Float64(v[i, j, n, t])
                pu += q * a; pv += q * b; ke += a^2 + b^2; pe += q^2
            end
            Fx[i, j, n] = H[i, j] * pu / nt; Fy[i, j, n] = H[i, j] * pv / nt
            E[i, j, n] = rho0 * H[i, j] * ke / (2nt) + H[i, j] * pe / (2nt * rho0 * c[i, j, n]^2)
        end
        for n in 1:nm; D[:, :, n] .= flux_div(Fx[:, :, n], Fy[:, :, n], pm, pn); end
        rs = findall(==(w), own)
        NCDataset(fo * ".tmp", "c"; attrib = ["title" => "$tag: modal energy flux H<pn un>, its divergence and energy (Fns.jl)",
                                              "rho0" => rho0, "window" => w, "created" => string(now())]) do ds
            defDim(ds, "xi_rho", nx); defDim(ds, "eta_rho", ny); defDim(ds, "mode", nm); defDim(ds, "one", 1)
            defVar(ds, "mode", Int32.(0:nmode), ("mode",))
            for (name, a, un, ln) in (("Fx", Fx, "W m-1", "H <pn un>, along xi"), ("Fy", Fy, "W m-1", "H <pn vn>, along eta"),
                                      ("divF", D, "W m-2", "div of (Fx, Fy), flux form with metrics"),
                                      ("E", E, "J m-2", "rho0 H <|un|^2>/2 + H <pn^2>/(2 rho0 cn^2)"))
                defVar(ds, name, Float32.(a), ("xi_rho", "eta_rho", "mode"); attrib = ["units" => un, "long_name" => ln])
            end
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
    divI = fill(NaN, nmode + 1, nw); EI = fill(NaN, nmode + 1, nw)
    for w in 1:nw
        f = window_file(joinpath(mean_root, "flux_$bn"), "flux_$bn", w, win.t0[w]); isfile(f) || continue
        D, E = NCDataset(d -> (d["divF"].var[:, :, :], d["E"].var[:, :, :]), f)
        for n in 1:nmode+1
            dn = view(D, :, :, n); en = view(E, :, :, n); ok = mk .& .!isnan.(dn)
            divI[n, w] = -sum(dn[ok] .* dA[ok]); EI[n, w] = sum(en[ok] .* dA[ok])
        end
    end
    tm = Dates.value.(win.tmid .- win.tmid[1]) ./ 1000                      # window centres [s]
    dEdt = fill(NaN, nmode + 1, nw)
    for w in 2:nw-1; dEdt[:, w] .= (EI[:, w+1] .- EI[:, w-1]) ./ (tm[w+1] - tm[w-1]); end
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
    Dres = dEdt .- divI .- A .- R .- EC
    od = joinpath(mean_root, "budget"); mkpath(od); fo = joinpath(od, "budget_$(bn)_$(mask_tag)_M$M.txt")
    open(fo, "w") do io
        println(io, "# mode-n budget over mask_$mask_tag, band $bn, Σ_{m<=$M} X[m,n] [GW]; > 0 = mode n gains; D = residual")
        println(io, "# dE/dt = -div F + A + R + EC + D;  TC included in EC (TC row 0 = generation)")
        @printf(io, "# %-4s %-4s %9s %9s %9s %9s %9s %9s %9s\n", "win", "mode", "dE/dt", "-divF", "A", "R", "EC", "  TC", "D")
        for w in 2:nw-1, n in 1:M+1
            tcn = haskey(X, "TC") ? X["TC"][n, w] : NaN
            @printf(io, "  %-4d %-4d %9.4f %9.4f %9.4f %9.4f %9.4f %9.4f %9.4f\n", w, n - 1,
                    (1e-9 .* (dEdt[n, w], divI[n, w], A[n, w], R[n, w], EC[n, w], tcn, Dres[n, w]))...)
        end
    end
    verbose && println("wrote $fo")
    return (; dEdt, divI, A, R, EC, X, D = Dres, E = EI)
end
