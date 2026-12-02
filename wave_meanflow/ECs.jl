#= ECs.jl
Step 14 of wave_mean_flow.jl: the energy conversion terms ECn of Siyanbola et al. (JPO-D-26-0018-R2, Eq. 14), between
modes m, n = 0..NMODE, one window and one band at a time. Same layout and driver as Ans.jl / Rns.jl:
X[:, :, m+1, n+1] = what mode n gains through mode m [W m-2], so Σ_m X[m, n] is the term of the mode-n budget (Eq. 9).
Uses window_An (Ans.jl) with the table EC_TERMS and the reader ec_window_inputs; needs gradients.jl (rho_spacing,
ddz_rho, grad2d), mode_projection.jl (s_stretch, u2rho!, v2rho!), meanflow_window.jl (window_file).

Coupling coefficients (Appendix A, Eq. A3), all from the window's modes on the window-mean levels:
  T_nm  = ∫ φm ∇φn dz                        here stored as G[a, b] = ∫ φa ∇φb dz  ->  T_nm = G[m, n]
  C_nm  = ∫ U·∇φm φn dz                      (stratification / topography change of the modes along the flow)
  Cp_nm = (1/cm²) ∫ U·∇(N² Φm) Φn dz
  Uz_nm = (1/H) ∫ ∂zU Φm φn dz               (as Rn2)
  ∇ at constant z: hor_deriv's sigma correction, ∂f/∂x|z = ∂f/∂x|σ − ∂f/∂z ∂z/∂x|σ (tested on constant N over a
  tanh slope: T_n0 within 0.1% of −φn(−H)∇H, the identity below within 0.3%).

Terms (Eq. 14), index order [m, n]:
  EC1  three-way, KE      EC1[m, n] = −ρ0 C_nm ⟨um·un⟩          (U carries the wave across changing φ; with An1 = full KE advection)
  EC2  three-way, APE     EC2[m, n] = −Cp_nm ⟨pm pn⟩ / (ρ0 cn²)  (U across changing N²Φ; with An3 + An5 = full APE advection)
  EC3  three-way, shear   EC3[m, n] = −ρ0 ⟨qm un⟩·Uz_nm,   qm = Σ_l ul·T_ml = Σ_l ul·∫ φl ∇φm dz   (l = 0..NMODE)
                          (Rn2 + EC3 = ρ0 ⟨(∇·(H um) − qm) un⟩·Uz_nm: the full modal vertical velocity, i.e. the part
                          of w driven by flow across the sloping modes)
                          qm [m s-1], same units as ∇·(H um): from w = −Σ_l ∇·(ul Φl) projected on Φm (weight N²/cm²),
                          wm = −(∇·(H um) − Σ_l ul·G[l, m]) / H, using identity (a) for the bottom terms. No factor H
                          (the first version had qm = Σ_l H ul·T_ml: EC3 too large by ~H, tens of GW over the mask).
  TC   topographic conversion   TC[m, n] = ⟨pn um⟩·T_nm − ⟨pm un⟩·T_mn      antisymmetric: TC[m, n] = −TC[n, m]
       m = 0: TC[0, n] = ⟨pn u_bt⟩·T_n0 = ⟨pn U_bt⟩·∇(−H) φn(−H)  barotropic-to-baroclinic generation (T_0n = 0)
       m ≥ 1: topographic scattering between baroclinic modes
Mode 0: φ0 = 1 (so ∇φ0 = 0, C_n0 = 0, T_0n = 0), Φ0 = z + H, c0 = √(g H), as Ans.jl / Rns.jl.

Checks printed per window (deep, sloping points: h > 500 m, |∇H| > 1e-3):
  (a) T_nm + T_mn = δmn ∇H − φm φn|−H ∇H   (from ∇ of ∫ φm φn dz = H δmn, Leibniz at the bottom)
  (b) numeric T_n0 vs −φn(−H) ∇H. With t0_analytic = true (default) the analytic T_n0 is used for the generation term.
=#

# ∂f/∂x, ∂f/∂y at constant z with a given ∂f/∂z (hor_deriv of gradients.jl takes ddz_rho inside)
function hor_deriv_fz(f, zr, dx, dy, fz)
    nx, ny, N = size(f)
    d2x = dx[1:end-1, :] .+ dx[2:end, :]; d2y = dy[:, 1:end-1] .+ dy[:, 2:end]
    fx = f .* 0; fy = f .* 0
    @views fx[2:nx-1, :, :] .= (f[3:nx, :, :] .- f[1:nx-2, :, :]) ./ d2x .- fz[2:nx-1, :, :] .* (zr[3:nx, :, :] .- zr[1:nx-2, :, :]) ./ d2x
    @views fy[:, 2:ny-1, :] .= (f[:, 3:ny, :] .- f[:, 1:ny-2, :]) ./ d2y .- fz[:, 2:ny-1, :] .* (zr[:, 3:ny, :] .- zr[:, 1:ny-2, :]) ./ d2y
    T = eltype(fx)
    fx[[1, nx], :, :] .= T(NaN); fx[:, [1, ny], :] .= T(NaN); fy[:, [1, ny], :] .= T(NaN); fy[[1, nx], :, :] .= T(NaN)
    return fx, fy
end

# modal amplitudes of a window (mode 0 = u_bt, v_bt at rho points, p_bt): u, v, p (nx, ny, nmode+1, nt)
function modal_amplitudes(fw, bn, nmode, nx, ny)
    un = NCDataset(d -> d["u_n"].var[:, :, 1:nmode, :], fw("u_n_$bn")); vn = NCDataset(d -> d["v_n"].var[:, :, 1:nmode, :], fw("v_n_$bn"))
    nt = size(un, 4)
    ub = NCDataset(d -> d["u_bt_$bn"].var[:, :, :], fw("u_bt_$bn")); vb = NCDataset(d -> d["v_bt_$bn"].var[:, :, :], fw("v_bt_$bn"))
    size(ub, 3) == nt || error("u_bt has $(size(ub, 3)) records, u_n $nt")
    u = Array{Float32}(undef, nx, ny, nmode + 1, nt); v = similar(u); p = similar(u)
    u2rho!(view(u, :, :, 1, :), ub); v2rho!(view(v, :, :, 1, :), vb)
    u[:, :, 2:end, :] .= un; v[:, :, 2:end, :] .= vn
    p[:, :, 1, :] .= NCDataset(d -> d["p_bt_$bn"].var[:, :, :], fw("p_bt_$bn"))
    p[:, :, 2:end, :] .= NCDataset(d -> d["p_n"].var[:, :, 1:nmode, :], fw("p_n_$bn"))
    return u, v, p, nt
end

# inputs of the EC terms for window w and band
function ec_window_inputs(win, mean_root, w, band; grid_file, nmode, his_file, t_ref = DateTime(1994, 1, 1),
                          t0_analytic = true, phiz_exact = false, verbose = true)
    bn = band.name; nm = nmode + 1
    fw(name) = window_file(joinpath(mean_root, name), name, w, win.t0[w])
    h, pm, pn = NCDataset(g -> (Float64.(g["h"].var[:, :]), g["pm"].var[:, :], g["pn"].var[:, :]), grid_file)
    dx, dy = Float32.(rho_spacing(pm, pn)[1]), Float32.(rho_spacing(pm, pn)[2])
    nx, ny = size(h)
    u, v, p, nt = modal_amplitudes(fw, bn, nmode, nx, ny)
    # background U, V at rho points; levels of the window-mean ζ
    U = NCDataset(d -> d["U"].var[:, :, :, 1], fw("U")); V = NCDataset(d -> d["V"].var[:, :, :, 1], fw("V"))
    N = size(U, 3)
    Ur = Array{Float32}(undef, nx, ny, N); Vr = similar(Ur); u2rho!(Ur, U); v2rho!(Vr, V); U = V = nothing
    ζbar = NCDataset(d -> Float64.(d["zeta_window"].var[:, :, 1]), fw("zeta_window"))
    z0r, dz0 = s_stretch(his_file, h)
    dz = Float32.((ζbar .+ h) .* dz0); zr = Float32.(ζbar .+ (ζbar .+ h) .* z0r)
    H = Float32.(h .+ ζbar)
    Uz = ddz_rho(Ur, zr); Vz = ddz_rho(Vr, zr)                      # as Rn2 (hor_deriv's fz)
    # modes: φ (mode 0 = 1), Φ on the rho levels (mode 0 = z + H), N² on the rho levels, c (mode 0 = √(gH))
    φ = Array{Float32}(undef, nx, ny, N, nm); φ[:, :, :, 1] .= 1
    φ[:, :, :, 2:end] .= NCDataset(d -> d["phi"].var[:, :, :, 1:nmode], fw("modes$nmode"))
    Φr = Array{Float32}(undef, nx, ny, N, nm); Φr[:, :, :, 1] .= zr .+ Float32.(h)
    Φw = NCDataset(d -> d["Phi"].var[:, :, :, 1:nmode], fw("modes$nmode"))
    @views Φr[:, :, :, 2:end] .= 0.5f0 .* (Φw[:, :, 1:N, :] .+ Φw[:, :, 2:N+1, :]); Φw = nothing
    n2 = NCDataset(d -> d["N2"].var[:, :, :, 1], fw("N2")); N2r = @views 0.5f0 .* (n2[:, :, 1:N] .+ n2[:, :, 2:N+1]); n2 = nothing
    c = Array{Float32}(undef, nx, ny, nm); c[:, :, 1] .= sqrt.(Float32(G_ACC) .* H)
    c[:, :, 2:end] .= NCDataset(d -> d["c"].var[:, :, 1:nmode], fw("modes$nmode"))

    # G[a, b] = ∫ φa ∇φb dz (x, y) and C[m, n] = ∫ U·∇φm φn dz, one gradient mode b at a time (∇φ0 = 0: b = 1 stays 0)
    Gx = zeros(Float32, nx, ny, nm, nm); Gy = zeros(Float32, nx, ny, nm, nm); Cm = zeros(Float32, nx, ny, nm, nm)
    for b in 2:nm
        fz = phiz_exact ? (.-N2r .* view(Φr, :, :, :, b) ./ view(c, :, :, b) .^ 2) : ddz_rho(φ[:, :, :, b], zr)
        φx, φy = hor_deriv_fz(φ[:, :, :, b], zr, dx, dy, fz)
        @inbounds for j in 1:ny, i in 1:nx, a in 1:nm
            sx = 0.0; sy = 0.0; sc = 0.0
            for k in 1:N
                q = Float64(dz[i, j, k]); f = φ[i, j, k, a]
                sx += f * φx[i, j, k] * q; sy += f * φy[i, j, k] * q
                sc += (Ur[i, j, k] * φx[i, j, k] + Vr[i, j, k] * φy[i, j, k]) * f * q
            end
            Gx[i, j, a, b] = sx; Gy[i, j, a, b] = sy; Cm[i, j, b, a] = sc        # Cm[m = b, n = a]
        end
    end
    # checks (a), (b) on deep sloping points; analytic T_n0 = G[0, n] = −φn(−H) ∇H (φ at the bottom rho level)
    Hx, Hy = grad2d(H, dx, dy)
    pts = findall((h .> 500) .& (hypot.(Hx, Hy) .> 1e-3) .& .!isnan.(Hx) .& .!isnan.(Hy))
    errA = Float64[]; errB = Float64[]
    for I in pts[1:max(1, length(pts) ÷ 2000):end], a in 1:nm, b in a:nm
        i, j = Tuple(I); gH = hypot(Hx[i, j], Hy[i, j]); pa, pb = φ[i, j, 1, a], φ[i, j, 1, b]
        rx = Gx[i, j, a, b] + Gx[i, j, b, a] - ((a == b) - pa * pb) * Hx[i, j]
        ry = Gy[i, j, a, b] + Gy[i, j, b, a] - ((a == b) - pa * pb) * Hy[i, j]
        push!(errA, hypot(rx, ry) / gH)
        a == 1 && b > 1 && push!(errB, hypot(Gx[i, j, 1, b] + pb * Hx[i, j], Gy[i, j, 1, b] + pb * Hy[i, j]) / gH)
    end
    isempty(errA) && (push!(errA, NaN); push!(errB, NaN))
    verbose && @printf("  window %d T checks on %d sloping points: (a) T+Tᵀ identity median %.2e, 90%% %.2e;  (b) T_n0 vs −φn(−H)∇H median %.2e, 90%% %.2e (/|∇H|)\n",
                       w, length(pts), median(errA), quantile(errA, 0.9), median(errB), quantile(errB, 0.9))
    if t0_analytic
        for b in 2:nm
            @views Gx[:, :, 1, b] .= .-φ[:, :, 1, b] .* Hx; @views Gy[:, :, 1, b] .= .-φ[:, :, 1, b] .* Hy
        end
    end
    # Cp[m, n] = (1/cm²) ∫ U·∇(N² Φm) Φn dz, one mode m at a time
    Cp = zeros(Float32, nx, ny, nm, nm)
    for m in 1:nm
        q = N2r .* view(Φr, :, :, :, m)
        qx, qy = hor_deriv_fz(q, zr, dx, dy, ddz_rho(q, zr))
        @inbounds for j in 1:ny, i in 1:nx
            cm2 = Float64(c[i, j, m])^2
            for n in 1:nm
                s = 0.0
                for k in 1:N; s += (Ur[i, j, k] * qx[i, j, k] + Vr[i, j, k] * qy[i, j, k]) * Φr[i, j, k, n] * dz[i, j, k]; end
                Cp[i, j, m, n] = s / cm2
            end
        end
    end
    return (; u, v, p, c, H, dz, φ, Φr, Uz, Vz, Gx, Gy, Cm, Cp, nt, N, nx, ny)
end

# EC1[m, n] = −ρ0 C_nm ⟨um·un⟩
function ec1(A; rho0)
    nx, ny, nm, nt = size(A.u); out = Array{Float32}(undef, nx, ny, nm, nm)
    @inbounds for n in 1:nm, m in 1:nm, j in 1:ny, i in 1:nx
        s = 0.0
        for t in 1:nt; s += A.u[i, j, m, t] * A.u[i, j, n, t] + A.v[i, j, m, t] * A.v[i, j, n, t]; end
        out[i, j, m, n] = -rho0 * A.Cm[i, j, m, n] * s / nt
    end
    return out
end

# EC2[m, n] = −Cp_nm ⟨pm pn⟩ / (ρ0 cn²)
function ec2(A; rho0)
    nx, ny, nm, nt = size(A.p); out = Array{Float32}(undef, nx, ny, nm, nm)
    @inbounds for n in 1:nm, m in 1:nm, j in 1:ny, i in 1:nx
        s = 0.0
        for t in 1:nt; s += A.p[i, j, m, t] * A.p[i, j, n, t]; end
        out[i, j, m, n] = -A.Cp[i, j, m, n] * s / nt / (rho0 * Float64(A.c[i, j, n])^2)
    end
    return out
end

# EC3[m, n] = −ρ0 ⟨qm un⟩·Uz_nm,  qm = Σ_l ul·G[l, m] = Σ_l (ul Gx[l, m] + vl Gy[l, m]),  Uz_nm = (1/H) ∫ ∂zU Φm φn dz
function ec3(A; rho0)
    nx, ny, nm, nt = size(A.u); N = A.N
    q = zeros(Float32, nx, ny, nm, nt)
    @inbounds for t in 1:nt, m in 1:nm, l in 1:nm, j in 1:ny, i in 1:nx
        q[i, j, m, t] += A.u[i, j, l, t] * A.Gx[i, j, l, m] + A.v[i, j, l, t] * A.Gy[i, j, l, m]
    end
    out = Array{Float32}(undef, nx, ny, nm, nm); wu = zeros(Float64, N); wv = zeros(Float64, N)
    @inbounds for j in 1:ny, i in 1:nx
        for k in 1:N; wu[k] = A.Uz[i, j, k] * A.dz[i, j, k]; wv[k] = A.Vz[i, j, k] * A.dz[i, j, k]; end
        for n in 1:nm, m in 1:nm
            su = 0.0; sv = 0.0
            for k in 1:N; Φφ = A.Φr[i, j, k, m] * A.φ[i, j, k, n]; su += wu[k] * Φφ; sv += wv[k] * Φφ; end
            qu = 0.0; qv = 0.0
            for t in 1:nt; qu += q[i, j, m, t] * A.u[i, j, n, t]; qv += q[i, j, m, t] * A.v[i, j, n, t]; end
            out[i, j, m, n] = -rho0 * (qu * su + qv * sv) / nt / A.H[i, j]
        end
    end
    return out
end

# TC[m, n] = ⟨pn um⟩·T_nm − ⟨pm un⟩·T_mn = ⟨pn um⟩·G[m, n] − ⟨pm un⟩·G[n, m]   (antisymmetric)
function tc(A; rho0)
    nx, ny, nm, nt = size(A.u); out = Array{Float32}(undef, nx, ny, nm, nm)
    @inbounds for n in 1:nm, m in 1:n, j in 1:ny, i in 1:nx
        a1 = 0.0; a2 = 0.0; b1 = 0.0; b2 = 0.0      # ⟨pn um⟩, ⟨pn vm⟩, ⟨pm un⟩, ⟨pm vn⟩
        for t in 1:nt
            a1 += A.p[i, j, n, t] * A.u[i, j, m, t]; a2 += A.p[i, j, n, t] * A.v[i, j, m, t]
            b1 += A.p[i, j, m, t] * A.u[i, j, n, t]; b2 += A.p[i, j, m, t] * A.v[i, j, n, t]
        end
        x = (a1 * A.Gx[i, j, m, n] + a2 * A.Gy[i, j, m, n] - b1 * A.Gx[i, j, n, m] - b2 * A.Gy[i, j, n, m]) / nt
        out[i, j, m, n] = x; out[i, j, n, m] = -x                  # m = n: 0
    end
    return out
end

const EC_TERMS = Dict(
    "EC1" => (ec1, "three-way, KE: U carries the wave across changing phi (with An1 = full KE advection) (Eq. 14, C_nm)",
              "EC1[m,n] = -rho0 C_nm <um.un>,  C_nm = int U.grad(phi_m) phi_n dz", "mode m (dim 3) and mode n (dim 4)"),
    "EC2" => (ec2, "three-way, APE: U carries the wave across changing N2 Phi (with An3 + An5 = full APE advection) (Eq. 14, Cp_nm)",
              "EC2[m,n] = -Cp_nm <pm pn> / (rho0 cn^2),  Cp_nm = (1/cm^2) int U.grad(N2 Phi_m) Phi_n dz", "mode m (dim 3) and mode n (dim 4)"),
    "EC3" => (ec3, "three-way, shear: vertical velocity of flow across the sloping modes acting on the background shear (Eq. 14)",
              "EC3[m,n] = -rho0 <qm un>.Uz_nm,  qm = sum_l ul.int(phi_l grad phi_m)dz,  Uz_nm = (1/H) int dU/dz Phi_m phi_n dz", "mode m of qm (dim 3) and mode n (dim 4)"),
    "TC"  => (tc,  "topographic conversion (m = 0: barotropic-to-baroclinic generation; m >= 1: topographic scattering)",
              "TC[m,n] = <pn um>.T_nm - <pm un>.T_mn,  T_nm = int phi_m grad(phi_n) dz", "mode m (dim 3) and mode n (dim 4), antisymmetric"))

# step 14 driver: window_An of Ans.jl with the EC table and inputs
window_EC(win, data_folder, mean_root; terms = ["EC1", "EC2", "EC3", "TC"], kw...) =
    window_An(win, data_folder, mean_root; terms, table = EC_TERMS, inputs = ec_window_inputs, kw...)
