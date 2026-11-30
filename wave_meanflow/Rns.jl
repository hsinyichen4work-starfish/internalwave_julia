#= Rns.jl
Step 11 of wave_mean_flow.jl: wave - mean flow energy terms Rn (production by the background shear / buoyancy
gradients) between modes, one window and one band at a time. Modes m, n = 0..NMODE as in Ans.jl (mode 0 = barotropic:
u_bt, v_bt; φ0 = 1). Port of O. Siyanbola's anrn_matlab/Rn*.m. Uses the step-10 driver window_An of Ans.jl with the
term table RN_TERMS and the input reader rn_window_inputs; needs gradients.jl (rho_spacing, hor_deriv),
mode_projection.jl (s_stretch, u2rho!, v2rho!), Ans.jl (int_phi_mn, window_An).

Rn1: horizontal shear production, exchange between the waves and the horizontal shear of the background flow,
anrn_matlab/Rn1.m:
  Rn1[m, n] = −ρ0 ( ⟨un um⟩ ∫ Ux φm φn dz + ⟨un vm⟩ ∫ Uy φm φn dz + ⟨vn um⟩ ∫ Vx φm φn dz + ⟨vn vm⟩ ∫ Vy φm φn dz )
            = −ρ0 ⟨ ∫ (un φn) · ((um φm)·∇) U dz ⟩ = −ρ0 ⟨ ∫ u'·(u'·∇)U dz ⟩ summed over m, n        [W m-2]
  i.e. −ρ0 (⟨u'u'⟩ Ux + ⟨u'v'⟩ Uy + ⟨v'u'⟩ Vx + ⟨v'v'⟩ Vy): > 0 wave gains energy from the background shear.
  Ux, Uy, Vx, Vy = ∂/∂x, ∂/∂y at constant z of the window-mean U, V at rho points (gradients.jl hor_deriv on the
  window-mean levels zr, sigma-slope corrected), as Rn1.m's NABla_UV file. φ, dz, ⟨⟩, u, v as in An1.
  Final minus as Rn1.m. Index order as Rn1.m: Rn1[:, :, m+1, n+1], m the mode of (um, vm), n the mode of (un, vn);
  the ⟨un vm⟩ Uy and ⟨vn um⟩ Vx parts make it non-symmetric in m, n. Edges NaN (hor_deriv).

Rn2: vertical shear production, exchange between the waves and the vertical shear of the background flow,
anrn_matlab/Rn2.m:
  Rn2[m, n] = ρ0 ⟨ (un ∫ Uz Φm φn dz + vn ∫ Vz Φm φn dz) ∇·(H um) ⟩ / H                          [W m-2]
            = −ρ0 ⟨ ∫ (un φn Uz + vn φn Vz) wm Φm dz ⟩ = −ρ0 ⟨ ∫ (u' Uz + v' Vz) w' dz ⟩ summed over m, n
  with the modal vertical velocity from continuity: w' = Σ wm Φm, wm = −∇·(H um) / H (mode 0: Φ0 = z + H, the
  linear barotropic w). ∇·(H um) = ∂x(H um) + ∂y(H vm) by grad2d (edges NaN), as Rn2.m's NABla_Huv files.
  Uz, Vz = ∂z of the window-mean U, V at rho points (hor_deriv's fz = ddz_rho, centred over two layers); Φm the w-level
  Φ of step 4 averaged to the rho levels (as An2). H = h + ζbar (window mean) in both H um and 1/H (Rn2.m: h).
  No final minus (as Rn2.m): the minus of −u'w' Uz and the one of wm cancel. Index order as Rn2.m: m the mode of
  ∇·(H um), Φm (dim 3), n the mode of un, φn (dim 4).

Rn3: buoyancy production, exchange between the waves and the horizontal gradient of the background buoyancy,
anrn_matlab/Rn3.m:
  Rn3[m, n] = ⟨pn um⟩ ∫ Bx Φn φm dz / cn² + ⟨pn vm⟩ ∫ By Φn φm dz / cn²                          [W m-2]
            = −(ρ0 / N²) ⟨ ∫ b' u'·∇B dz ⟩ summed over m, n,  with bn = −pn N² Φn / (ρ0 cn²) and u' = Σ um φm
  Bx, By = ∂/∂x, ∂/∂y at constant z of the window-mean B = −g rho / rho0 of step 3 (ROMS rho, potential density at the
  surface pressure; hor_deriv on the levels zr). pn = p_n, mode 0 = p_bt (as An3); Φn on the rho levels and cn
  (mode 0: z + H, √(g H)) as An2. No final minus (as Rn3.m): the minus of −(ρ0/N²) b'u'·∇B and the one of bn cancel.
  Index order as Rn3.m: m the mode of (um, vm), φm (dim 3), n the mode of pn, Φn, cn (dim 4).
  1 / cn²: large on the shelf (h < 50 m, cn ~ 1e-3 m/s), as An3 - An5 (one power of 1/c² instead of two).

Output as Ans.jl: mean_root/<term>_<band>/<term>_<band>_win<NNN>_<t0>.nc, <term>_<band> (xi_rho, eta_rho, mode_m, mode_n).
=#

# inputs of the Rn terms for window w and band: 2-D velocity amplitudes (modes 0..nmode, records) at rho points,
# φ (modes 0..nmode), dz of the window-mean levels, horizontal gradients of the window-mean U, V at constant z (Rn1);
# ∂z U, ∂z V, Φ on the rho levels, H and ∇·(H um) (Rn2); pressure amplitudes p, c, ∂x B, ∂y B at constant z (Rn3)
function rn_window_inputs(win, mean_root, w, band; grid_file, nmode, his_file, t_ref = DateTime(1994, 1, 1))
    bn = band.name
    fw(nm) = window_file(joinpath(mean_root, nm), nm, w, win.t0[w])
    h, pm, pn = NCDataset(g -> (Float64.(g["h"].var[:, :]), g["pm"].var[:, :], g["pn"].var[:, :]), grid_file)
    dx, dy = Float32.(rho_spacing(pm, pn)[1]), Float32.(rho_spacing(pm, pn)[2])
    nx, ny = size(h)
    # velocity amplitudes, mode 0 = u_bt, v_bt moved to rho points: (nx, ny, nmode+1, nt)
    un = NCDataset(d -> d["u_n"].var[:, :, 1:nmode, :], fw("u_n_$bn")); vn = NCDataset(d -> d["v_n"].var[:, :, 1:nmode, :], fw("v_n_$bn"))
    nt = size(un, 4)
    ub = NCDataset(d -> d["u_bt_$bn"].var[:, :, :], fw("u_bt_$bn")); vb = NCDataset(d -> d["v_bt_$bn"].var[:, :, :], fw("v_bt_$bn"))
    size(ub, 3) == nt || error("window $w: u_bt has $(size(ub, 3)) records, u_n $nt")
    u = Array{Float32}(undef, nx, ny, nmode + 1, nt); v = similar(u)
    u2rho!(view(u, :, :, 1, :), ub); v2rho!(view(v, :, :, 1, :), vb)
    u[:, :, 2:end, :] .= un; v[:, :, 2:end, :] .= vn
    un = vn = ub = vb = nothing
    # φ, mode 0 = 1; dz = Hz and zr of the window-mean ζ (the levels of the modes, step 4)
    U = NCDataset(d -> d["U"].var[:, :, :, 1], fw("U")); V = NCDataset(d -> d["V"].var[:, :, :, 1], fw("V"))
    N = size(U, 3)
    φ = Array{Float32}(undef, nx, ny, N, nmode + 1); φ[:, :, :, 1] .= 1
    φ[:, :, :, 2:end] .= NCDataset(d -> d["phi"].var[:, :, :, 1:nmode], fw("modes$nmode"))
    ζbar = NCDataset(d -> Float64.(d["zeta_window"].var[:, :, 1]), fw("zeta_window"))
    z0r, dz0 = s_stretch(his_file, h)
    dz = Float32.((ζbar .+ h) .* dz0)
    zr = Float32.(ζbar .+ (ζbar .+ h) .* z0r)
    # Rn1: background U, V at rho points and their horizontal gradients at constant z
    Ur = Array{Float32}(undef, nx, ny, N); Vr = similar(Ur); u2rho!(Ur, U); v2rho!(Vr, V)
    Ux, Uy, Uz = hor_deriv(Ur, zr, dx, dy)
    Vx, Vy, Vz = hor_deriv(Vr, zr, dx, dy)
    # Rn2: H = h + ζbar, ∇·(H um) (nx, ny, nmode+1, nt), Φ moved from the w levels to the rho levels (mode 0: z + H)
    H = Float32.(h .+ ζbar)
    div = grad2d(u .* H, dx, dy)[1]; div .+= grad2d(v .* H, dx, dy)[2]
    Φr = Array{Float32}(undef, nx, ny, N, nmode + 1); Φr[:, :, :, 1] .= zr .+ Float32.(h)
    Φw = NCDataset(d -> d["Phi"].var[:, :, :, 1:nmode], fw("modes$nmode"))
    @views Φr[:, :, :, 2:end] .= 0.5f0 .* (Φw[:, :, 1:N, :] .+ Φw[:, :, 2:N+1, :])
    Φw = nothing
    # Rn3: p, mode 0 = p_bt (nx, ny, nmode+1, nt); c, mode 0 = √(g H); B at constant z
    p = Array{Float32}(undef, nx, ny, nmode + 1, nt)
    p[:, :, 1, :] .= NCDataset(d -> d["p_bt_$bn"].var[:, :, :], fw("p_bt_$bn"))
    p[:, :, 2:end, :] .= NCDataset(d -> d["p_n"].var[:, :, 1:nmode, :], fw("p_n_$bn"))
    c = Array{Float32}(undef, nx, ny, nmode + 1); c[:, :, 1] .= sqrt.(G_ACC .* H)
    c[:, :, 2:end] .= NCDataset(d -> d["c"].var[:, :, 1:nmode], fw("modes$nmode"))
    B = NCDataset(d -> d["B"].var[:, :, :, 1], fw("B"))
    Bx, By, _ = hor_deriv(B, zr, dx, dy)
    return (; u, v, φ, dz, zr, Ux, Uy, Vx, Vy, Uz, Vz, H, div, Φr, p, c, Bx, By, nt, N, nx, ny)
end

# Rn1 of one window from rn_window_inputs: (nx, ny, nm, nm), [m, n]
# Rn1[m, n] = −ρ₀ ( ⟨uₙuₘ⟩ ∫Ux φₘφₙ dz + ⟨uₙvₘ⟩ ∫Uy φₘφₙ dz + ⟨vₙuₘ⟩ ∫Vx φₘφₙ dz + ⟨vₙvₘ⟩ ∫Vy φₘφₙ dz )   [W/m²]
function rn1(A; rho0)
    nx, ny, nm, nt = size(A.u)
    IUx = int_phi_mn(A.Ux, A.φ, A.dz); IUy = int_phi_mn(A.Uy, A.φ, A.dz)   # ∫ Ux φₘφₙ dz, ∫ Uy φₘφₙ dz
    IVx = int_phi_mn(A.Vx, A.φ, A.dz); IVy = int_phi_mn(A.Vy, A.φ, A.dz)   # ∫ Vx φₘφₙ dz, ∫ Vy φₘφₙ dz
    out = Array{Float32}(undef, nx, ny, nm, nm)
    @inbounds for n in 1:nm, m in 1:nm, j in 1:ny, i in 1:nx
        uu = 0.0; uv = 0.0; vu = 0.0; vv = 0.0           # ⟨un um⟩, ⟨un vm⟩, ⟨vn um⟩, ⟨vn vm⟩ (sums over records)
        for t in 1:nt
            un = Float64(A.u[i, j, n, t]); vn = Float64(A.v[i, j, n, t]) 
            um = Float64(A.u[i, j, m, t]); vm = Float64(A.v[i, j, m, t])
            uu += un * um; uv += un * vm; vu += vn * um; vv += vn * vm
        end
        out[i, j, m, n] = -rho0 * (uu * IUx[i, j, m, n] + uv * IUy[i, j, m, n] + vu * IVx[i, j, m, n] + vv * IVy[i, j, m, n]) / nt
    end
    return out
end

# Rn2 of one window from rn_window_inputs: (nx, ny, nm, nm), [m, n]
# Rn2[m, n] = ρ₀ ⟨ (uₙ ∫Uz Φₘφₙ dz + vₙ ∫Vz Φₘφₙ dz) ∇·(H uₘ) ⟩ / H   [W/m²]
# vertical shear production −ρ₀⟨∫(u′U_z + v′V_z) w′ dz⟩
# w′ = Σ wₘΦₘ, with wₘ = −∇·(H uₘ)/H.
function rn2(A; rho0)
    nx, ny, nm, nt = size(A.u); N = A.N
    out = Array{Float32}(undef, nx, ny, nm, nm)
    wu = zeros(Float64, N); wv = zeros(Float64, N)
    @inbounds for j in 1:ny, i in 1:nx
        for k in 1:N; wu[k] = A.Uz[i, j, k] * A.dz[i, j, k]; wv[k] = A.Vz[i, j, k] * A.dz[i, j, k]; end
        for n in 1:nm, m in 1:nm
            su = 0.0; sv = 0.0                             # ∫ Uz Φm φn dz, ∫ Vz Φm φn dz (not symmetric: Φm, φn)
            for k in 1:N; Φφ = A.Φr[i, j, k, m] * A.φ[i, j, k, n]; su += wu[k] * Φφ; sv += wv[k] * Φφ; end
            ud = 0.0; vd = 0.0                             # ⟨un ∇·(H um)⟩, ⟨vn ∇·(H um)⟩ (sums over records)
            for t in 1:nt; d = A.div[i, j, m, t]; ud += A.u[i, j, n, t] * d; vd += A.v[i, j, n, t] * d; end
            out[i, j, m, n] = rho0 * (su * ud + sv * vd) / nt / A.H[i, j]
        end
    end
    return out
end

# Rn3 of one window from rn_window_inputs: (nx, ny, nm, nm), [m, n]
# Rn3[m, n] = ( ⟨pₙuₘ⟩ ∫Bx Φₙφₘ dz + ⟨pₙvₘ⟩ ∫By Φₙφₘ dz ) / cₙ²   [W/m²]
function rn3(A; rho0)
    nx, ny, nm, nt = size(A.u); N = A.N
    out = Array{Float32}(undef, nx, ny, nm, nm)
    wx = zeros(Float64, N); wy = zeros(Float64, N)
    @inbounds for j in 1:ny, i in 1:nx
        for k in 1:N; wx[k] = A.Bx[i, j, k] * A.dz[i, j, k]; wy[k] = A.By[i, j, k] * A.dz[i, j, k]; end
        for n in 1:nm, m in 1:nm
            sx = 0.0; sy = 0.0                             # ∫ Bx Φn φm dz, ∫ By Φn φm dz
            for k in 1:N; Φφ = A.Φr[i, j, k, n] * A.φ[i, j, k, m]; sx += wx[k] * Φφ; sy += wy[k] * Φφ; end
            pu = 0.0; pv = 0.0                             # ⟨pn um⟩, ⟨pn vm⟩ (sums over records)
            for t in 1:nt; q = A.p[i, j, n, t]; pu += q * A.u[i, j, m, t]; pv += q * A.v[i, j, m, t]; end
            out[i, j, m, n] = (pu * sx + pv * sy) / nt / Float64(A.c[i, j, n])^2
        end
    end
    return out
end

# the Rn terms: name -> (function, description, formula, dims)
const RN_TERMS = Dict(
    "Rn1" => (rn1, "horizontal shear production: exchange between the waves and the horizontal shear of the background U, V (Rn1.m)",
              "Rn1[m,n] = -rho0 ( <un um> int Ux phi_m phi_n dz + <un vm> int Uy phi_m phi_n dz + <vn um> int Vx phi_m phi_n dz + <vn vm> int Vy phi_m phi_n dz )",
              "mode m of (um, vm) (dim 3) and mode n of (un, vn) (dim 4)"),
    "Rn2" => (rn2, "vertical shear production: exchange between the waves and the vertical shear of the background U, V (Rn2.m)",
              "Rn2[m,n] = rho0 < (un int Uz Phi_m phi_n dz + vn int Vz Phi_m phi_n dz) div(H um) > / H,  H = h + zeta_window",
              "mode m of div(H um), Phi_m (dim 3) and mode n of (un, vn), phi_n (dim 4)"),
    "Rn3" => (rn3, "buoyancy production: exchange between the waves and the horizontal gradient of the background buoyancy B (Rn3.m)",
              "Rn3[m,n] = ( <pn um> int Bx Phi_n phi_m dz + <pn vm> int By Phi_n phi_m dz ) / cn^2,  B = -g rho / rho0",
              "mode m of (um, vm), phi_m (dim 3) and mode n of pn, Phi_n, cn (dim 4)"))

# step 11 driver: window_An of Ans.jl with the Rn table and inputs
window_Rn(win, data_folder, mean_root; terms = ["Rn1", "Rn2", "Rn3"], kw...) =
    window_An(win, data_folder, mean_root; terms, table = RN_TERMS, inputs = rn_window_inputs, kw...)
