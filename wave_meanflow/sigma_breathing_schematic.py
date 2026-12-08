"""sigma_breathing_schematic.py

Schematics of how the wave density is defined on the breathing s-grid of ROMS (Vtransform 2: z_k(t) = zeta + (zeta + h) z0_k).
The s-levels move by xi_k = zeta (1 + z0_k) = zeta (z + h)/H.

case "breathing" (default): fixed stratification rho(z), only the surface moves -> the true rho' = 0.
  (a) five snapshots: the same rho(z), sampled on that snapshot's breathing s-levels
  (b) window mean: the profile on the mean levels
  (c) rho' per level:  same s-level   rho(t, k) - rho_bar_k          != 0  (the levels slide through the profile)
                       fixed z        rho(t, k) - rho_bar(z_k(t))     = 0  (the pipeline, mode_projection.jl)

case "heave": the real ocean under a barotropic tide: the isopycnals are lifted by xi(z) = zeta (z + h)/H, exactly
  as the s-levels. A parcel at rest depth z' moves to z' + zeta (z' + h)/h, so rho(t, z) = rho_bar((z - zeta) h / (h + zeta)).
  (c) rho' per level:  same s-level   = 0 exactly (the levels ride the isopycnals)
                       fixed z        = rho_bar(z_bar_k) - rho_bar(z_k) ~ -(d rho_bar/dz) xi : the heave (real, at fixed z)
                       fixed z + (d rho_bar/dz) xi  ~ 0 : after the heave correction (K_n zeta for p_n)
  -> the two routes agree after the correction (heave_routes.jl; residual 1/2 rho_bar_zz xi^2, visible only because
     zeta is exaggerated here).

usage:  python sigma_breathing_schematic.py [breathing|heave] [out.png]
"""
import sys
import numpy as np
import matplotlib.pyplot as plt

CASE = sys.argv[1] if len(sys.argv) > 1 else "breathing"
assert CASE in ("breathing", "heave"), CASE

# ---- parameters (zeta is exaggerated so the motion is visible)
h, N = 200.0, 12                    # depth [m], number of s-levels
hc, theta_s, theta_b = 50.0, 4.0, 0.5
zeta_amp = 25.0                     # [m]
nt = 5
zeta = zeta_amp * np.cos(2 * np.pi * np.arange(nt) / nt + np.pi / 2)   # t1..t5, mean 0


def rho_of_z(z):                    # mean stratification [kg m-3], thermocline at 60 m
    return 1025.5 - 1.5 * np.tanh((z + 60.0) / 25.0)


def drho_dz(z):
    return -1.5 / 25.0 / np.cosh((z + 60.0) / 25.0) ** 2


def rho_t(z, zt):                   # density of snapshot t at fixed z
    if CASE == "breathing":
        return rho_of_z(z)
    return rho_of_z((z - zt) * h / (h + zt))                 # isopycnals lifted by xi = zt (z + h)/(h + zt)


def stretching(sc):                 # ROMS Vstretching 4
    C = (1 - np.cosh(theta_s * sc)) / (np.cosh(theta_s) - 1) if theta_s > 0 else -sc**2
    return (np.exp(theta_b * C) - 1) / (1 - np.exp(-theta_b))


sc_r = (np.arange(1, N + 1) - N - 0.5) / N
z0_r = (hc * sc_r + stretching(sc_r) * h) / (h + hc)    # Vtransform 2


def z_levels(z_surf):
    return z_surf + (z_surf + h) * z0_r


zk = np.array([z_levels(zt) for zt in zeta])            # (nt, N) breathing levels
rk = np.array([rho_t(zk[t], zeta[t]) for t in range(nt)])   # rho sampled on them
zbar = z_levels(zeta.mean())                             # mean levels
rbar_k = rho_of_z(zbar)                                  # window mean: the rest profile on the mean levels

rp_naive = rk - rbar_k                                   # same s-level
rp_fixed = np.array([rk[t] - np.interp(zk[t], zbar, rbar_k) for t in range(nt)])   # end values held, as in the code
xi = zk - zbar                                           # level / isopycnal displacement = zeta (z + h)/H
rp_heave = -drho_dz(0.5 * (zk + zbar)) * xi             # -(d rho_bar/dz) xi, slope at the middle of the displacement
# (at z_k, as K_n, it leaves 1/2 rho_zz xi^2: large only because zeta is exaggerated; ~1e-3 of the heave for zeta ~ 1 m)
rp_corr = rp_fixed - rp_heave                            # fixed z after the heave correction

# ---- figure
cols = plt.cm.viridis(np.linspace(0.05, 0.8, nt))
zz = np.linspace(-h, zeta_amp, 400)
off = 3.5                                                # x offset between snapshots [kg m-3]

fig, axs = plt.subplots(1, 3, figsize=(14, 6.2), gridspec_kw={"width_ratios": [2.6, 1, 1.3 if CASE == "breathing" else 1.6]})
if CASE == "breathing":
    fig.suptitle("Sigma-grid breathing: fixed stratification, only the surface moves, so the true ρ′ = 0",
                 x=0.01, ha="left", fontweight="bold")
    sub = "circles: rho points of the s-grid"
else:
    fig.suptitle("Barotropic heave: the tide lifts the isopycnals by ξ = ζ (z + h)/H, exactly as the s-levels move",
                 x=0.01, ha="left", fontweight="bold")
    sub = "circles: rho points of the s-grid; dotted: rest profile ρ̄(z)"
fig.text(0.01, 0.935, f"h = {h:.0f} m, {N} s-levels (Vtransform 2), ζ amplitude {zeta_amp:.0f} m (exaggerated);  " + sub,
         ha="left", color="0.35", fontsize=9)

ax = axs[0]
for t in range(nt):
    x0 = t * off
    m = zz <= zeta[t]
    if CASE == "heave":
        ax.plot(rho_of_z(zz[m]) + x0, zz[m], color="0.75", lw=1, ls=":", zorder=1)
    ax.plot(rho_t(zz[m], zeta[t]) + x0, zz[m], color="0.6", lw=1.5, zorder=1)
    ax.plot(rk[t] + x0, zk[t], "o", ms=7, mfc=cols[t], mec="white", mew=1.2, zorder=3)
    ax.hlines(zeta[t], x0 + 1023.6, x0 + 1027.4, color="tab:blue", lw=2.5, zorder=2)
    ax.text(x0 + 1025.5, zeta_amp + 12, f"t{t + 1}\nζ = {zeta[t]:+.0f} m", ha="center", va="bottom", fontsize=9)
for k in range(N):                                       # the same s-level k across snapshots
    ax.plot(rk[:, k] + np.arange(nt) * off, zk[:, k], color="0.75", lw=0.8, ls="--", zorder=0)
k_hl = N - 4
ax.plot(rk[:, k_hl] + np.arange(nt) * off, zk[:, k_hl], color="tab:red", lw=1.4, ls="--", zorder=2)
ax.text(rk[-1, k_hl] + (nt - 1) * off + 0.25, zk[-1, k_hl], f"s-level k = {k_hl + 1}", color="tab:red",
        va="center", fontsize=9)
ax.set_xticks([1025.5 + t * off for t in range(nt)])
ax.set_xticklabels([f"t{t + 1}" for t in range(nt)])
ax.set_ylabel("z [m]")
ax.set_ylim(-h - 5, zeta_amp + 45)
if CASE == "breathing":
    ax.set_xlabel("ρ(z) at each snapshot (same profile, offset in x)")
    ax.set_title("(a) snapshots: same ρ(z), levels breathe with ζ", loc="left", fontsize=11)
else:
    ax.set_xlabel("ρ(t, z) at each snapshot (offset in x)")
    ax.set_title("(a) snapshots: profile lifted by ξ, levels ride the isopycnals", loc="left", fontsize=11)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

ax = axs[1]
m = zz <= zeta.mean()
ax.plot(rho_of_z(zz[m]), zz[m], color="0.6", lw=1.5, label="ρ̄(z)" if CASE == "heave" else "ρ(z), unchanged")
ax.plot(rbar_k, zbar, "o", ms=7, mfc="k", mec="white", mew=1.2, label="ρ̄_k on the mean levels")
ax.hlines(zeta.mean(), 1023.6, 1027.4, color="tab:blue", lw=2.5, label="mean surface")
ax.plot(rbar_k[k_hl], zbar[k_hl], "o", ms=10, mfc="none", mec="tab:red", mew=1.6)
ax.set_xlabel("ρ [kg m⁻³]")
ax.set_ylim(axs[0].get_ylim()); ax.set_yticklabels([])
ax.set_title("(b) window mean ρ̄", loc="left", fontsize=11)
ax.legend(loc="lower left", fontsize=8, frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

ax = axs[2]
ax.axvline(0, color="0.5", lw=0.8)
if CASE == "breathing":
    for t in range(nt):
        ax.plot(rp_naive[t], zk[t], "-o", color=cols[t], ms=4, lw=1.2, label=f"t{t + 1}")
        ax.plot(rp_fixed[t], zk[t], "s", color="k", ms=3, mfc="none", mew=0.8)
    ax.plot([], [], "s", color="k", ms=4, mfc="none", label="fixed z (all t)")
    note = "lines: ρ(t,k) − ρ̄_k  (same s-level)  ≠ 0\nsquares: ρ(t,k) − ρ̄(z_k(t))  (fixed z)  ≈ 0"
else:
    for t in range(nt):
        ax.plot(rp_fixed[t], zk[t], "-o", color=cols[t], ms=4, lw=1.2, label=f"t{t + 1}")
        ax.plot(rp_corr[t], zk[t], "^", color="k", ms=3.5, mfc="none", mew=0.8)
        ax.plot(rp_naive[t], zk[t], "s", color="tab:red", ms=3, mfc="none", mew=0.8)
    ax.plot([], [], "s", color="tab:red", ms=4, mfc="none", label="same s-level (all t)")
    ax.plot([], [], "^", color="k", ms=4, mfc="none", label="fixed z + ρ̄_z ξ (all t)")
    note = ("lines: ρ(t,k) − ρ̄(z_k(t))  (fixed z)  = −ρ̄_z ξ, the heave\n"
            "squares: ρ(t,k) − ρ̄_k  (same s-level)  = 0\n"
            "triangles: fixed z − (−ρ̄_z ξ)  ≈ 0  (removed by K_n ζ;\n   linear in ξ, exact as ζ/H → 0)")
ax.set_xlabel("ρ′ [kg m⁻³]")
ax.set_ylim(axs[0].get_ylim()); ax.set_yticklabels([])
ax.set_title("(c) ρ′ on each level", loc="left", fontsize=11)
ax.text(0.02, 0.02, note, transform=ax.transAxes, va="bottom", fontsize=8.5,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))
ax.legend(loc="upper right" if CASE == "breathing" else "upper left", fontsize=8, frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

fig.tight_layout(rect=(0, 0, 1, 0.93))
out = sys.argv[2] if len(sys.argv) > 2 else f"sigma_{CASE}_schematic.png"
fig.savefig(out, dpi=200)
print(out, CASE, " max |same s-level| %.3f  max |fixed z| %.3f  max |fixed z + rho_z xi| %.3f kg m-3"
      % (abs(rp_naive).max(), abs(rp_fixed).max(), abs(rp_corr).max()))
