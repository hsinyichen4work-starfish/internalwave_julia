"""sigma_breathing_schematic.py

Schematic of the sigma-grid breathing artifact and its fix (mode_projection.jl, "fixed z").

Set-up: a fixed stratification rho(z) that never changes in z; only the free surface zeta(t) moves.
The true wave density is therefore rho' = 0 everywhere. ROMS s-levels follow the surface
(Vtransform 2: z_k(t) = zeta + (zeta + h) z0_k), so each level slides through the fixed profile.

  (a) five snapshots: the same rho(z), sampled on that snapshot's breathing s-levels
  (b) window mean: the profile is unchanged, sampled on the mean levels (zeta_bar)
  (c) rho' per level:  naive  rho(t, k) - rho_bar_k             (same s-level, wrong: != 0)
                       fixed  rho(t, k) - rho_bar(z_k(t))       (mean interpolated to the record's depth: = 0)

usage:  python sigma_breathing_schematic.py [out.png]
"""
import sys
import numpy as np
import matplotlib.pyplot as plt

# ---- parameters (zeta is exaggerated so the motion is visible)
h, N = 200.0, 12                    # depth [m], number of s-levels
hc, theta_s, theta_b = 50.0, 4.0, 0.5
zeta_amp = 25.0                     # [m]
nt = 5
zeta = zeta_amp * np.cos(2 * np.pi * np.arange(nt) / nt + np.pi / 2)   # t1..t5, mean 0


def rho_of_z(z):                    # fixed stratification [kg m-3], thermocline at 60 m
    return 1025.5 - 1.5 * np.tanh((z + 60.0) / 25.0)


def stretching(sc):                 # ROMS Vstretching 4
    C = (1 - np.cosh(theta_s * sc)) / (np.cosh(theta_s) - 1) if theta_s > 0 else -sc**2
    return (np.exp(theta_b * C) - 1) / (1 - np.exp(-theta_b))


sc_r = (np.arange(1, N + 1) - N - 0.5) / N
z0_r = (hc * sc_r + stretching(sc_r) * h) / (h + hc)    # Vtransform 2


def z_levels(z_surf):
    return z_surf + (z_surf + h) * z0_r


zk = np.array([z_levels(zt) for zt in zeta])            # (nt, N) breathing levels
rk = rho_of_z(zk)                                        # rho sampled on them
zbar = z_levels(zeta.mean())                             # mean levels
rbar_k = rho_of_z(zbar)                                  # window mean: the stratification is fixed, so rho_bar = rho(z) on the mean levels

rp_naive = rk - rbar_k                                   # same s-level
rp_fixed = np.array([rk[t] - np.interp(zk[t], zbar, rbar_k) for t in range(nt)])   # end values held, as in the code

# ---- figure
cols = plt.cm.viridis(np.linspace(0.05, 0.8, nt))
zz = np.linspace(-h, zeta_amp, 400)
off = 3.5                                                # x offset between snapshots [kg m-3]

fig, axs = plt.subplots(1, 3, figsize=(14, 6.2), gridspec_kw={"width_ratios": [2.6, 1, 1.3]})
fig.suptitle("Sigma-grid breathing: fixed stratification, only the surface moves, so the true ρ′ = 0",
             x=0.01, ha="left", fontweight="bold")
fig.text(0.01, 0.935, f"h = {h:.0f} m, {N} s-levels (Vtransform 2), ζ amplitude {zeta_amp:.0f} m (exaggerated);  "
         "circles: rho points of the s-grid", ha="left", color="0.35", fontsize=9)

ax = axs[0]
for t in range(nt):
    x0 = t * off
    m = zz <= zeta[t]
    ax.plot(rho_of_z(zz[m]) + x0, zz[m], color="0.6", lw=1.5, zorder=1)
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
ax.set_xlabel("ρ(z) at each snapshot (same profile, offset in x)")
ax.set_ylabel("z [m]")
ax.set_ylim(-h - 5, zeta_amp + 45)
ax.set_title("(a) snapshots: same ρ(z), levels breathe with ζ", loc="left", fontsize=11)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

ax = axs[1]
m = zz <= zeta.mean()
ax.plot(rho_of_z(zz[m]), zz[m], color="0.6", lw=1.5, label="ρ(z), unchanged")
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
for t in range(nt):
    ax.plot(rp_naive[t], zk[t], "-o", color=cols[t], ms=4, lw=1.2, label=f"t{t + 1}")
    ax.plot(rp_fixed[t], zk[t], "s", color="k", ms=3, mfc="none", mew=0.8)
ax.axvline(0, color="0.5", lw=0.8)
ax.plot([], [], "s", color="k", ms=4, mfc="none", label="fixed z (all t)")
ax.set_xlabel("ρ′ [kg m⁻³]")
ax.set_ylim(axs[0].get_ylim()); ax.set_yticklabels([])
ax.set_title("(c) ρ′ on each level", loc="left", fontsize=11)
ax.text(0.02, 0.02, "lines: ρ(t,k) − ρ̄_k  (same s-level)  ≠ 0\nsquares: ρ(t,k) − ρ̄(z_k(t))  (fixed z)  ≈ 0",
        transform=ax.transAxes, va="bottom", fontsize=8.5)
ax.legend(loc="upper right", fontsize=8, frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

fig.tight_layout(rect=(0, 0, 1, 0.93))
out = sys.argv[1] if len(sys.argv) > 1 else "sigma_breathing_schematic.png"
fig.savefig(out, dpi=200)
print(out, " max |naive| %.3f  max |fixed| %.3f kg m-3" % (abs(rp_naive).max(), abs(rp_fixed).max()))
