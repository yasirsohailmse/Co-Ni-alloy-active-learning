"""
Geometric phase analysis (GPA) of the planar defects D1 and D2 in the Ta-rich phase (Fig. 11).
Method: M.J. Hÿtch, E. Snoeck, R. Kilaas, Ultramicroscopy 74 (1998) 131.

Usage:  python gpa_analysis.py JEOL-ADF1_10MX_5949.dm4
Needs:  numpy, scipy, matplotlib, ncempy (pip install ncempy)
Output: GPA_maps.png/.tif (exx, eyy, exy, omega_z), GPA_profiles.png, gpa_results.txt, gpa_maps.npz

Conventions: x to the right, y upwards (image flipped vertically on loading, as in Strain++);
distortion D_ij = du_i/dx_j obtained from the phase gradients of g1 and g2 via P_g = -2*pi*g.u;
eps_xy = (D_xy + D_yx)/2, omega_z = (D_yx - D_xy)/2.
"""
import sys
import numpy as np
from ncempy.io import dm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- parameters (as used in the paper) ----------------
G1_START = (95, 0)      # approximate reflection positions, in FFT pixels from the centre (x, y-up)
G2_START = (42, 85)
SIGMA_PX = 10           # Gaussian mask sigma in FFT pixels (= 0.51 nm^-1 for this 2048 x 2048 image)
D1_X, D2_X = 660, 1349  # column positions of the two faults (pixels)
REF = (slice(150, 1900), slice(760, 1250))   # reference region R between D1 and D2 (rows, cols)
CROP = 120              # pixels removed at each edge for display
VLIM = 0.03             # colour scale +/-3 %

f = dm.dmReader(sys.argv[1] if len(sys.argv) > 1 else "JEOL-ADF1_10MX_5949.dm4")
img = f["data"].astype(float)[::-1]           # flip so that +y points up
PX = float(f["pixelSize"][0])                  # nm per pixel
n = img.shape[0]
FFT = np.fft.fft2(img - img.mean())
ky, kx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing="ij")
Y, X = np.mgrid[0:n, 0:n].astype(float)

def filtered(g):
    m = np.exp(-((kx - g[0] / n) ** 2 + (ky - g[1] / n) ** 2) / (2 * (SIGMA_PX / n) ** 2))
    return np.fft.ifft2(FFT * m)

def demod(h, g):
    return h * np.exp(-2j * np.pi * (g[0] * X + g[1] * Y) / n)

def refine(g):
    """adjust g so that the phase is flat (zero strain) in the reference region R"""
    for _ in range(3):
        P = np.angle(demod(filtered(g), g))
        Pr = np.unwrap(np.unwrap(P[REF], axis=0), axis=1)
        A = np.c_[X[REF].ravel(), Y[REF].ravel(), np.ones(X[REF].size)]
        c, *_ = np.linalg.lstsq(A, Pr.ravel(), rcond=None)
        g = (g[0] + c[0] * n / (2 * np.pi), g[1] + c[1] * n / (2 * np.pi))
    return g

def phase_gradient(hd):
    dy, dx = np.gradient(hd)
    a2 = np.abs(hd) ** 2
    return np.imag(np.conj(hd) * dx) / a2, np.imag(np.conj(hd) * dy) / a2

g1, g2 = refine(G1_START), refine(G2_START)
h1, h2 = demod(filtered(g1), g1), demod(filtered(g2), g2)
G = np.array([g1, g2]) / n
grad = np.array([phase_gradient(h1), phase_gradient(h2)])
D = -np.einsum("ij,jkab->ikab", np.linalg.inv(G), grad) / (2 * np.pi)
exx, exy, eyx, eyy = D[0, 0], D[0, 1], D[1, 0], D[1, 1]
eps_xy, omega = (exy + eyx) / 2, (eyx - exy) / 2

rows = REF[0]
def phase_profile(h):
    return np.unwrap(np.angle(np.exp(1j * np.angle(h[rows])).mean(0)))
def jump(prof, x0):
    w = int(1.0 / PX)
    d = (prof[x0 + w:x0 + w + 60].mean() - prof[x0 - w - 60:x0 - w].mean()) / np.pi
    return abs((d + 1) % 2 - 1)
lo, hi = int(round(0.52 / PX)), int(round(1.03 / PX))
def median_near(a, x0):
    return np.median(np.r_[a[rows, x0 - hi:x0 - lo].ravel(), a[rows, x0 + lo:x0 + hi].ravel()])

P1, P2 = phase_profile(h1), phase_profile(h2)
lines = [f"pixel size {PX:.5f} nm; mask sigma {SIGMA_PX / (n * PX):.2f} nm^-1",
         f"g1 d = {n * PX / np.hypot(*g1):.3f} nm, g2 d = {n * PX / np.hypot(*g2):.3f} nm",
         f"fault spacing D1-D2 = {(D2_X - D1_X) * PX:.2f} nm",
         f"phase jump /pi  g1: D1 {jump(P1, D1_X):.3f}  D2 {jump(P1, D2_X):.3f}",
         f"phase jump /pi  g2: D1 {jump(P2, D1_X):.3f}  D2 {jump(P2, D2_X):.3f}",
         f"median eps_xy 0.52-1.03 nm: D1 {100 * median_near(eps_xy, D1_X):+.2f} %  D2 {100 * median_near(eps_xy, D2_X):+.2f} %",
         f"mean in R (should be ~0): exx {100 * exx[REF].mean():+.3f} %  eyy {100 * eyy[REF].mean():+.3f} %"]
open("gpa_results.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
np.savez_compressed("gpa_maps.npz", exx=exx, eyy=eyy, exy=exy, eyx=eyx, eps_xy=eps_xy, omega_z=omega)

sl = (slice(CROP, n - CROP), slice(CROP, n - CROP)); L = (n - 2 * CROP) * PX
fig, axs = plt.subplots(1, 4, figsize=(12, 3.4), constrained_layout=True)
for ax, (lab, a) in zip(axs, [("εxx", exx), ("εyy", eyy), ("εxy", eps_xy), ("ωz", omega)]):
    im = ax.imshow(a[sl], cmap="RdBu_r", vmin=-VLIM, vmax=VLIM, origin="lower", extent=[0, L, 0, L])
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(lab)
fig.colorbar(im, ax=axs, shrink=0.9)
fig.savefig("GPA_maps.png", dpi=600); fig.savefig("GPA_maps.tif", dpi=600)

x = np.arange(n) * PX
fig, ax = plt.subplots(3, 1, figsize=(6, 6.5), sharex=True, constrained_layout=True)
ax[0].plot(x, np.abs(h1)[rows].mean(0) / np.abs(h1)[REF].mean(), label="g1")
ax[0].plot(x, np.abs(h2)[rows].mean(0) / np.abs(h2)[REF].mean(), label="g2"); ax[0].set_ylabel("Norm. amplitude")
ax[1].plot(x, P1 / np.pi, label="g1"); ax[1].plot(x, P2 / np.pi, label="g2"); ax[1].set_ylabel("Phase (π)")
ax[2].plot(x, 100 * eps_xy[rows].mean(0), label="εxy"); ax[2].plot(x, 100 * omega[rows].mean(0), label="ωz")
ax[2].set_ylabel("(%)"); ax[2].set_xlabel("x (nm)"); ax[2].set_ylim(-3, 8)
for a in ax:
    a.legend(frameon=False); a.set_xlim(CROP * PX, (n - CROP) * PX)
    for x0 in (D1_X, D2_X): a.axvline(x0 * PX, color="0.6", ls="--", lw=0.8)
fig.savefig("GPA_profiles.png", dpi=300); fig.savefig("GPA_profiles.tif", dpi=600)
