import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import svd, eig, lstsq
from scipy.optimize import least_squares
from scipy.special import roots_legendre


# ==============================================================================
# 1. Bosonic Semicircular Bath & Machine-Precision Ground-Truth Observables
# ==============================================================================
class BosonicSemicircularBath:
    """
    Bosonic bath with semicircular (Rubin / tight-binding phonon) spectral density:
        J(w) = (4 * lam / wc^2) * w * sqrt(max(0, wc^2 - w^2))
    normalized so that reorganization energy (1/pi) * int_0^inf (J(w)/w) dw = lam.
    """

    def __init__(self, lam=0.5, wc=2.0, beta=10.0):
        self.lam = float(lam)
        self.wc = float(wc)
        self.beta = float(beta)

    def J(self, w):
        w = np.asarray(w, dtype=float)
        return (4.0 * self.lam / self.wc**2) * w * np.sqrt(np.maximum(0.0, self.wc**2 - w**2))

    def exact_Cw(self, w):
        """
        Frequency-domain BCF C(w) = (1/pi) * J(w) / (1 - exp(-beta * w)),
        consistent with C(t) = int_{-inf}^{inf} dw C(w) exp(-i w t).
        """
        w = np.asarray(w, dtype=float)
        w_safe = np.where(np.abs(w) > 1e-12, w, 1.0)
        c0 = (1.0 / np.pi) * (4.0 * self.lam / (self.beta * self.wc))
        with np.errstate(over="ignore", under="ignore"):
            val = (1.0 / np.pi) * self.J(w_safe) / (1.0 - np.exp(-self.beta * w_safe))
        return np.where(np.abs(w) > 1e-12, val, c0)

    def exact_Ct(self, t, n_quad=256):
        """
        Machine-precision time-domain BCF:
            C(t) = (1/pi) * int_{-wc}^{wc} dw [J(w) / (1 - exp(-beta * w))] e^{-i w t}.
        Substitutes w = wc * sin(theta) to eliminate the square-root branch
        singularities at w = +-wc, yielding a C^infinity analytic integrand on [-pi/2, pi/2].
        """
        t = np.asarray(t, dtype=float)
        nodes, weights = roots_legendre(n_quad)
        theta = 0.5 * np.pi * nodes
        w_theta = 0.5 * np.pi * weights

        sin_th = np.sin(theta)
        cos_th = np.cos(theta)
        arg = self.beta * self.wc * sin_th

        arg_safe = np.where(np.abs(arg) > 1e-12, arg, 1.0)
        ratio = np.where(
            np.abs(arg) > 1e-12,
            sin_th / (1.0 - np.exp(-arg_safe)),
            1.0 / (self.beta * self.wc),
        )
        integrand_base = (4.0 * self.lam * self.wc / np.pi) * (cos_th**2) * ratio * w_theta
        phase = np.exp(-1j * (self.wc * sin_th)[None, :] * t[:, None])
        return phase @ integrand_base


# ==============================================================================
# 2. Self-Contained WeightedAAA (Nakatsukasa, Sete, Trefethen 2018)
# ==============================================================================
class WeightedAAA:
    """Barycentric AAA rational approximation on real or complex support grids."""

    def __init__(self, Z, F, rtol=1e-13, mmax=50, weights=None):
        self.Z = np.asarray(Z, dtype=complex)
        self.F = np.asarray(F, dtype=complex)
        M = len(self.Z)
        if weights is None:
            self.weights = np.ones(M, dtype=float)
        else:
            self.weights = np.asarray(weights, dtype=float)

        J = list(range(M))
        z = np.empty(0, dtype=complex)
        f = np.empty(0, dtype=complex)
        w = np.empty(0, dtype=complex)

        R = np.full(M, np.sum(self.weights * self.F) / np.sum(self.weights), dtype=complex)
        f_max = np.max(self.weights * np.abs(self.F))

        for m in range(mmax):
            err = self.weights * np.abs(self.F - R)
            idx = int(np.argmax(err))
            if err[idx] <= rtol * f_max and m > 0:
                break

            z = np.append(z, self.Z[idx])
            f = np.append(f, self.F[idx])
            J.remove(idx)
            if len(J) == 0:
                w = np.ones(len(z), dtype=complex)
                break

            C = 1.0 / (self.Z[J, None] - z[None, :])
            Sf = np.diag(f)
            SF = np.diag(self.F[J])
            A = self.weights[J, None] * (SF @ C - C @ Sf)
            _, _, Vh = svd(A, full_matrices=False)
            w = Vh[-1, :].conj()

            N_vec = C @ (w * f)
            D_vec = C @ w
            R = self.F.copy()
            nonzero = np.abs(D_vec) > 0
            R[np.array(J)[nonzero]] = N_vec[nonzero] / D_vec[nonzero]

        self.z_supp = z
        self.f_supp = f
        self.w_bary = w

    def poles(self):
        m = len(self.w_bary)
        if m <= 1:
            return np.empty(0, dtype=complex)
        B = np.eye(m + 1, dtype=complex)
        B[0, 0] = 0.0
        E = np.zeros((m + 1, m + 1), dtype=complex)
        E[0, 1:] = self.w_bary
        E[1:, 0] = 1.0
        E[1:, 1:] = np.diag(self.z_supp)
        evals = eig(E, B, right=False)
        return evals[np.isfinite(evals)]

    def residues(self):
        pol = self.poles()
        if len(pol) == 0:
            return np.empty(0, dtype=complex)
        diff = pol[:, None] - self.z_supp[None, :]
        N_pol = np.sum((self.w_bary * self.f_supp)[None, :] / diff, axis=1)
        Dp_pol = -np.sum(self.w_bary[None, :] / (diff**2), axis=1)
        return N_pol / Dp_pol


# ==============================================================================
# 3. Real-Valued Variable Projection (Conjugate-Paired Basis + Greedy AAA)
# ==============================================================================
def build_phi(w, theta):
    """
    Build real basis matrix Phi(w, theta) of shape (len(w), 1 + 2*n_conj).
    theta = [sigma_1..sigma_n, log(omega_1)..log(omega_n)], enforcing omega_j > 0.
    """
    n = len(theta) // 2
    sigma = theta[:n]
    omega = np.exp(theta[n:])
    cols = [np.ones_like(w)]
    if n > 0:
        dx = w[:, None] - sigma[None, :]
        om = omega[None, :]
        denom = dx**2 + om**2
        conj_block = np.empty((len(w), 2 * n), dtype=float)
        conj_block[:, 0::2] = dx / denom
        conj_block[:, 1::2] = om / denom
        cols.append(conj_block)
    return np.column_stack(cols)


def build_dphi_k(w, theta, k):
    """
    Build directional derivative matrix [(dPhi / dtheta_m) @ k] of shape (len(w), 2*n_conj)
    via Cauchy-Riemann symmetry for Kaufman Jacobian projection.
    """
    n = len(theta) // 2
    if n == 0:
        return np.empty((len(w), 0), dtype=float)
    sigma = theta[:n]
    omega = np.exp(theta[n:])
    u = k[1::2]
    v = k[2::2]

    dx = w[:, None] - sigma[None, :]
    om = omega[None, :]
    denom2 = (dx**2 + om**2) ** 2

    A = (dx**2 - om**2) / denom2
    B = (2.0 * om * dx) / denom2
    d_sigma = A * u[None, :] + B * v[None, :]
    d_log_omega = om * (-B * u[None, :] + A * v[None, :])
    return np.column_stack([d_sigma, d_log_omega])


def propose_next_pole(w, target_res, existing_sigma, existing_omega, min_sep=2e-2):
    """
    Run a compact AAA fit on `target_res = F - r_current` to propose one new LHP pole
    z = sigma - i*omega (omega > 0) distinct from existing poles.
    """
    for mmax in (3, 5, 9, 13):
        r = WeightedAAA(w, target_res, rtol=0, mmax=mmax, weights=None)
        z, xi = r.poles(), r.residues()
        keep = (
            (np.imag(z) < -1e-10)
            & (np.abs(xi) > 1e-12)
            & np.isfinite(z)
            & np.isfinite(xi)
        )
        if np.any(keep):
            z_lhp = z[keep]
            xi_lhp = xi[keep]
            scores = np.abs(xi_lhp) / np.sqrt(-z_lhp.imag)
            for idx in np.argsort(scores)[::-1]:
                sig = float(z_lhp[idx].real)
                om = float(-z_lhp[idx].imag)
                if len(existing_sigma) == 0 or np.min(np.hypot(existing_sigma - sig, existing_omega - om)) > min_sep:
                    return sig, om

    # Fallback: place pole at residual peak with a distinct damping scale
    peak_idx = int(np.argmax(np.abs(target_res)))
    sig = float(w[peak_idx])
    om = 0.25 / (1.0 + 0.5 * len(existing_sigma))
    while len(existing_sigma) > 0 and np.min(np.hypot(existing_sigma - sig, existing_omega - om)) <= min_sep:
        om *= 0.6
    return sig, max(om, 1e-3)


class RealRationalVarPro:
    """Real-valued Variable Projection refiner for conjugate-paired AAA poles."""

    def __init__(self, support, F):
        self.w = np.real(np.asarray(support, dtype=float))
        self.F = np.real(np.asarray(F, dtype=float))
        self._last_theta = None
        self._last_solve = None

    def _solve(self, theta):
        if self._last_theta is not None and np.array_equal(theta, self._last_theta):
            return self._last_solve
        Phi = build_phi(self.w, theta)
        Q, R = np.linalg.qr(Phi)
        k = np.linalg.lstsq(R, Q.T @ self.F, rcond=None)[0]
        residual = Phi @ k - self.F
        self._last_theta = theta.copy()
        self._last_solve = (Q, k, residual)
        return self._last_solve

    def residual(self, theta):
        return self._solve(theta)[2]

    def kaufman_jacobian(self, theta):
        Q, k, _ = self._solve(theta)
        dPhi = build_dphi_k(self.w, theta, k)
        return dPhi - Q @ (Q.T @ dPhi)

    def refine(self, sigma0, omega0):
        sigma0 = np.asarray(sigma0, dtype=float)
        omega0 = np.asarray(omega0, dtype=float)
        n = len(sigma0)
        if n == 0:
            return sigma0, omega0

        theta0 = np.concatenate([sigma0, np.log(omega0)])
        self._last_theta = None
        try:
            sol = least_squares(
                self.residual, theta0, method="lm", jac=self.kaufman_jacobian, max_nfev=250 * n
            )
            sig_fit = sol.x[:n]
            om_fit = np.exp(sol.x[n:])
            if (
                np.all(np.isfinite(sig_fit))
                and np.all(np.isfinite(om_fit))
                and np.sum(sol.fun**2) <= np.sum(self.residual(theta0) ** 2)
            ):
                return sig_fit, om_fit
        except Exception:
            pass
        return sigma0, omega0

     


# ==============================================================================
# 4. Fitting Methods Returning Unified HEOM Parameters (C, gam, zeta)
# ==============================================================================
def to_heom_arrays(C, gam):
    """Expand active LHP modes into full HEOM arrays with conjugate partners."""
    gam_ks = np.concatenate([gam, np.conj(gam)])
    C_ks = np.concatenate([C, np.zeros_like(C)])
    return C_ks, gam_ks


def fit_plain_aaa(bath, M_target, omega_lim=6.0, n_grid=3001):
    """Standard frequency-domain AAA (Xu et al. 2022) targeting ~M_target LHP modes."""
    w = np.linspace(-omega_lim, omega_lim, n_grid)
    F = np.real(bath.exact_Cw(w) * 2.0 * np.pi)
    r = WeightedAAA(w, F, rtol=0, mmax=2 * M_target + 1, weights=None)
    z, xi = r.poles(), r.residues()
    zeta = float(np.real(np.sum(r.w_bary * r.f_supp) / np.sum(r.w_bary)))

    keep = (np.imag(z) < -1e-10) & (np.abs(xi) > 1e-10) & np.isfinite(z) & np.isfinite(xi)
    gam = 1j * z[keep]
    C = -1j * xi[keep]
    keep2 = (np.real(gam) > 1e-8) & (np.abs(C) > 1e-10)
    return C[keep2], gam[keep2], zeta


def fit_oneshot_aaa_varpro(bath, M_target, omega_lim=6.0, n_grid=3001):
    """One-shot AAA followed by a single post-hoc RealRationalVarPro polish."""
    w = np.linspace(-omega_lim, omega_lim, n_grid)
    F = np.real(bath.exact_Cw(w) * 2.0 * np.pi)
    r = WeightedAAA(w, F, rtol=0, mmax=2 * M_target + 1, weights=None)
    z, xi = r.poles(), r.residues()
    keep = (np.imag(z) < -1e-10) & (np.abs(xi) > 1e-10) & np.isfinite(z) & np.isfinite(xi)
    z_lhp = z[keep]

    vp = RealRationalVarPro(w, F)
    sigma, omega = vp.refine(z_lhp.real, -z_lhp.imag)
    _, k, _ = vp._solve(np.concatenate([sigma, np.log(omega)]))

    zeta = float(k[0])
    u, v = k[1::2], k[2::2]
    gam = omega + 1j * sigma
    C = 0.5 * (v - 1j * u)
    keep2 = (np.real(gam) > 1e-8) & (np.abs(C) > 1e-10)
    return C[keep2], gam[keep2], zeta



def fit_esprit(bath, M_target, t_max=30.0, n_samples=1001):
    """
    Time-domain ESPRIT decomposition (Takahashi et al., J. Chem. Phys. 160, 204105, 2024)
    from Hankel SVD of C(t) sampled uniformly on [0, t_max].
    """
    t_grid = np.linspace(0.0, t_max, n_samples)
    dt = t_grid[1] - t_grid[0]
    c_data = bath.exact_Ct(t_grid)

    L = n_samples // 2
    K_cols = n_samples - L + 1
    idx = np.arange(L)[:, None] + np.arange(K_cols)[None, :]
    H = c_data[idx]

    U, _, _ = svd(H, full_matrices=False)
    U_s = U[:, :M_target]
    U1 = U_s[:-1, :]
    U2 = U_s[1:, :]

    Psi, _, _, _ = lstsq(U1, U2)
    mu = np.linalg.eigvals(Psi)

    mu = np.where(np.abs(mu) > 1e-15, mu, 1e-15 + 0j)
    gam = -np.log(mu) / dt
    unstable = np.real(gam) <= 1e-10
    if np.any(unstable):
        gam[unstable] = 1e-10 + 1j * np.imag(gam[unstable])

    V = np.exp(-t_grid[:, None] * gam[None, :])
    C, _, _, _ = lstsq(V, c_data)
    return C, gam, 0.0


# ==============================================================================
# 5. Reconstruction Helpers & Full Benchmark Execution
# ==============================================================================
def eval_Cw_2pi_from_modes(w, C, gam, zeta):
    if len(gam) == 0:
        return np.full_like(w, zeta, dtype=float)
    z_lhp = -1j * gam
    xi_lhp = 1j * C
    term = xi_lhp[None, :] / (w[:, None] - z_lhp[None, :])
    return zeta + 2.0 * np.sum(term.real, axis=1)


def eval_Ct_from_modes(t, C, gam):
    if len(gam) == 0:
        return np.zeros_like(t, dtype=complex)
    return np.exp(-t[:, None] * gam[None, :]) @ C


def run_benchmark():
    bath = BosonicSemicircularBath(lam=0.5, wc=2.0, beta=100.0)
    omega_lim = 3.0 * bath.wc  # [-6.0, 6.0], matching 3*W window
    t_max = 100.0

    # Evaluation grids: in-window [0, t_max], extrapolated [t_max, 4*t_max], and frequency
    t_in = np.linspace(0.0, t_max, 1501)
    t_ext = np.linspace(t_max, 4.0 * t_max, 1501)
    w_eval = np.linspace(-omega_lim, omega_lim, 3001)

    Ct_in_exact = bath.exact_Ct(t_in)
    Ct_ext_exact = bath.exact_Ct(t_ext)
    Fw_exact = np.real(bath.exact_Cw(w_eval) * 2.0 * np.pi)

    norm_Ct_in = np.linalg.norm(Ct_in_exact)
    norm_Fw = np.linalg.norm(Fw_exact)

    M_list = [3, 5, 7, 9, 11]
    method_names = [
        "Plain AAA (Xu 2022)",
        "AAA + Post-hoc VarPro",
        "ESPRIT (Takahashi 2024)",
    ]
    results = {name: {"M": [], "l2_t": [], "max_t": [], "ext_t": [], "l2_w": [], "ms": []} for name in method_names}
    snapshot_M7 = {}

    header = (
        f"{'Method':<24s} | {'M':>2s} | {'L2 C(t) in':>10s} | {'Max C(t) in':>11s} | "
        f"{'Max C(t) ext':>12s} | {'L2 C(w)':>10s} | {'min Re(gam)':>11s} | {'Time':>7s}"
    )
    print("Bosonic Semicircular Bath Benchmark (lam=0.5, wc=2.0, beta=10.0, t_max=30.0)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for M_target in M_list:
        dispatch = [
            ("Plain AAA (Xu 2022)", lambda: fit_plain_aaa(bath, M_target, omega_lim=omega_lim)),
            ("AAA + Post-hoc VarPro", lambda: fit_oneshot_aaa_varpro(bath, M_target, omega_lim=omega_lim)),
            ("ESPRIT (Takahashi 2024)", lambda: fit_esprit(bath, M_target, t_max=t_max)),
        ]
        for name, fn in dispatch:
            t0 = time.perf_counter()
            C, gam, zeta = fn()
            dt_ms = 1e3 * (time.perf_counter() - t0)

            Ct_in_fit = eval_Ct_from_modes(t_in, C, gam)
            Ct_ext_fit = eval_Ct_from_modes(t_ext, C, gam)
            Fw_fit = eval_Cw_2pi_from_modes(w_eval, C, gam, zeta)

            l2_t = np.linalg.norm(Ct_in_fit - Ct_in_exact) / norm_Ct_in
            max_t = np.max(np.abs(Ct_in_fit - Ct_in_exact))
            ext_t = np.max(np.abs(Ct_ext_fit - Ct_ext_exact))
            l2_w = np.linalg.norm(Fw_fit - Fw_exact) / norm_Fw
            min_re = float(np.min(np.real(gam))) if len(gam) > 0 else np.nan

            results[name]["M"].append(len(gam))
            results[name]["l2_t"].append(l2_t)
            results[name]["max_t"].append(max_t)
            results[name]["ext_t"].append(ext_t)
            results[name]["l2_w"].append(l2_w)
            results[name]["ms"].append(dt_ms)

            if M_target == 7:
                snapshot_M7[name] = (C, gam, zeta, Ct_in_fit, Fw_fit)

            print(
                f"{name:<24s} | {len(gam):2d} | {l2_t:10.3e} | {max_t:11.3e} | "
                f"{ext_t:12.3e} | {l2_w:10.3e} | {min_re:11.3e} | {dt_ms:5.1f}ms"
            )
        print("-" * len(header))

    # ==========================================================================
    # 6. 4-Panel Diagnostic Plot
    # ==========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=140)
    styles = {
        "Plain AAA (Xu 2022)": ("o--", "#6c757d"),
        "AAA + Post-hoc VarPro": ("s-.", "#2b8cbe"),
        "ESPRIT (Takahashi 2024)": ("^-", "#1b9e77"),
    }

    # Panel (a): In-window C(t) relative L2 error vs M
    ax = axes[0, 0]
    for name, (sty, col) in styles.items():
        ax.semilogy(results[name]["M"], results[name]["l2_t"], sty, color=col, lw=2, ms=6, label=name)
    ax.set_title(f"(a) In-Window $C(t)$ Relative $L_2$ Error ($t \\in [0, {t_max}]$)")
    ax.set_xlabel("Active HEOM Modes $M$")
    ax.set_ylabel("Relative $L_2$ Error")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8.5)

    # Panel (b): Frequency-domain C(w) relative L2 error vs M
    ax = axes[0, 1]
    for name, (sty, col) in styles.items():
        ax.semilogy(results[name]["M"], results[name]["l2_w"], sty, color=col, lw=2, ms=6, label=name)
    ax.set_title("(b) Frequency-Domain $2\\pi C(\\omega)$ Relative $L_2$ Error")
    ax.set_xlabel("Active HEOM Modes $M$")
    ax.set_ylabel("Relative $L_2$ Error")
    ax.grid(True, which="both", alpha=0.3)

    # Panel (c): Time-domain error profile |C_fit(t) - C_exact(t)| at M = 7
    ax = axes[1, 0]
    for name, (sty, col) in styles.items():
        _, _, _, Ct_fit7, _ = snapshot_M7[name]
        ax.semilogy(t_in, np.abs(Ct_fit7 - Ct_in_exact) + 1e-16, "-", color=col, lw=1.6, label=name)
    ax.set_title("(c) Pointwise Error $|C_{\\mathrm{fit}}(t) - C_{\\mathrm{exact}}(t)|$ at $M = 7$")
    ax.set_xlabel("Time $t$")
    ax.set_ylabel("Absolute Error")
    ax.grid(True, which="both", alpha=0.3)

    # Panel (d): Pole locations gamma_k = Re(gamma) + i Im(gamma) at M = 7
    ax = axes[1, 1]
    matsubara_n = np.arange(1, 6) * (2.0 * np.pi / bath.beta)
    ax.scatter(matsubara_n, np.zeros_like(matsubara_n), marker="x", s=70, c="k", label="Exact Matsubara $\\nu_n$")
    ax.axhline(bath.wc, color="k", ls=":", lw=1, alpha=0.6, label="Band edges $\\pm\\omega_c$")
    ax.axhline(-bath.wc, color="k", ls=":", lw=1, alpha=0.6)
    for name, (sty, col) in styles.items():
        _, gam7, _, _, _ = snapshot_M7[name]
        marker = sty[0]
        ax.scatter(np.real(gam7), np.imag(gam7), marker=marker, s=55, color=col, alpha=0.85, label=name)
    ax.set_title("(d) Extracted HEOM Exponents $\\gamma_k$ ($M = 7$)")
    ax.set_xlabel("Damping Rate $\\mathrm{Re}(\\gamma_k)$")
    ax.set_ylabel("Oscillation Frequency $\\mathrm{Im}(\\gamma_k)$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig("benchmark_semicircular_bcf.png", dpi=150)
    plt.show()
    print("\nSaved diagnostic figure to 'benchmark_semicircular_bcf.png'.")


if __name__ == "__main__":
    run_benchmark()