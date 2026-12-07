import numpy as np
from scipy.optimize import least_squares


def pair_aaa_poles(z, xi, tol_imag=1e-10, tol_res=1e-10):
    """
    Extract LHP poles z_j = sigma_j - i*omega_j (omega_j > 0) and residues xi_j
    from AAA output (works on either full poles or pre-filtered LHP poles).
    """
    z = np.asarray(z, dtype=complex)
    xi = np.asarray(xi, dtype=complex)

    keep = (np.imag(z) < -tol_imag) & (np.abs(xi) > tol_res) & np.isfinite(z) & np.isfinite(xi)
    z_lhp = z[keep]
    xi_lhp = xi[keep]

    sigma0 = z_lhp.real.copy()
    omega0 = -z_lhp.imag.copy()  # strictly > 0 since imag(z_lhp) < 0
    return sigma0, omega0, xi_lhp


def build_phi(w, theta):
    """
    Build real basis matrix Phi(w, theta) of shape (len(w), 1 + 2*n_conj).
    theta = [sigma_1..sigma_n, log(omega_1)..log(omega_n)]
    Columns: [1, (w - sigma_1)/D_1, omega_1/D_1, ...]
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
    Build directional derivative matrix [(dPhi / dtheta_m) @ k]
    of shape (len(w), 2*n_conj) for Kaufman Jacobian projection.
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


class RealRationalVarPro:
    """Unweighted real Variable Projection refiner for conjugate-paired AAA poles."""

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

    def refine(self, sigma0, omega0, jac="kaufman"):
        sigma0 = np.asarray(sigma0, dtype=float)
        omega0 = np.asarray(omega0, dtype=float)
        n = len(sigma0)
        if n == 0:
            return sigma0, omega0

        theta0 = np.concatenate([sigma0, np.log(omega0)])
        jac_func = self.kaufman_jacobian if jac == "kaufman" else jac
        self._last_theta = None

        try:
            sol = least_squares(self.residual, theta0, method="lm", jac=jac_func)
            sig_fit = sol.x[:n]
            om_fit = np.exp(sol.x[n:])

            init_cost = np.sum(self.residual(theta0) ** 2)
            final_cost = np.sum(sol.fun**2)

            if (
                np.all(np.isfinite(sig_fit))
                and np.all(np.isfinite(om_fit))
                and final_cost <= init_cost
            ):
                return sig_fit, om_fit
        except Exception as exc:
            print(f"[RealRationalVarPro] Refinement failed ({exc}); retaining initial poles.")

        return sigma0, omega0

    def fit(self, z, xi, jac="kaufman"):
        """Pair LHP AAA poles/residues, refine via VarPro, and return (sigma, omega, k, residual)."""
        sigma0, omega0, _ = pair_aaa_poles(z, xi)
        sigma, omega = self.refine(sigma0, omega0, jac=jac)
        theta_opt = np.concatenate([sigma, np.log(omega)])
        _, k, residual = self._solve(theta_opt)
        return sigma, omega, k, residual