import numpy as np
from scipy.optimize import least_squares


class weightedVarPro:
    """Weighted Variable Projection refiner """

    def __init__(self, support, F, weights=None):
        self.w = np.real(np.asarray(support))
        self.w2 = self.w**2
        self.F = np.real(np.asarray(F))
        M = len(self.F)
        if weights is None:
            self.weights = np.ones(M, dtype=float)
        else:
            self.weights = np.atleast_1d(np.real(weights)).astype(float)
        self.wF = self.weights * self.F

        self._last_log_eta = None
        self._last_solve = None

    def _solve(self, log_eta):
        if self._last_log_eta is not None and np.array_equal(
            log_eta, self._last_log_eta
        ):
            return self._last_solve

        eta = np.exp(log_eta)
        phi_cols = [np.ones_like(self.w)] + [1.0 / (self.w2 + e**2) for e in eta]
        Phi = np.column_stack(phi_cols)

        Q, R = np.linalg.qr(self.weights[:, None] * Phi)
        k = np.linalg.lstsq(R, Q.T @ self.wF, rcond=None)[0]
        residual = self.weights * (Phi @ k) - self.wF

        self._last_log_eta = log_eta.copy()
        self._last_solve = (eta, Q, k, residual)
        return self._last_solve

    def residual(self, log_eta):
        return self._solve(log_eta)[3]

    def kaufman_jacobian(self, log_eta):
        eta, Q, k, _ = self._solve(log_eta)
        dPhi = np.column_stack(
            [
                self.weights * (-2.0 * e**2 / (self.w2 + e**2) ** 2) * k[n + 1]
                for n, e in enumerate(eta)
            ]
        )
        return dPhi - Q @ (Q.T @ dPhi)

    def refine(self, eta0, jac="kaufman"):
        eta0 = np.real(np.asarray(eta0, dtype=complex))
        if len(eta0) == 0:
            return eta0

        initial_log_eta = np.log(eta0)
        jac_func = self.kaufman_jacobian if jac == "kaufman" else jac
        self._last_log_eta = None  # Reset tracking state

        try:
            sol = least_squares(
                self.residual, initial_log_eta, method="lm", jac=jac_func
            )
            eta_fit = np.exp(sol.x)

            initial_res_norm = np.sum(self.residual(initial_log_eta) ** 2)
            final_res_norm = np.sum(sol.fun**2)

            if np.all(np.isfinite(eta_fit)) and final_res_norm <= initial_res_norm:
                return eta_fit

        except Exception as exc:
            print(f"[VarProRefiner] Refinement failed ({exc}); retaining initial eta0.")

        return eta0

    def fit(self, eta0, jac="kaufman"):
        """Refines poles and returns final poles, amplitudes, and residuals."""
        eta = self.refine(eta0, jac=jac)
        _, _, k, residual = self._solve(np.log(eta))
        return eta, k, residual