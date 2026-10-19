 # self.spectral_density = spectral_density
        # self.tm_poles = kwargs.pop('tm_poles', [])   # [(p, Ω, Γ), ...]


import numpy as np


def _j_analytic(self, w):
    #     # Analytic Spectral density. For baths without analytic pole structure
    #     p = self.params
    #     w = np.real(np.asarray(w, dtype=complex))
    #     if self.spectral_density == 'exp_ohmic':
    #         return p['eta'] * w * np.exp(-np.abs(w) / p['omega_c'])
        return np.real(self.bcf.J(w))

    # def _jw_poles_residues(self):
    #     p = self.params
    #     sd = self.spectral_density
    #     poles, residues = [], []

    #     if sd == 'tannor_meier':
    #         for p_l, Omega_l, Gamma_l in self.tm_poles:
    #             r = p_l / (8j * Omega_l * Gamma_l)
    #             poles += [Omega_l + 1j * Gamma_l, -Omega_l + 1j * Gamma_l]
    #             residues += [r, -r]

    #     elif sd == 'exp_ohmic':
    #         # No finite pole set: rational fit of the spectral density with PyiA4's WeightedAAA
    #         w = np.linspace(-p['jw_omega_lim'], p['jw_omega_lim'], p['jw_N_support'])
    #         r = WeightedAAA(w, self._j_analytic(w), rtol=0, mmax=p['jw_max_terms'])
    #         z, xi = r.poles(), r.residues()
    #         keep = (np.imag(z) > 1e-10) & (np.abs(xi) > 1e-10) \
    #                & np.isfinite(z) & np.isfinite(xi)
    #         poles, residues = list(z[keep]), list(xi[keep])

    #     elif sd == 'drude_lorentz':
    #         for i in range(1, p['n_poles'] + 1):
    #             gi = p['gamma'] / i
    #             poles.append(1j * gi)
    #             residues.append(p['eta'] * gi / 2.0)
    #     # If no spectral density specified then raise an error
    #     else:
    #         raise ValueError(f"Unknown spectral_density {sd!r}")

    #     return poles, residues


def sbeta_exact(self, w):
        # Calculate the exact form of S_beta
        beta = self.params['beta']
        w = np.asarray(w, dtype=float)
        small = np.abs(beta * w) < 1e-6
        # Fall back for the non-analytic spectral densities so it is more general
        if self.spectral_density == 'exp_ohmic':
            w_safe = np.where(small, 1.0, w)
            S = 2.0 * self._j_analytic(w_safe) / (-np.expm1(-beta * w_safe))
            S0 = 2.0 * self.params['eta'] / beta + self._j_analytic(w)
        else:
            S = 2.0 * np.pi * np.real(self.bcf.exact_Cw(w))
            S0 = 2.0 * np.real(self.bcf.J_over_w(w)) / beta + np.real(self.bcf.J(w)) # small w limit (I think you need this because of the way it is computed in PyiA4)
        # the np.real is just to set the data type as real
        return np.where(small, S0, S)


def run_name(self, prefix="TCF_convergence"):
    p = self.params
    sd = self.spectral_density
    parts = [prefix, f"beta{_safe(p['beta'])}", sd]
    if sd == 'drude_lorentz':
        parts += [f"eta{_safe(p['eta'])}", f"gamma{_safe(p['gamma'])}",
                    f"npoles{p['n_poles']}"]
    elif sd == 'exp_ohmic':
        parts += [f"eta{_safe(p['eta'])}", f"omegac{_safe(p['omega_c'])}"]
    elif sd == 'tannor_meier':
        parts += [f"tm{i}_p{_safe(a)}_O{_safe(O)}_G{_safe(G)}"
                    for i, (a, O, G) in enumerate(self.tm_poles)]
    parts.append(f"tol{self.target_tol:.0e}".replace("-", "m"))
    if any('heom' in r for r in self.results.values()):
        parts += [f"Delta{_safe(p['Delta'])}", f"eps{_safe(p['eps'])}",
                    f"tmax{_safe(p['tmax'])}", f"rms{self.rms_tol:.0e}".replace("-", "m")]
    return "_".join(parts)