
import os
import io
import sys
import time
import uuid
import shutil
import contextlib

import numpy as np
import matplotlib.pyplot as plt

from PyiA4 import iA4Decomposition         
from Bose_BCF import BoseBCF               
from utils.wAAA import WeightedAAA         
from utils.Pade import padeNoN, padeNm1oN


METHOD_LABELS = {'aaa': 'AAA', 'a4': 'A4', 'pade': 'Pade', 'matsubara': 'Matsubara'}


@contextlib.contextmanager
def _quiet(enabled=True):
    # silence the progress prints from PyiA4 (aesthetic change)
    if not enabled:
        yield
        return
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def _sci_tex(x, digits=1):
    """x as mathtext scientific notation, e.g. 8.3\\times10^{-4}."""
    mant, exp = f"{x:.{digits}e}".split("e")
    return rf"{mant}\times10^{{{int(exp)}}}"


def _safe(x):
    return str(x).replace(".", "p").replace("-", "m")


class TCFConvergence:

    def __init__(self, spectral_density='drude_lorentz', **kwargs):
        self.spectral_density = spectral_density
        self.tm_poles = kwargs.pop('tm_poles', [])   # [(p, Ω, Γ), ...]
        self.trapz = getattr(np, 'trapezoid', getattr(np, 'trapz', None)) #backwards-compatible numpy trapz
        self.params = {
            'beta': 1.0,
            'eta': 1.0,
            'gamma': 1.0,
            'n_poles': 1,
            'omega_c': 1.0,        # exp_ohmic cutoff
            'jw_max_terms': 30,    # exp_ohmic: AAA terms for the pole fit
            'jw_omega_lim': 200.0, # exp_ohmic: pole-fit window
            'jw_N_support': 20000,
            'omega_lim': 100.0,     # starting AAA/A4 support window
            'omega_ref_max': 500.0,
            'N_ref_min': 5000,
            'N_ref_max': 50000,
            'pade_variant': 'NoN', # 'NoN' or 'Nm1oN'
            'quiet': True,
            # TLS system + starting HEOM settings
            'Delta': 1.0,
            'eps': 0.0,
            'tmax': 10.0,
            'dt': 0.01,            # starting dt (halved until converged)
            'L': 4,                # starting hierarchy depth (raised until converged)
        }
        self.params.update(kwargs)

        # Convergence controls
        self.loop = {
            'aaa':       dict(K0=1, DK=2, K_MAX=60),
            'a4':        dict(K0=1, DK=1, K_MAX=60),
            'pade':      dict(K0=4, DK=1, K_MAX=60),
            'matsubara': dict(K0=1, DK=1, K_MAX=200),
            'OMEGA_MAX': 5000.0,
            'OMEGA_GROW': 1.5,
            'MAX_ITER': 80,
            'heom': dict(dt_min=0.005, L_max=12),   # dt floor / L ceiling
        }

        self.results = {}
        self._build_bath()

    def _j_analytic(self, w):
        # Analytic Spectral density. For baths without analytic pole structure
        p = self.params
        w = np.real(np.asarray(w, dtype=complex))
        if self.spectral_density == 'exp_ohmic':
            return p['eta'] * w * np.exp(-np.abs(w) / p['omega_c'])
        return np.real(self.bcf.J(w))

    def _jw_poles_residues(self):
        p = self.params
        sd = self.spectral_density
        poles, residues = [], []

        if sd == 'tannor_meier':
            for p_l, Omega_l, Gamma_l in self.tm_poles:
                r = p_l / (8j * Omega_l * Gamma_l)
                poles += [Omega_l + 1j * Gamma_l, -Omega_l + 1j * Gamma_l]
                residues += [r, -r]

        elif sd == 'exp_ohmic':
            # No finite pole set: rational fit of the spectral density with PyiA4's WeightedAAA
            w = np.linspace(-p['jw_omega_lim'], p['jw_omega_lim'], p['jw_N_support'])
            r = WeightedAAA(w, self._j_analytic(w), rtol=0, mmax=p['jw_max_terms'])
            z, xi = r.poles(), r.residues()
            keep = (np.imag(z) > 1e-10) & (np.abs(xi) > 1e-10) \
                   & np.isfinite(z) & np.isfinite(xi)
            poles, residues = list(z[keep]), list(xi[keep])

        elif sd == 'drude_lorentz':
            for i in range(1, p['n_poles'] + 1):
                gi = p['gamma'] / i
                poles.append(1j * gi)
                residues.append(p['eta'] * gi / 2.0)
        # If no spectral density specified then raise an error
        else:
            raise ValueError(f"Unknown spectral_density {sd!r}")

        return poles, residues

    def _build_bath(self):
        # build the bath using BoseBCF
        self.jw_poles, self.jw_residues = self._jw_poles_residues()
        self.bcf = BoseBCF(beta=self.params['beta'])
        self.bcf.set_Jw(self.jw_poles, self.jw_residues)

    def _new_bcf(self):
        bcf = BoseBCF(beta=self.params['beta'])
        bcf.set_Jw(self.jw_poles, self.jw_residues)
        return bcf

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

    @staticmethod
    def sbeta_fitted(C_ks, gam_ks, w, zeta=0.0):
        # reconstruct the fitted S_beta from the decompositions
        C_ks = np.asarray(C_ks, dtype=complex)
        gam_ks = np.asarray(gam_ks, dtype=complex)
        w = np.asarray(w, dtype=float)
        S = np.sum(C_ks[:, None] / (gam_ks[:, None] - 1j * w[None, :]), axis=0)
        S += np.sum(np.conj(C_ks)[:, None] / (np.conj(gam_ks)[:, None] + 1j * w[None, :]), axis=0)
        S += np.real(zeta)
        return np.real(S)

    def _n_support(self, omega_lim):
        # adaptive n_support grid
        beta = self.params['beta']
        return max(int(omega_lim * 100), int(beta * omega_lim / (2 * np.pi) * 10))

    # BCF DECOMPOSITIONS

    def fit_aaa(self, K, omega_lim):
        N = self._n_support(omega_lim)
        w = np.linspace(-omega_lim, omega_lim, N)
        with _quiet(self.params['quiet']):
            r = WeightedAAA(w, self.sbeta_exact(w), rtol=0, mmax=K)
        z, xi = r.poles(), r.residues()
        zeta = np.real(np.sum(r.w_bary * r.f_supp) / np.sum(r.w_bary))  # r(infty)

        keep = (np.imag(z) < -1e-10) & (np.abs(xi) > 1e-10) \
               & np.isfinite(z) & np.isfinite(xi) # I added this cuz there is no Froissart doublets cleanup on our AAA :)
        gam = 1j * z[keep]
        C = -1j * xi[keep]
        keep = (np.real(gam) > 1e-8) & (np.abs(C) > 1e-10)
        gam, C = gam[keep], C[keep]

        # conjugate partners
        gam_ks = np.concatenate([gam, np.conj(gam)])
        C_ks = np.concatenate([C, np.zeros_like(C)])
        return C_ks, gam_ks, zeta, len(C_ks), N

    def fit_a4(self, K, omega_lim):
        p = self.params
        N = self._n_support(omega_lim)
        with _quiet(p['quiet']): # the outputs were a bit superfluous
            a4 = iA4Decomposition(beta=p['beta'], J_func=self._j_analytic, K=K,
                                  w_max=omega_lim, N_support=N // 2 + 1,
                                  distribution='Bose')
            eta_n, k_n = a4.compute(doplot=False)
        bcf = self._new_bcf()
        bcf.set_Rg_lorentzian_form(eta_n, k_n)
        C_ks, gam_ks, zeta = bcf.compute_bcf()
        return C_ks, gam_ks, zeta, len(C_ks), N

    def fit_pade(self, N_pade, omega_lim=None):
        variant = self.params['pade_variant']
        pade = padeNm1oN if variant == 'Nm1oN' else padeNoN
        eta_n, k_n = pade(N_pade, beta=self.params['beta'])
        bcf = self._new_bcf()
        bcf.set_Rg_lorentzian_form(eta_n, k_n)
        C_ks, gam_ks, zeta = bcf.compute_bcf()
        keep = np.abs(C_ks) > 1e-15
        return C_ks[keep], gam_ks[keep], zeta, int(keep.sum()), None

    def fit_matsubara(self, N_mats, omega_lim=None):
        with _quiet(self.params['quiet']):
            C_ks, gam_ks, zeta = self.bcf.compute_mats_infin_bcf(N_mats)
        return C_ks, gam_ks, zeta, len(C_ks), None

    # CONVERGENCE LOOPS

    def _make_ref_grid(self):
        p = self.params
        w_max = p['omega_ref_max']
        dw_min = 2.0 * np.pi / p['beta'] / 10.0
        N = max(p['N_ref_min'], min(p['N_ref_max'], int(2.0 * w_max / dw_min)))
        return np.linspace(-w_max, w_max, N)

    # Scoring helpers!

    def _scorer(self, w_ref, S_ref):
        norm = max(self.trapz(S_ref**2, w_ref), 1e-14) # Just makes sure a division by 0 isnt passed
        amp = np.max(np.abs(S_ref)) * 1000.0 + 1.0 # when the loop would reject a run

        def score(fit_out):
            C, gam, zeta = fit_out[:3]
            S = self.sbeta_fitted(C, gam, w_ref, zeta)
            ok = np.all(np.isfinite(S)) and np.max(np.abs(S)) < amp
            return S, ok

        def diff(S1, S2):
            return self.trapz((S1 - S2)**2, w_ref) / norm

        return score, diff

    def _joint_loop(self, method, fit_fn, w_ref, S_ref, tol):

        # Grow width and w_lim together
        
        name = METHOD_LABELS[method]
        ctl = self.loop[method]
        DK, K_MAX = ctl['DK'], ctl['K_MAX']
        OMEGA_MAX, GROW = self.loop['OMEGA_MAX'], self.loop['OMEGA_GROW']
        score, diff = self._scorer(w_ref, S_ref)

        def fit(K, w):
            out = fit_fn(K, w)
            S, ok = score(out)
            return dict(C=out[0], gam=out[1], zeta=out[2], W=out[3], N=out[4],
                        K=K, omega_lim=w, S=S, ok=ok)

        omega_lim = max(self.params['omega_lim'], 15.0 * self.params['gamma'])
        cur = fit(ctl['K0'], omega_lim)
        cur['err'] = diff(cur['S'], S_ref)
        best = dict(cur)
        history = []
        converged = False

        print(f"\n--- {name}: joint (W, ω) convergence ---")
        for it in range(self.loop['MAX_ITER']):
            nxt_K = fit(cur['K'] + DK, cur['omega_lim']) if cur['K'] + DK <= K_MAX else None
            if nxt_K is not None and not nxt_K['ok']:
                nxt_K = None
            dW = diff(cur['S'], nxt_K['S']) if nxt_K else 0.0

            w_wide = min(cur['omega_lim'] * GROW, OMEGA_MAX)
            nxt_w = fit(cur['K'], w_wide) if w_wide > cur['omega_lim'] else None
            if nxt_w is not None and not nxt_w['ok']:
                nxt_w = None
            dw = diff(cur['S'], nxt_w['S']) if nxt_w else 0.0

            err = diff(cur['S'], S_ref)
            history.append((cur['K'], cur['W'], cur['omega_lim'], err))
            print(f"[{name:<4} #{it+1:02d}] K={cur['K']} ω={cur['omega_lim']:.1f} "
                  f"W={cur['W']} | δW={dW:.3e}  δω={dw:.3e}  δexact={err:.3e}")

            if err < best['err']:
                best = dict(cur, err=err)

            if dW < tol and dw < tol and err < tol:
                converged = True
                print(f"{name} converged: W={cur['W']} K={cur['K']} ω={cur['omega_lim']:.1f}")
                break

            steps = {}
            if dW >= tol and nxt_K is not None: steps['W'] = (dW, nxt_K)
            if dw >= tol and nxt_w is not None: steps['omega'] = (dw, nxt_w)

            if not steps:
                if err > tol and cur['K'] + DK <= K_MAX:
                    cur = fit(cur['K'] + DK, cur['omega_lim'])
                    continue
                break
            cur = max(steps.values(), key=lambda v: v[0])[1]
        else:
            print(f"  [!] {name}: max iterations ({self.loop['MAX_ITER']}) reached.")

        return self._finish(method, best, history, converged)

    def _order_loop(self, method, fit_fn, w_ref, S_ref, tol):

        name = METHOD_LABELS[method]
        ctl = self.loop[method]
        DK, K_MAX = ctl['DK'], ctl['K_MAX']
        score, diff = self._scorer(w_ref, S_ref)

        def fit(N):
            out = fit_fn(N)
            S, ok = score(out)
            return dict(C=out[0], gam=out[1], zeta=out[2], W=out[3], N=None,
                        K=N, omega_lim=None, S=S, ok=ok)

        cur = fit(ctl['K0'])
        cur['err'] = diff(cur['S'], S_ref)
        best = dict(cur)
        history = []
        converged = False

        print(f"\n--- {name}: N convergence ---")
        for it in range(self.loop['MAX_ITER']):
            nxt = fit(cur['K'] + DK) if cur['K'] + DK <= K_MAX else None
            if nxt is not None and not nxt['ok']:
                nxt = None
            dN = diff(cur['S'], nxt['S']) if nxt else 0.0

            err = diff(cur['S'], S_ref)
            history.append((cur['K'], cur['W'], None, err))
            print(f"[{name:<4} #{it+1:02d}] N={cur['K']} W={cur['W']} | "
                  f"δN={dN:.3e}  δexact={err:.3e}")

            if err < best['err']:
                best = dict(cur, err=err)

            if dN < tol and err < tol:
                converged = True
                print(f"{name} converged: W={cur['W']} N={cur['K']}")
                break

            if dN >= tol and nxt is not None:
                cur = nxt
            elif err > tol and cur['K'] + DK <= K_MAX:
                cur = fit(cur['K'] + DK)
            else:
                break
        else:
            print(f"  [!] {name}: max iterations ({self.loop['MAX_ITER']}) reached.")

        return self._finish(method, best, history, converged)

    def _finish(self, method, best, history, converged):
        res = {
            'method': method,
            'C_ks': best['C'], 'gam_ks': best['gam'], 'zeta': best['zeta'],
            'W': best['W'], 'K': best['K'],
            'omega_lim': best['omega_lim'], 'N_support': best['N'],
            'l2_error': best['err'], 'S_fit': best['S'],
            'converged': converged, 'error_history': history,
        }
        tag = "" if converged else "  (best found, NOT converged)"
        print(f"{METHOD_LABELS[method]} final: W={res['W']} K/N={res['K']} "
              f"L2={res['l2_error']:.4e}{tag}")
        return res

    # The actual driver for the TCF and dynamics

    def run(self, methods=('aaa', 'a4', 'pade'), target_tol=1e-3,
            converge_dynamics=False, rms_tol=1e-3, max_abs_tol=5e-3):
        # Set to True for dynamics

        self.target_tol = target_tol
        self.w_ref = self._make_ref_grid()
        self.S_ref = self.sbeta_exact(self.w_ref)
        print(f"[Reference] exact S_β(ω) on ω ∈ ±{self.w_ref[-1]:.3g} "
              f"({self.w_ref.size} pts, Δω={self.w_ref[1]-self.w_ref[0]:.4g})")
        print(f"\n{'='*16} TCF L2 convergence (target {target_tol:.1e}) {'='*16}")

        for m in methods:
            if m == 'aaa':
                r = self._joint_loop('aaa', self.fit_aaa, self.w_ref, self.S_ref, target_tol)
            elif m == 'a4':
                r = self._joint_loop('a4', self.fit_a4, self.w_ref, self.S_ref, target_tol)
            elif m == 'pade':
                r = self._order_loop('pade', self.fit_pade, self.w_ref, self.S_ref, target_tol)
            elif m == 'matsubara':
                r = self._order_loop('matsubara', self.fit_matsubara, self.w_ref, self.S_ref, target_tol)
            else: # so nothing is not passed
                raise ValueError(f"Unknown method {m!r}; choose from {list(METHOD_LABELS)}")
            self.results[m] = r

        self.print_summary()
        if converge_dynamics:
            self.run_dynamics(rms_tol=rms_tol, max_abs_tol=max_abs_tol)
        return self.results

    # HEOM DYNAMICS!!!

    def _system_matrices(self, zeta):
        p = self.params
        H = np.array([[-p['eps'], p['Delta']], [p['Delta'], p['eps']]], dtype=complex)
        q = np.array([[-1, 0], [0, 1]], dtype=complex)
        I = np.eye(2, dtype=complex)
        Vx = np.kron(q, I) - np.kron(I, q.T)
        Xi = -0.5 * zeta * (Vx @ Vx)
        return H, q, Xi

    def _feom_run(self, C_ks, gam_ks, zeta, dt, L, rho0):
        """One Feom HEOM run from system density rho0. Returns (t, rho(t))."""
        from Feom.src.bosons.initialize.setup import Setup, SimConfig

        H, q, Xi = self._system_matrices(zeta)
        cfg = SimConfig(
            {'s_mat': q, 'H_mat': H},
            {'C_ks': np.asarray(C_ks, dtype=complex),
             'gam_ks': np.asarray(gam_ks, dtype=complex), 'zeta': zeta},
            {'dt': dt, 'tmax': self.params['tmax'], 'L': L, 'noSIA': False},
            {'correction_type': 'same_for_each_ADO', 'Xi': Xi},
        )
        tmp_dir = f"tmp_{uuid.uuid4().hex[:8]}"
        with _quiet(self.params['quiet']):
            sim = Setup(cfg)
            sim.set_initial_ADOs(np.asarray(rho0, dtype=complex), '0th')
            try:
                sim.generate_input_files(tmp_folder=tmp_dir)
                sim.insert_executable()
                sim.go(cleanup=0)
                t = np.asarray(sim.t_arr)
                rho = np.asarray(sim.rho)
            finally:
                try:
                    sim.safe_cleanup()
                except Exception:
                    pass
                shutil.rmtree(tmp_dir, ignore_errors=True)
        return t, rho

    def run_heom(self, C_ks, gam_ks, zeta, dt, L):
        rho0 = np.array([[0, 0], [0, 1]], dtype=complex)
        t, rho = self._feom_run(C_ks, gam_ks, zeta, dt, L, rho0)
        return t, (rho[:, 1, 1] - rho[:, 0, 0]).real

    @staticmethod
    def _dyn_diff(t_old, y_old, t_new, y_new):
        y_new = np.interp(t_old, t_new, y_new)
        d = y_new - y_old
        if not np.all(np.isfinite(d)):
            return np.inf, np.inf
        return np.sqrt(np.mean(d**2)), np.max(np.abs(d))

    def converge_dynamics(self, method, rms_tol=1e-3, max_abs_tol=5e-3,
                          dt_init=None, L_init=None):
        # Halve dt and +L until tolerance is reached
        if method not in self.results:
            raise RuntimeError(f"Run the TCF convergence for {method!r} first.")
        r = self.results[method]
        name = METHOD_LABELS[method]
        ctl = self.loop['heom']
        C, gam, zeta = r['C_ks'], r['gam_ks'], r['zeta']

        prev = getattr(self, '_last_heom', None)
        dt = dt_init if dt_init is not None else (prev[0] if prev else self.params['dt'])
        L = L_init if L_init is not None else (max(1, prev[1] - 1) if prev else self.params['L'])

        history = []   # (stage, dt, L, rms, max)
        t0 = time.perf_counter()

        print(f"\n--- {name} HEOM: Stage 1, dt (L = {L}, W = {r['W']}) ---")
        t_old, sz_old = self.run_heom(C, gam, zeta, dt, L)
        dt_converged = False
        while True:
            test_dt = dt * 0.5
            if test_dt < ctl['dt_min']:
                print(f"  [!] dt floor ({ctl['dt_min']}) reached.")
                break
            t_new, sz_new = self.run_heom(C, gam, zeta, test_dt, L)
            rms, mx = self._dyn_diff(t_old, sz_old, t_new, sz_new)
            history.append(('dt', test_dt, L, rms, mx))
            print(f"[{name} dt] {dt:.4g} -> {test_dt:.4g} | RMS={rms:.3e}  max={mx:.3e}")
            if rms < rms_tol and mx < max_abs_tol:
                dt_converged = True
                print(f"{name}: dt converged at {dt:.4g}")
                break
            dt, t_old, sz_old = test_dt, t_new, sz_new

        print(f"\n--- {name} HEOM: Stage 2, L (dt = {dt:.4g}) ---")
        L_converged = False
        while True:
            if L >= ctl['L_max']:
                print(f"  [!] L ceiling ({ctl['L_max']}) reached.")
                break
            try:
                t_new, sz_new = self.run_heom(C, gam, zeta, dt, L + 1)
            except MemoryError:
                print(f"  [X] out of memory at L = {L + 1}.")
                break
            rms, mx = self._dyn_diff(t_old, sz_old, t_new, sz_new)
            history.append(('L', dt, L + 1, rms, mx))
            print(f"[{name} L ] {L} -> {L + 1} | RMS={rms:.3e}  max={mx:.3e}")
            if rms < rms_tol and mx < max_abs_tol:
                L_converged = True
                print(f"{name}: L converged at {L}")
                break
            L, t_old, sz_old = L + 1, t_new, sz_new

        self.rms_tol, self.max_abs_tol = rms_tol, max_abs_tol
        r['heom'] = {
            'dt': dt, 'L': L, 't': t_old, 'sz': sz_old,
            'rms_tol': rms_tol, 'max_abs_tol': max_abs_tol,
            'dt_converged': dt_converged, 'L_converged': L_converged,
            'history': history, 'time_seconds': time.perf_counter() - t0,
        }
        self._last_heom = (dt, L)
        print(f"{name} HEOM final: dt={dt:.4g} L={L} W={r['W']} "
              f"({r['heom']['time_seconds']:.1f} s)")
        return dt, L

    def run_dynamics(self, methods=None, rms_tol=1e-3, max_abs_tol=5e-3):
        self.rms_tol, self.max_abs_tol = rms_tol, max_abs_tol
        methods = list(self.results) if methods is None else list(methods)
        print(f"\n{'='*14} HEOM dynamics convergence (RMS tol {rms_tol:.1e}, "
              f"max tol {max_abs_tol:.1e}) {'='*14}")
        for m in methods:
            self.converge_dynamics(m, rms_tol=rms_tol, max_abs_tol=max_abs_tol)
        return {m: self.results[m]['heom'] for m in methods}

    #  OUTPUTS!!!

    def print_summary(self):
        ms = list(self.results)
        print(f"\n{'='*25} METRICS SUMMARY {'='*25}")
        print(f"{'':<12}" + "".join(f"| {METHOD_LABELS[m]:<14}" for m in ms))
        print("-" * (12 + 16 * len(ms)))
        for key, label in [('W', 'W'), ('K', 'K / N'), ('omega_lim', 'ω limit'),
                           ('N_support', 'N support'), ('l2_error', 'L2 error'),
                           ('converged', 'converged')]:
            row = []
            for m in ms:
                v = self.results[m][key]
                row.append(f"{v:.3e}" if key == 'l2_error' else str(v))
            print(f"{label:<12}" + "".join(f"| {v:<14}" for v in row))
        print("=" * (12 + 16 * len(ms)) + "\n")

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


    # Save EVERYTHING

    def save_all(self, output_dir=None, show=False):
        if output_dir is None:
            output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "convergence_outputs", self.run_name())
        os.makedirs(output_dir, exist_ok=True)

        # summary
        with open(os.path.join(output_dir, "convergence_summary.txt"), "w") as f:
            f.write("# convergence.py (PyiA4)\n")
            f.write(f"spectral_density = {self.spectral_density}\n")
            if self.tm_poles: f.write(f"tm_poles = {self.tm_poles}\n")
            for k, v in self.params.items():
                f.write(f"{k} = {v}\n")
            f.write(f"target_tol = {self.target_tol}\n")
            if hasattr(self, 'rms_tol'):
                f.write(f"rms_tol = {self.rms_tol}\n")
                f.write(f"max_abs_tol = {self.max_abs_tol}\n")
            f.write(f"reference grid = ±{self.w_ref[-1]} ({self.w_ref.size} pts)\n\n")
            for m, r in self.results.items():
                f.write(f"[{METHOD_LABELS[m]}]\n")
                for k in ('W', 'K', 'omega_lim', 'N_support', 'l2_error', 'converged'):
                    f.write(f"  {k:<10} = {r[k]}\n")
                f.write(f"  zeta       = {r['zeta']}\n")
                h = r.get('heom')
                if h:
                    f.write(f"  heom_dt    = {h['dt']}  (converged: {h['dt_converged']})\n")
                    f.write(f"  heom_L     = {h['L']}  (converged: {h['L_converged']})\n")
                    f.write(f"  heom_time  = {h['time_seconds']:.2f} s\n")
                f.write("\n")

        # per-method error history + coefficients
        arrays = {'omega_ref': self.w_ref, 'S_exact': self.S_ref}
        for m, r in self.results.items():
            hist = np.array([(K, W, np.nan if w is None else w, e)
                             for K, W, w, e in r['error_history']], dtype=float)
            np.savetxt(os.path.join(output_dir, f"{METHOD_LABELS[m]}_error_history.txt"),
                       hist, header="K_or_N  W  omega_lim  L2_error",
                       fmt=["%d", "%d", "%.6g", "%.6e"])
            arrays[f"{m}_C"] = r['C_ks']
            arrays[f"{m}_gam"] = r['gam_ks']
            arrays[f"{m}_zeta"] = r['zeta']
            arrays[f"{m}_S_fit"] = r['S_fit']
            h = r.get('heom')
            if h:
                arrays[f"{m}_t"] = h['t']
                arrays[f"{m}_sz"] = h['sz']
                np.savetxt(
                    os.path.join(output_dir, f"{METHOD_LABELS[m]}_W{r['W']}_dt{_safe(h['dt'])}"
                                             f"_L{h['L']}_dynamics.txt"),
                    np.column_stack([h['t'], h['sz']]), header="t  sigma_z", fmt="%.10e")
                np.savetxt(
                    os.path.join(output_dir, f"{METHOD_LABELS[m]}_heom_history.txt"),
                    np.array([(0 if s == 'dt' else 1, dt, L, rms, mx)
                              for s, dt, L, rms, mx in h['history']], dtype=float).reshape(-1, 5),
                    header="stage(0=dt,1=L)  dt  L  RMS  max", fmt=["%d", "%.6g", "%d", "%.6e", "%.6e"])
        np.savez_compressed(os.path.join(output_dir, "convergence_data.npz"), **arrays)

        self.plot(save_path=os.path.join(output_dir, f"tcf_error_vs_W_beta{self.params['beta']:g}.pdf"),
                  show=show)
        if any('heom' in r for r in self.results.values()):
            self.plot_dynamics(save_path=os.path.join(output_dir, "converged_plots.pdf"), show=show)
        print(f"Saved convergence outputs to {output_dir}")
        return output_dir

    # TCF L2 error vs W, styled as dynamics_sim.plot_tcf_error_vs_W
    TCF_STYLES = {
        'a4':        dict(color="#2c6fb0", ls="-",  marker="o"),
        'aaa':       dict(color="#c8612a", ls="--", marker="s"),
        'pade':      dict(color="#6a8f3a", ls="-.", marker="^"),
        'matsubara': dict(color="#7b4fa0", ls=":",  marker="D"),
    }
    TCF_LEGEND = {'a4': "iA4", 'aaa': "AAA", 'pade': "Pade", 'matsubara': "Matsubara"}

    def plot(self, save_path=None, show=True):
        """TCF L2 error vs W per method (lowest-error visit kept per W), the
        converged point ringed, target tol dotted, and β / bath labelled."""
        with plt.rc_context(self.PAPER_RC):
            fig, ax = plt.subplots(figsize=(3.4, 2.6))
            finals = []
            for m in ('a4', 'aaa', 'pade', 'matsubara'):     # dynamics_sim order
                r = self.results.get(m)
                if not r:
                    continue
                best = {}
                for _, W, _, err in r['error_history']:
                    # skip empty fits (W=0) and errors a log axis can't show
                    if W <= 0 or not np.isfinite(err) or err <= 0:
                        continue
                    best[W] = min(err, best.get(W, np.inf))
                if not best:
                    continue
                W, err = zip(*sorted(best.items()))
                label = rf"{self.TCF_LEGEND[m]}: $W={r['W']}$, ${_sci_tex(r['l2_error'])}$"
                finals.append((m, r['W'], r['l2_error']))
                ax.plot(W, err, lw=1.4, ms=4.5, label=label, **self.TCF_STYLES[m])

            # final converged answer of each method: open ring around that point
            for m, W_f, err_f in finals:
                st = self.TCF_STYLES[m]
                ax.plot(W_f, err_f, ls="none", marker=st["marker"], ms=9,
                        mfc="none", mec=st["color"], mew=1.1, zorder=5)

            tol = self.target_tol
            ax.axhline(tol, color="0.6", ls=":", lw=0.9, zorder=0)
            ax.set_yscale("log")
            ax.set_xlabel(r"$W$")
            ax.set_ylabel(r"TCF $L_2$ error")
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
            ax.xaxis.set_minor_locator(plt.NullLocator())
            ax.legend(frameon=False, loc="upper right", fontsize=7)

            # parameter label: beta + spectral-density parameters
            p = self.params
            lines = [rf"$\beta = {p['beta']:g}$"]
            if self.spectral_density == "tannor_meier":
                for p_l, Omega_l, Gamma_l in self.tm_poles:
                    lines.append(rf"$(p, \Omega, \Gamma) = ({p_l:g}, {Omega_l:g}, {Gamma_l:g})$")
            elif self.spectral_density == "exp_ohmic":
                lines.append(rf"$\eta = {p['eta']:g},\ \omega_c = {p['omega_c']:g}$")
            else:
                lines.append(rf"$\eta = {p['eta']:g},\ \gamma = {p['gamma']:g}$")
            lines.append(rf"tol $= {_sci_tex(tol)}$ (dotted)")
            ax.set_title(rf"$S_\beta$ window $|\omega| \leq {self.w_ref[-1]:.4g}$", fontsize=8)
            ax.text(0.04, 0.04, "\n".join(lines), transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=7)

            fig.tight_layout()
            if save_path:
                fig.savefig(save_path, bbox_inches="tight")
            if show:
                plt.show()
            else:
                plt.close(fig)
        return fig

    # converged-dynamics plot, styled as dynamics_sim.plot_converged_only
    PAPER_RC = {
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 9,
        "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True,
        "figure.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    }
    # colourblind-safe, also distinguishable in greyscale
    DYN_STYLES = {
        'aaa':       dict(label="AAA",       linestyle="-",              linewidth=1.4, color="#000000", zorder=2),
        'a4':        dict(label="A4",        linestyle="--",             linewidth=1.4, color="#56B4E9", zorder=3),
        'pade':      dict(label="Padé",      linestyle=(0, (3, 1, 1, 1)), linewidth=1.4, color="#CC79A7", zorder=2),
        'matsubara': dict(label="Matsubara", linestyle="-.",             linewidth=1.2, color="#0072B2", zorder=2),
    }

    def plot_dynamics(self, save_path=None, show=True):
        """Converged <σ_z>(t) of each method, same look as dynamics_sim's
        converged_plots.pdf."""
        with plt.rc_context(self.PAPER_RC):
            fig, ax = plt.subplots(figsize=(3.4, 2.6))
            for m, r in self.results.items():
                h = r.get('heom')
                if h:
                    ax.plot(h['t'], h['sz'], **self.DYN_STYLES[m])
            ax.set_xlabel(r"$t$")
            ax.set_ylabel(r"$\langle \sigma_z(t) \rangle$")
            ax.legend(frameon=False, loc="upper right", handlelength=2.5)
            fig.tight_layout()
            if save_path:
                fig.savefig(save_path, bbox_inches="tight")
            if show:
                plt.show()
            else:
                plt.close(fig)
        return fig


def main():

    conv = TCFConvergence(
        spectral_density='drude_lorentz',
        beta=10.0,
        eta=1.0,
        gamma=1.0,
        n_poles=1,
        # tm_poles=[(p, Ω, Γ)],    for spectral_density='tannor_meier'
    )
    methods = ('aaa', 'a4')#, 'pade', 'matsubara')
    target_tol        = 1e-3   
    converge_dynamics = False 
    rms_tol           = 1e-3    
    max_abs_tol       = 5e-3    
    # --------------------------------------------


    # Suppress all intermediate iteration and HEOM prints
    with contextlib.redirect_stdout(io.StringIO()):
        conv.run(methods=methods, target_tol=target_tol,
                 converge_dynamics=converge_dynamics,
                 rms_tol=rms_tol, max_abs_tol=max_abs_tol)

    # Only print the final summary table
    conv.print_summary()
    # conv.save_all(show=False)


if __name__ == '__main__':
    main()
