__title__ = 'BCF_convergence'
__author__ = 'K. G. Near'
__maintainer__ = 'A. C. Hunt'

DEBUG=False # debug flag for plotting during convergence
import os,io,contextlib,warnings,logging,re
# Suppress harmless fontTools timestamp warnings during PDF rendering
warnings.filterwarnings("ignore", message=".*timestamp seems very low.*")
logging.getLogger('fontTools').setLevel(logging.ERROR)
import numpy as np
from scipy.integrate import quad_vec
import matplotlib.pyplot as plt

from PyiA4 import iA4Decomposition         
from Bose_BCF import BoseBCF               
from Fermi_BCF import FermiBCF               
from utils.wAAA import WeightedAAA         
from utils.Pade import padeNoN, padeNm1oN
from utils.VarPro4AAA import RealRationalVarPro


METHOD_LABELS = {
    ('Bose', 'aaa'):       'Boson Xu et al. AAA',
    ('Bose', 'vpaaa'):     'AAA + variable projection',
    ('Bose', 'ia4'):       'Boson iA4',
    ('Bose', 'unweighted_ia4'):       'Bosonic unweighted iA4',
    ('Bose', 'pade'):      'Boson Padé',
    ('Bose', 'weighted_aaa'):      'NOT IMPLEMENTED',
    ('Bose', 'matsubara'): 'Boson Matsubara',
    
    ('Fermi', 'aaa'):      'Fermi (-) Dan et al. AAA',
    ('Fermi', 'weighted_aaa'):      'Fermi (-) Dan et al. weighted AAA',
    ('Fermi', 'vpaaa'):      'Fermi (-) fs AAA + VP',
    ('Fermi', 'ia4'):      'Fermi (-) iA4',
    ('Fermi', 'unweighted_ia4'):      'Fermi (-) unweighted iA4',
    ('Fermi', 'pade'):     'NOT IMPLEMENTED',
    ('Fermi', 'matsubara'):'Fermi Matsubara',
}
#replace spaces with underscores etc for the filenames - pet peeve of mine
METHOD_LABELS_underscored = {k: re.sub(r"_Bounds|_+$","",re.sub( r"[^a-zA-Z0-9_]","",v.replace(" ", "_").replace("-", "mnus"),),)for k, v in METHOD_LABELS.items()}


## Util functions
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

 
class TCFConvergence:
    def __init__(self, auto_gridspec=1,**kwargs):
        """ Convergence script for numerical and analytical BCF fitting.
        """
        
        ## Defaults
        default_params = {
            'beta': 1.0,
            'mu': 0,
            'distribution': 'Bose',
            'Jw_pos_residues': [1/2],
            'Jw_pos_poles':[1.j],
            'pade_variant': 'NoN',  # 'NoN' or 'Nm1oN'
            'omega_lim': 50.0,      # w_lim: window for the fits (AAA/iA4 support) and the error integrals
            'd_omega_lim': None,    # grid spacing for AAA support grid [initialized below using beta]
            'N_omega_lim_max':1e7,  # max number of grid points for AAA support window
            'N_omega_lim_min':200,  # min number of grid points for AAA support window
            'd_omega_ref': None,    # grid spacing for error integral grid
            'N_omega_ref_max':1e7,  # max number of grid points for error integral grid
            'N_omega_ref_min':500,  # min number of grid points for error integral grid
            'A4quiet': True,        # switch for printing out the iA4 debug information
            'quiet': True,          # switch for printing out convergence information       
        }

        ## Update the params with the explicit inputs and calculate the d_omega default
        self.params=default_params
        self.params.update(kwargs) #add the inputs
        # grid spacing defaults use the (possibly user supplied) beta
        if self.params['d_omega_lim'] is None:
            self.params['d_omega_lim'] = (2.0 * np.pi / self.params['beta']) / 10.0
        if self.params['d_omega_ref'] is None:
            self.params['d_omega_ref'] = (2.0 * np.pi / self.params['beta']) / 30.0
        
        # check that mu=0 for Bose baths; not implemented otherwise
        dist=self.params['distribution']
        if dist=='Bose' and not np.isclose(self.params['mu'],0):
            raise NotImplementedError("Bosonic baths are only implemented for the Cannonical distribution; set mu=0 please")
        if dist not in ['Bose','Fermi']: 
            raise ValueError(f"Unsupported distribution {dist!r}; choose 'Bose' or 'Fermi'")

        # build the bath 
        self._build_bath(dist)
        
        ## Change the grid resolution automatically if specified 
        # OVERWRITES INPUTS
        if auto_gridspec:
            grid_specs = self.automatic_gridspec()  
            self.params.update(grid_specs) 


        ## Looping convergence controls
        self.loop = {
            'aaa':       dict(K0=1, DK=1, K_MAX=60),
            'vpaaa':       dict(K0=1, DK=1, K_MAX=60),
            'ia4':       dict(K0=1, DK=1, K_MAX=60),
            'unweighted_ia4':       dict(K0=1, DK=1, K_MAX=60),
            'weighted_aaa':       dict(K0=1, DK=1, K_MAX=60),
            'pade':      dict(K0=1, DK=1, K_MAX=60),
            'matsubara': dict(K0=1, DK=1, K_MAX=200),
            'MAX_ITER': 80,}
        
        # generate the reference grid for comparison of results
        self.w_ref = self._make_ref_grid()
        self.S_ref = np.real(self.exact_Sbeta(self.w_ref))
      
        print(f"\n[Reference] exact S_β(ω) on ω ∈ ±{self.w_ref[-1]:.3g} "
                f"({self.w_ref.size} pts, Δω={self.w_ref[1]-self.w_ref[0]:.4g})")

        # setup the results array for collecting
        self.results={}


    def _build_bath(self, distribution='Bose'):
        BCF = {'Bose': BoseBCF, 'Fermi': FermiBCF}
        if distribution not in BCF:
            raise ValueError(f"Unsupported distribution {distribution!r}; choose 'Bose' or 'Fermi'")
        self.bcf = BCF[distribution](beta=self.params['beta'], mu=self.params['mu'])
        self.bcf.set_Jw(self.params['Jw_pos_poles'], self.params['Jw_pos_residues'])
        # np.asarray(w) handles scalars, lists, tuples, and ndarrays safely
        if distribution == 'Bose':
            self.exact_Cw = lambda w: self.bcf.exact_Cw(np.asarray(w))
        else: #direct to all of the C-'s
            self.exact_Cw = lambda w: self.bcf.exact_Cw(np.asarray(w), branch='-')
        # make the scaled Sbeta (or Sbeta- for the Fermions)
        self.exact_Sbeta = lambda w: np.real(self.exact_Cw(w) * 2.0 * np.pi)


    @staticmethod
    def Sw_fitted(C_ks, gam_ks, w, zeta=0.0):
        """S(w) = 2pi*Cw from the BCF modules."""
        # reconstruct the fitted S_beta from the decompositions
        C_ks = np.asarray(C_ks, dtype=complex)
        gam_ks = np.asarray(gam_ks, dtype=complex)
        w = np.asarray(w, dtype=float)
        S = np.sum(C_ks[:, None] / (gam_ks[:, None] - 1j * w[None, :]), axis=0)
        S += np.sum(np.conj(C_ks)[:, None] / (np.conj(gam_ks)[:, None] + 1j * w[None, :]), axis=0)
        S += np.real(zeta)
        return np.real(S)

    def _n_support(self, omega_lim):
        """ Get the (odd) number of support points for w in [-w_lim,w_lim]"""
        N_support = int(2*omega_lim/self.params['d_omega_lim'])
        N_support = max(N_support,self.params['N_omega_lim_min'])
        N_support = min(N_support,self.params['N_omega_lim_max'])
        return int(N_support) if N_support % 2 == 1 else N_support + 1

    # BCF DECOMPOSITION HEADERS

    def fit_aaa(self, K, omega_lim):
        """ BOSONS: AAA fitting of FT-BCf, a la Xu etal. 
            FERMIONS: AAA fitting of Fermi function, a la Dan etal"""
        N = self._n_support(omega_lim)
        dist=self.params['distribution']
        w = np.linspace(-omega_lim, omega_lim, N)
        if dist=='Bose':
            r = WeightedAAA(w, self.bcf.exact_Cw(w)*2*np.pi, rtol=0, mmax=K, weights=None)
            z, xi = r.poles(), r.residues()
            zeta = np.real(np.sum(r.w_bary * r.f_supp) / np.sum(r.w_bary))  # r(infty)

            keep = (np.imag(z) < -1e-10) & (np.abs(xi) > 1e-10) \
                & np.isfinite(z) & np.isfinite(xi) # I added this cuz there is no Froissart doublets cleanup on our AAA :)
            gam = 1j * z[keep]
            C = -1j * xi[keep]
            keep = (np.real(gam) > 1e-8) & (np.abs(C) > 1e-10)
            gam, C = gam[keep], C[keep]
            # conjugate partners (for HEOM propagation)
            gam_ks = np.concatenate([gam, np.conj(gam)])
            C_ks = np.concatenate([C, np.zeros_like(C)])
            Fermi_Dict=None
            W=len(C_ks)

        elif dist=='Fermi':
            Fermi_Dict = self.bcf.compute_aaa_bcf_dan2023(K,w_max=omega_lim,n_pts=N)
            (C_ks, gam_ks, zeta) = Fermi_Dict['-'] #the Cks and gamks to be converged are the - branch
            W=2*len(C_ks)
                         
        else:
            raise ValueError(f"Unsupported distribution {dist!r}; choose 'Bose' or 'Fermi'")

        return C_ks, gam_ks, zeta, W, N, Fermi_Dict

    def fit_vpaaa(self, K, omega_lim):
        """ BOSONS: AAA fitting of FT-BCf, IMPROVED. 
            FERMIONS: Not implemented"""
        N = self._n_support(omega_lim)
        dist = self.params['distribution']
        w = np.linspace(-omega_lim, omega_lim, N)
        if dist == 'Bose':
            F = np.real(self.bcf.exact_Cw(w) * 2 * np.pi)
            r = WeightedAAA(w, F, rtol=0, mmax=K, weights=None)
            z, xi = r.poles(), r.residues()
            keep = (np.imag(z) < -1e-10) & (np.abs(xi) > 1e-10) \
                & np.isfinite(z) & np.isfinite(xi)  # Froissart doublets cleanup

            varpro = RealRationalVarPro(w, F)
            sigma, omega, k, residual = varpro.fit(z[keep], xi[keep])

            zeta = float(k[0])
            u, v = k[1::2], k[2::2]
            gam = omega + 1j * sigma
            C = 0.5 * (v - 1j * u)

            keep = (np.real(gam) > 1e-8) & (np.abs(C) > 1e-10)
            gam, C = gam[keep], C[keep]
            # conjugate partners (for HEOM propagation)
            gam_ks = np.concatenate([gam, np.conj(gam)])
            C_ks = np.concatenate([C, np.zeros_like(C)])
            Fermi_Dict = None
            W = len(C_ks)

        elif dist == 'Fermi':
            Fermi_Dict = self.bcf.compute_iaaa_bcf_dan2023(K,w)
            (C_ks, gam_ks, zeta) = Fermi_Dict['-'] #the Cks and gamks to be converged are the - branch
            W=2*len(C_ks)
                             


        else:
            raise ValueError(f"Unsupported distribution {dist!r}; choose 'Bose' or 'Fermi'")

        return C_ks, gam_ks, zeta, W, N, Fermi_Dict


    def fit_weighted_aaa(self, K, omega_lim):
            """ BOSONS: NotImplemented (makes no sense)
                FERMIONS: Weighted AAA fitting of Fermi function, a la Dan etal"""
            N = self._n_support(omega_lim)
            dist=self.params['distribution']
            if dist=='Bose':
                raise NotImplementedError (f"{self.method!r} only implemented for Fermions")
    
            elif dist=='Fermi':
                Fermi_Dict = self.bcf.compute_aaa_bcf_dan2023(K,w_max=omega_lim,n_pts=N,weight_AAA_fit=True)
                (C_ks, gam_ks, zeta) = Fermi_Dict['-'] #the Cks and gamks to be converged are the - branch
                W=2*len(C_ks)
                             
            else:
                raise ValueError(f"Unsupported distribution {dist!r}; choose 'Bose' or 'Fermi'")
    
            return C_ks, gam_ks, zeta, W, N, Fermi_Dict

    def fit_ia4(self, N, omega_lim, weight_fit=True):
        """ ia4 fitting of BCF with N poles, implemented for both Bosons and Fermions"""
        p = self.params
        dist = p['distribution']
        N_sup = self._n_support(omega_lim)

        # Compute iA4 decomposition ONCE
        a4 = iA4Decomposition(beta=p['beta'], mu=p['mu'], 
            J_func=self.bcf.J, N=N,w_max=omega_lim, 
            N_support=N_sup if dist=='Fermi' else N_sup // 2 + 1,distribution=dist,quiet=p['A4quiet'],weight_fit=weight_fit)
        eta_n, k_n = a4.compute(doplot=False)

        if dist == 'Bose':
            self.bcf.set_Rg_lorentzian_form(eta_n, k_n)
            C_ks, gam_ks, zeta = self.bcf.compute_bcf()
            Fermi_Dict = None
            W=len(C_ks)
        elif dist == 'Fermi':
            self.bcf.set_F_lorentzian_form(eta_n, k_n)
            Fermi_Dict = self.bcf.compute_bcf()
            C_ks, gam_ks, zeta = Fermi_Dict['-']
            W=2*len(C_ks)
        else:
            raise ValueError(f"Unsupported distribution {dist!r}; choose 'Bose' or 'Fermi'")

        return C_ks, gam_ks, zeta, W, N_sup, Fermi_Dict

    def fit_unweighted_ia4(self, N, omega_lim):
            """ ia4 fitting of BCF, implemented for both Bosons and Fermions
            with the Weight function set to 1"""
            return self.fit_ia4(N, omega_lim, weight_fit=False)

    def fit_pade(self, N_pade, omega_lim=None):
        """ Pade fitting of BCF, implemented for only Bosons"""
        if self.params['distribution']!='Bose':
                    raise NotImplementedError (f"{self.method!r} only implemented for Bosons")
        variant = self.params['pade_variant']
        pade = padeNm1oN if variant == 'Nm1oN' else padeNoN
        eta_n, k_n = pade(N_pade, beta=self.params['beta'])
        self.bcf.set_Rg_lorentzian_form(eta_n, k_n)
        C_ks, gam_ks, zeta = self.bcf.compute_bcf()
        keep = np.abs(C_ks) > 1e-15
        return C_ks[keep], gam_ks[keep], zeta, int(keep.sum()), None, None

    def fit_matsubara(self, N_mats, omega_lim=None):
        """ matsubara fitting of BCF, implemented for both Bosons and Fermions"""
        if self.params['distribution']=='Bose':
            C_ks, gam_ks, zeta = self.bcf.compute_mats_infin_bcf(N_mats)
            Fermi_Dict=None
            W=len(C_ks)
        elif self.params['distribution']=='Fermi':
            Fermi_Dict = self.bcf.compute_mats_infin_bcf(N_mats)
            (C_ks, gam_ks, zeta) = Fermi_Dict['-'] #the Cks and gamks to be converged are the - branch
            W=2*len(C_ks)
                    
        return C_ks, gam_ks, zeta, W, None, Fermi_Dict

    # CONVERGENCE LOOPS
    def _make_ref_grid(self):
        """"Make the reference grid on which scoring will be done"""
        N_pts = int(2*self.params['omega_lim']/self.params['d_omega_ref'])
        N_pts = max(N_pts,self.params['N_omega_ref_min'])
        N_pts = min(N_pts,self.params['N_omega_ref_max'])
        return np.linspace(-self.params['omega_lim'], self.params['omega_lim'], int(N_pts))

    # Scoring helpers!
    def _scorer(self, w_ref, S_ref):
        """ Error integrals over [-w_lim, w_lim] by adaptive Gauss-Kronrod quadrature (quad_vec).
        Breakpoints are put at each sharp feature (centre x, width h) at x, x+-h, x+-10h: the
        Bose/Fermi step at mu (h=1/beta), the J(w) poles and the fitted poles. Without the +-h
        points an interval ending at a narrow step can falsely 'converge' with all its nodes on the
        flat side. w_ref is only used for the sanity check and for the stored/plotted S_fit."""
        L = self.params['omega_lim']

        def features(centres, widths):
            return [x + s*h for x, h in zip(np.real(centres), np.abs(widths)) for s in (0, -1, 1, -10, 10)]
        base_pts = features([self.params['mu'], *np.real(self.bcf.Jw_pol_pos)],
                            [1/self.params['beta'], *np.imag(self.bcf.Jw_pol_pos)])

        def integrate(f, peaks, epsabs=0.0):
            pts = sorted({float(x) for x in [*base_pts, *peaks] if -L < x < L})
            return quad_vec(lambda w: f(np.atleast_1d(w))[0], -L, L, points=pts,
                            epsrel=1e-8, epsabs=epsabs, limit=10000)[0]

        # S functions are carried around as (callable, peak positions)
        exact = (lambda w: self.exact_Sbeta(w), [])
        norm = max(integrate(lambda w: exact[0](w)**2, []), 1e-14)
        amp = np.max(np.abs(S_ref)) * 1000.0 + 1.0

        def score(fit_out):
            """ Scores either FT Bose BCF or FT Fermi (-) BCF against exact"""
            C, gam, zeta = fit_out[:3]
            S = self.Sw_fitted(C, gam, w_ref, zeta)
            ok = np.all(np.isfinite(S)) and np.max(np.abs(S)) < amp
            if DEBUG:
                plt.title(f'K={len(gam)}')
                plt.plot(w_ref, S_ref, 'k--', label='Exact')
                plt.plot(w_ref, S, 'r-', label='Fit')
                plt.legend(); plt.pause(1);plt.clf()
            # S(w) peaks at w = Im(gam) with width Re(gam) for each exponential
            S_fn = (lambda w: self.Sw_fitted(C, gam, w, zeta), features(np.imag(gam), np.real(gam)))
            return S, ok, S_fn

        def diff(A, B):
            """ Relative L2 difference between two (callable, peaks) S functions"""
            (fA, pA), (fB, pB) = A, B
            # absolute tolerance far below any useful convergence tolerance
            return integrate(lambda w: (fA(w) - fB(w))**2, pA + pB, epsabs=1e-12*norm) / norm

        return score, diff, exact

    def _loop(self, method, fit_fn, w_ref, S_ref, tol):
        """ Add poles (K += DK) at fixed w_lim until the error to the exact S(w) is below tol.
        Methods without a fitting grid (Pade, Matsubara) ignore omega_lim and return N=None."""

        name = METHOD_LABELS[(self.params['distribution'],method)]
        ctl = self.loop[method]
        DK, K_MAX = ctl['DK'], ctl['K_MAX']
        omega_lim = self.params['omega_lim']
        score, diff, exact = self._scorer(w_ref, S_ref)

        def fit(K):
            out = fit_fn(K, omega_lim)
            S, ok, S_fn = score(out)
            return dict(C=out[0], gam=out[1], zeta=out[2], W=out[3], N=out[4], K=K,
                        omega_lim=omega_lim if out[4] is not None else None,
                        S=S, S_fn=S_fn, ok=ok, Fermi_Dict=out[5])

        ### Do the first starting fit, initialized as the current ('curr') one
        cur = fit(ctl['K0'])
        cur['err'] = diff(cur['S_fn'], exact) if cur['ok'] else np.inf
        best = dict(cur)
        history = []
        converged = False
        w_str = lambda r: "" if r['omega_lim'] is None else f" ω={r['omega_lim']:.1f}"

        print(f"\n--- {name}: K convergence{w_str(cur)} ---")
        for it in range(self.loop['MAX_ITER']):

            ### Fit for the next value of K
            nxt = fit(cur['K'] + DK) if cur['K'] + DK <= K_MAX else None
            if nxt is not None and not nxt['ok']:
                nxt = None

            ### Error calculations
            # error change between fits when K+=DK
            dK = diff(cur['S_fn'], nxt['S_fn']) if nxt else 0.0
            # error between the current fit and the exact function
            err = diff(cur['S_fn'], exact)

            ## add the results to the history
            history.append((cur['K'], cur['W'], cur['omega_lim'], err))
            print(f"[{name:<4} #{it+1:02d}] K={cur['K']}{w_str(cur)} "
                  f"W={cur['W']} | δK={dK:.3e}  δexact={err:.3e}")
            # store the best fit so far
            if cur['ok'] and err < best['err']:
                best = dict(cur, err=err)

            ### Exit if the error is below tolerance
            if err < tol:
                converged = True
                print(f"{name} converged: W={cur['W']} K={cur['K']}{w_str(cur)}")
                break

            ### Add on another pole
            if nxt is not None:
                cur = nxt
            else:
                break  # Reached K_max or nxt was invalid -> stop looping
        else:
            print(f"  [!] {name}: max iterations ({self.loop['MAX_ITER']}) reached.")

        return self._finish(method, best, history, converged)

    def _finish(self, method, best, history, converged):
        dist = self.params['distribution']
        if dist =='Bose':    
            res = {
                'method': method,
                'C_ks': best['C'], 'gam_ks': best['gam'], 'zeta': best['zeta'],
                'W': best['W'], 'K': best['K'],
                'omega_lim': best['omega_lim'], 'N_support': best['N'],
                'l2_error': best['err'], 'S_fit': best['S'],
                'converged': converged, 'error_history': history,}
        if dist =='Fermi': 
            C_ks_plus,gam_ks_plus,zeta_plus=best['Fermi_Dict']['+']
            C_ks_mnus,gam_ks_mnus,zeta_mnus=best['Fermi_Dict']['-']
            res = {
                'method': method,
                'C_ks_plus': C_ks_plus, 'gam_ks_plus':gam_ks_plus, 'zeta_plus': zeta_plus,
                'C_ks_mnus': C_ks_mnus, 'gam_ks_mnus':gam_ks_mnus, 'zeta_mnus': zeta_mnus,
                'W': best['W'], 'K': best['K'],
                'omega_lim': best['omega_lim'], 'N_support': best['N'],
                'l2_error': best['err'], 'S_fit': best['S'],
                'converged': converged, 'error_history': history,}
        tag = "" if converged else "  (best found, NOT converged)"
        print(f"{METHOD_LABELS[(self.params['distribution'],method)]} final: W={res['W']} K/N={res['K']} "
              f"L2={res['l2_error']:.4e}{tag}")
        return res

    # The actual drivers for the BCF calc.
    def run_multiple(self, methods=['ia4','aaa'], target_tol=1e-3):
        for method in methods:
            self.results[method] = self.run(method, target_tol=target_tol)[method]
        return self.results

    def run(self, method='ia4', target_tol=1e-3):
            self.method=method
            self.target_tol = target_tol
            print(f"\n{'='*16} TCF L2 {METHOD_LABELS[(self.params['distribution'],method)]} convergence (target {target_tol:.1e}) {'='*16}")
 
            # dictionary for which fit function to use
            DISPATCH = {
            'aaa':            self.fit_aaa,
            'vpaaa':          self.fit_vpaaa,
            'ia4':            self.fit_ia4,
            'unweighted_ia4': self.fit_unweighted_ia4,
            'weighted_aaa':   self.fit_weighted_aaa,
            'pade':           self.fit_pade,
            'matsubara':      self.fit_matsubara,}
            if method not in DISPATCH:
                raise ValueError(f"Unknown method {method!r}; choose from {list(DISPATCH)}")
            self.fit_fn = DISPATCH[method]
            with _quiet(self.params['quiet']):
                self.results[method] = self._loop(method, self.fit_fn, self.w_ref, self.S_ref, target_tol)
            return self.results

    
    ## Outputs
    # Print results to terminal
    def print_summary(self):
        ms = list(self.results)
        print(f"\n{'='*25} METRICS SUMMARY {'='*25}")
        print(f"{'':<12}" + "".join(f"| {METHOD_LABELS[(self.params['distribution'],m)]:<14}" for m in ms))
        print("-" * (12 + 16 * len(ms)))
        for key, label in [('W', 'W'), ('K', 'K / N'), ('omega_lim', 'ω limit'),
                           ('N_support', 'N support'), ('l2_error', 'L2 error'),
                           ('converged', 'converged')]:
            row = []
            for m in ms:
                v = self.results[m][key]
                if v is None:
                    row.append("N/A")  # or "None" / "-"
                elif key in ('l2_error', 'omega_lim'):
                    row.append(f"{v:.3e}")
                else:
                    row.append(v)
            print(f"{label:<12}" + "".join(f"| {v:<14}" for v in row))
        print("=" * (12 + 16 * len(ms)) + "\n")


    # Saving
    def save_all(self, output_dir=None, show=False):
        if output_dir is None:
            output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "convergence_outputs")
        os.makedirs(output_dir, exist_ok=True)
        dist=self.params['distribution']

        # summary
        dist = self.params.get('distribution', 'Bose').capitalize()

        # Summary text export
        with open(os.path.join(output_dir, "convergence_summary.txt"), "w") as f:
            f.write("# convergence.py (PyiA4)\n")
            for k, v in self.params.items():
                f.write(f"{k} = {v}\n")
            f.write(f"target_tol = {self.target_tol}\n")
            f.write(f"reference grid = ±{self.w_ref[-1]} ({self.w_ref.size} pts)\n\n")

            for m, r in self.results.items():
                f.write(f"[{METHOD_LABELS[(self.params['distribution'],m)]}]\n")
                for k in ('W', 'K', 'omega_lim', 'N_support', 'l2_error', 'converged'):
                    f.write(f"  {k:<10} = {r[k]}\n")

                if dist == 'Fermi':
                    f.write(f"  zeta (+)   = {r['zeta_plus']}\n")
                    f.write(f"  zeta (-)   = {r['zeta_mnus']}\n\n")
                else:
                    f.write(f"  zeta       = {r['zeta']}\n\n")

        # Per-method error history + coefficients export
        arrays = {'omega_ref': self.w_ref, 'S_exact': self.S_ref}
        for m, r in self.results.items():
            hist = np.array([(K, W, np.nan if w is None else w, e)
                            for K, W, w, e in r['error_history']], dtype=float)
            np.savetxt(os.path.join(output_dir, f"{METHOD_LABELS_underscored[(self.params['distribution'],m)]}_error_history.txt"),
                       hist, header="K_or_N  W  omega_lim  L2_error",
                       fmt=["%d", "%d", "%.6g", "%.6e"])

            if dist == 'Fermi':
                arrays[f"{m}_C_plus"] = r['C_ks_plus']
                arrays[f"{m}_gam_plus"] = r['gam_ks_plus']
                arrays[f"{m}_zeta_plus"] = r['zeta_plus']

                arrays[f"{m}_C_mnus"] = r['C_ks_mnus']
                arrays[f"{m}_gam_mnus"] = r['gam_ks_mnus']
                arrays[f"{m}_zeta_mnus"] = r['zeta_mnus']
            else:
                arrays[f"{m}_C"] = r['C_ks']
                arrays[f"{m}_gam"] = r['gam_ks']
                arrays[f"{m}_zeta"] = r['zeta']

            arrays[f"{m}_S_fit"] = r['S_fit']

        np.savez_compressed(os.path.join(output_dir, "convergence_data.npz"), **arrays)

        # self.plot(save_path=os.path.join(output_dir, f"tcf_error_vs_W_beta{self.params['beta']:g}.pdf"),
        #           show=show)
   
        print(f"Saved convergence outputs to {output_dir}")
        return output_dir

    ### Plotting 
    # Linestyles
    TCF_STYLES = {
        'unweighted_ia4':        dict(color="#b0a72c", ls="-",  marker="."),
        'weighted_aaa':        dict(color="#542cb0", ls="-",  marker="x"),
        'ia4':        dict(color="#2c6fb0", ls="-",  marker="o"),
        'aaa':       dict(color="#c8612a", ls="--", marker="s"),
        'vpaaa':       dict(color="#2ac8ae", ls=":", marker="p"),
        'pade':      dict(color="#6a8f3a", ls="-.", marker="^"),
        'matsubara': dict(color="#7b4fa0", ls=":",  marker="D"),}
    # Font sizes etc
    PAPER_RC = {
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 7,
        "axes.labelsize": 9, 
        "axes.titlesize": 8,
        "legend.fontsize": 6.5,     # Reduced legend font size (down from 8)
        "xtick.labelsize": 8, 
        "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
        "xtick.direction": "in", 
        "ytick.direction": "in",
        "xtick.top": True, 
        "ytick.right": True,
        "xtick.minor.visible": True, 
        "ytick.minor.visible": True,
        "figure.figsize": (3.4, 2.6), # Increased default figure dimensions (inches)
        "figure.dpi": 300,
        "pdf.fonttype": 42, 
        "ps.fonttype": 42, 
        "svg.fonttype": "none",}

    def plot_convergence(self, save_path=None, show=True):
        """TCF L2 error vs W per method (lowest-error visit kept per W), the
        converged point ringed, target tol dotted, and β / bath labelled."""
        with plt.rc_context(self.PAPER_RC):
            fig, ax = plt.subplots()
            finals = []
            for m in ('ia4','unweighted_ia4', 'aaa','vpaaa','weighted_aaa', 'pade', 'matsubara'):     # dynamics_sim order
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
                label = rf"{METHOD_LABELS[(self.params['distribution'],m)]}: $W={r['W']}$, ${_sci_tex(r['l2_error'])}$"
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
            ax.legend(frameon=False, loc="upper right")

            # parameter label: beta + spectral-density parameters
            p = self.params
            lines = [rf"$\beta = {p['beta']:g}$"]
            
            lines.append(rf"tol $= {_sci_tex(tol)}$ (dotted)")
            ax.set_title(rf"$S(\omega)$ window $|\omega| \leq {self.w_ref[-1]:.4g}$")
            ax.text(0.04, 0.04, "\n".join(lines), transform=ax.transAxes,
                    ha="left", va="bottom")

            fig.tight_layout()
            if save_path:
                fig.savefig(save_path, bbox_inches="tight")
            if show:
                plt.show()
            else:
                plt.close(fig)
        return fig
    
    def plot_Sbeta_fits(self, save_path=None, show=True):
        """Plot and compare converged fitted S_beta(w) against exact reference."""
        fig, ax = plt.subplots(figsize=(4.5, 3.2), dpi=300)
        
        # Plot exact benchmark
        ax.plot(self.w_ref, self.S_ref, '--',color='k',  label='Exact', zorder=10)

        # Plot fitted result for each executed method
        for m, r in self.results.items():
            lbl = METHOD_LABELS[(self.params['distribution'], m)]
            ax.plot(self.w_ref, r['S_fit'], label=f"{lbl} (W={r['W']})", 
                     alpha=0.85,)

        ax.set_xlabel(r"$\omega$")
        ax.set_ylabel(r"$S_\beta(\omega)$")
        ax.set_title(rf"Fitted $S_\beta(\omega)$ Comparison ($\beta={self.params['beta']:g}$)")
        ax.legend(frameon=False, fontsize=6.5)
        fig.tight_layout()

        if save_path:
            fig.savefig(save_path, bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close(fig)
        return fig

    
    def automatic_gridspec(self, 
                           spectral_decay_tol=1e-2,
                           omega_lim_scale=1, 
                           d_omega_lim_scale=0.3, 
                           d_omega_ref_scale=0.1):
        """Calculates grid parameters.
        uses dw_scale ~ min(w_1,p_1) with w_n=2pi/beta and p_1 the slowest pole of Jw
        uses w_lim_scale defined by: i) peak positions and widths, ii) long term decay of J(w), 
        and iii) Thermal decay of the Bose/Fermi function

        Have tried to do the w_lim scale using integration of the function (out to a given percentage)
        but was numerically horrible and also slow.
        """
        
        p_params = self.params
        beta, mu = float(p_params['beta']), float(p_params.get('mu', 0.0))
        
        # Natural log of the target spectral decay tolerance
        L = -np.log(spectral_decay_tol)

        ### Calculate the w_lim_scale
        ## Sharp spectral peaks in Jw [we add 5x the widths to the pole locations]
        w_spec = np.max(np.abs(self.bcf.Jw_pol_pos.real) + 5.0   * np.abs(self.bcf.Jw_pol_pos.imag))
        ## J(w) decay over large w
        # calculate decay exponent p (p=1: Drude 1/w, p=2: 1/w^2, p=3: Brownian 1/w^3)
        p = 1
        for m in range(8):
            M_m = np.sum(self.bcf.Jw_res * (self.bcf.Jw_pol**m))
            norm_scale = np.sum(np.abs(self.bcf.Jw_res) * (np.abs(self.bcf.Jw_pol)**m))
            if norm_scale > 0 and (abs(M_m) / norm_scale) > 1e-4: # Dimensionless ratio: independent of energy units
                p = m + 1
                break
        w_decay = w_spec * np.exp(L / p) # bath tail truncation limit
        ## Thermal decay in BCF scale [How quick does the Fermi/Bose fxn become uninteresting]
        w_thermal = abs(mu) + L / beta # e^{-beta(w-mu)} <= spectral_decay_tol
        ## take the largest of the 3
        w_phys_base = max(w_spec, w_thermal, w_decay)
        ### Calculate the min dw to resolve features
        dw_phys_base = min(np.min(np.abs(self.bcf.Jw_pol_pos.imag)), np.pi / beta)

        return {
            'omega_lim': w_phys_base * omega_lim_scale,
            'd_omega_lim': dw_phys_base * d_omega_lim_scale,
            'd_omega_ref': dw_phys_base * d_omega_ref_scale,
        }
   
def main():
    """ Test scripy for iA4 vs AAA-based methods of Xu etal and Dan etal"""
    ## general params
    beta=100
    distribution=['Fermi','Bose'][0]
    mu=0
    methods = ['unweighted_ia4','ia4','aaa','pade']
    methods = ['ia4','aaa','vpaaa']
    # methods = ['vpaaa','aaa']
    target_tol        = 1e-6

    ## setup the J(w) for each distribution (they have different symetries)
    if distribution=='Fermi':
        if 1:# normal Lorentzian
            Gamma = 2.0  
            W = 2.0      
            mu_0 = mu
            Jw_pos_poles = [mu_0 + 1.j * W]
            Jw_pos_residues = [-0.5j * Gamma * W]
        else: #do the semicircular Jw
            ## need to manually insert the w_lim as it goes a bit bonkers
            import baryrat  
            W, Gamma, mu = 2.0, 1.0, 0.0
            w = np.linspace(-3 * W, 3 * W, 4000)
            J_w = np.where(np.abs(w - mu) <= W, (2 * Gamma / (np.pi * W**2)) * np.sqrt(np.maximum(0, W**2 - (w - mu)**2)), 0.0)
            # AAA fit across the full domain
            fit = baryrat.aaa(w, J_w, tol=target_tol)
            if 1:
                plt.plot(w, J_w, 'k-', w, fit(w).real, 'r--')
                plt.legend(['Exact $J(\\omega)$', 'AAA Fit'])
                plt.show()
            poles, residues = fit.polres()
            # 3. Filter upper half-plane poles (Im[z] > 0)
            upper = np.imag(poles) > 0
            Jw_pos_poles = np.array(poles[upper])
            Jw_pos_residues = np.array(residues[upper])
    elif distribution == 'Bose':
        if 1: #debye
            Jw_pos_poles = [1.j]
            Jw_pos_residues = [1/2]
        else:
            import baryrat  
            W, Gamma = 2.0, 1.0
            w = np.linspace(-3 * W, 3 * W, 4000)
            J_w = np.where(
                np.abs(w) <= W,
                (2 * Gamma / (np.pi * W**2)) * w * np.sqrt(np.maximum(0, W**2 - w**2)),
                0.0,
            )
            # AAA fit across the full domain
            fit = baryrat.aaa(w, J_w, tol=target_tol)
            if 1:
                plt.plot(w, J_w, 'k-', w, fit(w).real, 'r--')
                plt.legend(['Exact $J(\\omega)$', 'AAA Fit'])
                plt.show()
            poles, residues = fit.polres()
            # 3. Filter lower half-plane poles (Im[z] < 0) so gam = 1j * z has Re[gam] > 0
            upper = np.imag(poles) > 0
            Jw_pos_poles = np.array(poles[upper])
            Jw_pos_residues = np.array(residues[upper])

    # setup object for convergence
    conv = TCFConvergence(beta=beta,mu=mu,
                        Jw_pos_residues=Jw_pos_residues,
                        Jw_pos_poles=Jw_pos_poles,
                        distribution=distribution,
                        quiet=0)
    # go time
    conv.run_multiple(methods=methods, target_tol=target_tol)

    # print the final summary table
    conv.print_summary()
    # save all of the results
    conv.plot_convergence(show=True,save_path='out.png')
    conv.plot_Sbeta_fits(save_path=None, show=True)
    # conv.save_all()


if __name__ == '__main__':
    main()
