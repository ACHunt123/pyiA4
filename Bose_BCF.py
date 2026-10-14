import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from PyA4 import A4Decomposition
import numpy as np
import matplotlib.pyplot as plt

class BoseBCF:
    """
    Bath correlation function (BCF) constructed from a pole-residue
    representation of the spectral density, and radius of Gyrations

    Assumes simple poles, and that J(w) and Rg(w) also do not share any poles
    """

    def __init__(self, beta):
        self.beta = beta
        self.Jw_pol = None 
        self.Rg_pol = None

    # --------------------------------------------------
    # Input
    # --------------------------------------------------
    def set_Jw(self, pos_poles, pos_residues):
        """
        Define the pole-residue representation of the spectral density J(ω).

        We use the convention of defining the spectral density as

            J(ω) = (π / 2) ∑_α (c_α² / ω_α)[ δ(ω − ω_α) + δ(ω + ω_α) ],

        where c_α are the system-bath coupling constants and ω_α are the
        bath mode frequencies.

        Parameters
        ----------
        pos_poles : array_like of complex
            Poles with positive imaginary part. Their complex conjugates are added
            automatically.
        pos_residues : array_like of complex
            Residues corresponding to `pos_poles`. Conjugate residues are added
            automatically.
        """
        self.Jw_pol_pos = np.asarray(pos_poles)
        self.Jw_pol_neg = np.conj(self.Jw_pol_pos)
        self.Jw_pol = np.concatenate([self.Jw_pol_pos,self.Jw_pol_neg])

        self.Jw_res_pos = np.asarray(pos_residues)
        self.Jw_res_neg =  np.conj(self.Jw_res_pos)
        self.Jw_res =  np.concatenate([self.Jw_res_pos,self.Jw_res_neg])
        
    def set_Rg_lorentzian_form(self,eta,k):
        """
        Define the pole-residue representation of the radius of gyration R_g(ω).

        The function R_g(ω) is assumed to be represented using purely imaginary simple poles
        occurring in ±iη pairs (as an A4, Pade or Matsubara decomposition would give).

        Parameters
        ----------
        eta : array_like of float
            Positive frequency parameters η_k. The first element corresponds to
            a constant (non-pole) contribution, and is set as nan
        k : array_like of float
            Expansion coefficients associated with η_k.
            The zeroth coefficient k[0] is stored separately as a constant term.
        """
        eta=np.asarray(eta)
        k=np.asarray(k)
        Rg_pol_pos = 1.j*eta[1:]
        Rg_res_pos = k[1:]/(Rg_pol_pos*2.)
        Rg_con = k[0]
        self.set_Rg(Rg_pol_pos,Rg_res_pos,Rg_con)

    def set_Rg(self, pos_poles, pos_residues,constant):
        """
        Define the pole-residue representation of the radius of gyration R_g(ω).

        Parameters
        ----------
        pos_poles : array_like of complex
            Poles with positive imaginary part. Their complex conjugates are added
            automatically.
        pos_residues : array_like of complex
            Residues corresponding to `pos_poles`. Conjugate residues are added
            automatically.
    
        """
        self.Rg_pol_pos = np.asarray(pos_poles)
        self.Rg_pol_neg = np.conj(self.Rg_pol_pos)
        self.Rg_pol = np.concatenate([self.Rg_pol_pos,self.Rg_pol_neg])

        self.Rg_res_pos = np.asarray(pos_residues)
        self.Rg_res_neg =  np.conj(self.Rg_res_pos)
        self.Rg_res =  np.concatenate([self.Rg_res_pos,self.Rg_res_neg])

        self.Rg_con = constant

    def J(self, w):
        if self.Jw_pol is None: raise RuntimeError("Spectral density not set")
        w_arr = np.atleast_1d(w)
        result = np.sum(self.Jw_res[:, None] / (w_arr[None, :] - self.Jw_pol[:, None]), axis=0)
        return result[0] if np.isscalar(w) else result
    
    def Rg(self, w):
        if self.Rg_pol is None: raise RuntimeError("Spectral density not set")
        return np.sum(self.Rg_res[:,None] / (w[None,:] - self.Rg_pol[:,None]), axis=0)+self.Rg_con

    def plot_J(self, wmin, wmax, npts=1000, show=False):
        w = np.linspace(wmin, wmax, npts)
        Jw = self.J(w)
        plt.plot(w, np.real(Jw), label='Re J(w)')
        plt.plot(w, np.imag(Jw), '--', label='Im J(w)')
        plt.xlabel(r'$\omega$')
        plt.ylabel(r'$J(\omega)$')
        plt.legend()
        plt.tight_layout()
        if show: plt.show()

    def evaluate(self,residues,poles,target_pole):
            ''' Calculates the function, but skips out the 1/0 divergence if present'''
            result=0+0.j
            for residue_i,pole_i in zip(residues,poles):
                if not np.isclose(pole_i, target_pole):
                    result+=residue_i/(target_pole-pole_i)
                else:
                    raise ValueError("Coinciding poles detected in residue calculation.")
            return result

    # --------------------------------------------------
    # BCF
    # --------------------------------------------------
    def compute_bcf(self):
        """
        Compute the bath correlation function using the poles and residues supplied.

        The correlation function is defined as

            C(t) = (1/π) ∫ dω J(ω) ω B(ω, t),

        where J(ω) is the bath spectral density and B(ω, t) is the
        position autocorrelation function of a bath mode.

        For our Bosonic bath, B(ω, t) is given by

            B(ω, t) = [ 1/(β ω²) + R²(ω) ] cos(ω t) − i ℏ/(2 ω) sin(ω t),

        where β = 1/(k_B T) is the inverse temperature, ℏ is the reduced
        Planck constant, and R²(ω) is the radius of gyration.

        Outputs coefficients such that
        C(t) = \sum_n kap[n] \exp{-gam[n] t} + zeta delta(t)
        """
        if self.Jw_pol is None: raise RuntimeError("Spectral density not set")
        if self.Rg_pol is None: raise RuntimeError("Rg decomposition not set")

        # Find the frequencies and the Masks for the Jw and Rg coeffs
        gam=-1j*np.concatenate([self.Jw_pol_pos,self.Rg_pol_pos])
        n_Jw=len(self.Jw_pol_pos)
        Jw_idx = np.arange(n_Jw)

        # Find the prefactors [more difficult...]
        kap=np.zeros_like(gam,dtype=complex)
        # 1) Add on the classical stuff IGNORING 1/w PV (as it must cancel by symmetry)
        kap[Jw_idx] += (2.j/self.beta)*self.Jw_res_pos/self.Jw_pol_pos
        # 2) Add on the imaginary stuff
        kap[Jw_idx] -=  1.j*self.Jw_res_pos
        # 3) Add on the term with Rg poles and Jw poles combined
        # do the poles in Jw
        for indx,(Jw_pol_pos_i,Jw_res_pos_i) in enumerate(zip(self.Jw_pol_pos,self.Jw_res_pos)):
            kap[indx] += 2.j * Jw_res_pos_i * self.evaluate(self.Rg_res,self.Rg_pol,Jw_pol_pos_i)*Jw_pol_pos_i
        # do the poles in Rg
        for indx,(Rg_pol_pos_i,Rg_res_pos_i) in enumerate(zip(self.Rg_pol_pos,self.Rg_res_pos)):
            kap[indx+n_Jw] += 2.j * Rg_res_pos_i * self.evaluate(self.Jw_res,self.Jw_pol,Rg_pol_pos_i)*Rg_pol_pos_i
        # 4) Finally do the constant term in Rg
        # there is a divergence (as orders of w equal on top and bottom) so we have to separate
        zeta=0+0.j #delta function coeff
        for indx,(Jw_pol_pos_i,Jw_res_pos_i,Jw_pol_neg_i,Jw_res_neg_i) in enumerate(zip(self.Jw_pol_pos,self.Jw_res_pos,self.Jw_pol_neg,self.Jw_res_neg)):
            zeta += 2 * self.Rg_con* (Jw_res_pos_i + Jw_res_neg_i)
            kap[indx] += 2.j * self.Rg_con* Jw_res_pos_i*(Jw_pol_pos_i**2 - Jw_pol_pos_i*Jw_pol_neg_i)/(Jw_pol_pos_i-Jw_pol_neg_i)
        return kap,gam,zeta
    
    def compute_mats_infin_bcf(self,K):
        """
        Compute the bath correlation function using the poles and residues supplied from J(w).

        Uses the Matsubara decomposition for the bath with infinite modes.

        The correlation function is defined as

            C(t) = (1/π) ∫ dω J(ω) ω B(ω, t),

        where J(ω) is the bath spectral density.
          such that
        C(t) = \sum_n kap[n] \exp{-gam[n] t} + zeta delta(t)
        """
        if self.Jw_pol is None: raise RuntimeError("Spectral density not set")

        # Get the matsubara frequencies
        wns = np.arange(1,K+1)*2*np.pi/(self.beta)

        # Find the frequencies and the Masks for the Jw and Rg coeffs
        gam=np.concatenate([-1j*self.Jw_pol_pos,wns])
        n_Jw=len(self.Jw_pol_pos)
        Jw_idx = np.arange(n_Jw)

        # Find the prefactors
        kap=np.zeros_like(gam,dtype=complex)
        
        # Get the infinite mode prefactors for Jw
        kap[Jw_idx] = 1.j*self.Jw_res_pos/np.tanh(self.beta*self.Jw_pol_pos/2)

        # do the explicit matsubara poles' prefactors
        for indx,(wn) in enumerate(wns):
            Rg_pol_pos_i = 1.j*wn
            Rg_res_pos_i = -1.j/(self.beta*wn)
            kap[indx+n_Jw] += 2.j * Rg_res_pos_i * self.evaluate(self.Jw_res,self.Jw_pol,Rg_pol_pos_i)*Rg_pol_pos_i
        
        # do the Ishizaki-Tanimura for the delta function (assumes J(w->0) ~ w)
        # done by calculation of area under the Re[C(t)] then removing the exponentials
        total_area = np.sum(-2*self.Jw_res_pos/self.Jw_pol_pos**2)/self.beta
        area = total_area - np.sum(kap/gam)
        zeta=area*2  # as the delta function covers + and - and we calculate only area of +ve t

        # add on the imaginary stuff
        kap[Jw_idx] -=  1.j*self.Jw_res_pos

        return kap,gam,zeta

    def compute_exact_bcf_grid(self, t, w_cutoff=1000.0, n_pts=20000, tol=1e-6,max_iter=5):
        """Compute exact bosonic C(t) via direct grid integration."""
        t_arr = np.atleast_1d(t)
        max_pole_mag = np.max(np.abs(self.Jw_pol_pos)) if getattr(self, 'Jw_pol_pos', None) is not None else 1.0
        w_cut = max(float(w_cutoff), 1000.0 * max_pole_mag, 1000.0 / self.beta)
        N = int(n_pts)
        c_prev = None
        for i in range(max_iter):
            print(f'computing  exact bcf, iteration {i+1}/{max_iter}')
            w = np.linspace(-w_cut, w_cut, N)
            dx = w[1] - w[0]
            # Simple Bose-Einstein factor with exponent clipping
            beta_w = np.clip(self.beta * w, -100, 100)
            denom = -np.expm1(-beta_w)
            denom[np.abs(beta_w) < 1e-10] = 1e-10  # Prevent 0/0 division at w = 0
            bose_factor = 1.0 / denom
            integrand_pre = (1.0 / np.pi) * self.J(w) * bose_factor
            # Simpson's rule integration
            simpson_coefs = np.ones(N)
            simpson_coefs[1:-1:2] = 4.0
            simpson_coefs[2:-2:2] = 2.0
            weights = (dx / 3.0) * integrand_pre * simpson_coefs
            c_curr = weights @ np.exp(-1j * np.outer(w, t_arr))
            if c_prev is not None and np.max(np.abs(c_curr - c_prev)) < tol:
                break
            c_prev, N = c_curr, (N*2)-1
        return c_curr[0] if np.isscalar(t) else c_curr

if __name__ == '__main__':
    # Initialize object
    beta=1
    bcf = BoseBCF(beta=beta)

    # set Rg (with K pole A4 decomposition)
    K=5
    A4decomp = A4Decomposition(beta,K=K,distribution='Bose') # Initialize A4 decompostion
    eta, k = A4decomp.compute(doplot=True)
    bcf.set_Rg_lorentzian_form(eta,k)

    # set Jw (Debye bath)
    eta_DL=2
    gam_DL=2
    Jw_pos_residues = [eta_DL*gam_DL/2]
    Jw_pos_poles=[1.j*gam_DL]
    bcf.set_Jw(Jw_pos_poles, Jw_pos_residues)

    # Time grid t >= 0
    t = np.linspace(0.01, 5.0, 200)

    # --------------------------------------------------
    # Pole-Residue Expansion using A4
    kap, gam, zet = bcf.compute_bcf()
    c_pole = np.sum(kap[:, None] * np.exp(-gam[:, None] * t[None, :]), axis=0)
    # Infinite Matsubara Expansion
    kap_mats, gam_mats, _ = bcf.compute_mats_infin_bcf(K=K)
    c_mats = np.sum(kap_mats[:, None] * np.exp(-gam_mats[:, None] * t[None, :]), axis=0)
    # Exact Direct Grid Integration
    c_exact = bcf.compute_exact_bcf_grid(t)
    # --------------------------------------------------


    # Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    # Real Part
    ax1.plot(t, np.real(c_exact), 'k-', lw=2.5, label='Exact Grid')
    ax1.plot(t, np.real(c_pole), 'r--', lw=1.5, label=f'Pole-Residue (K={K})')
    ax1.plot(t, np.real(c_mats), 'b:', lw=1.5, label=f'Matsubara (K={K})')
    ax1.set_xlabel('Time $t$')
    ax1.set_ylabel(r'$\mathrm{Re}[C(t)]$')
    ax1.set_title('Real Part (Quantum Fluctuations)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    # Imaginary Part
    ax2.plot(t, np.imag(c_exact), 'k-', lw=2.5, label='Exact Grid')
    ax2.plot(t, np.imag(c_pole), 'r--', lw=1.5, label=f'Pole-Residue (K={K})')
    ax2.plot(t, np.imag(c_mats), 'b:', lw=1.5, label=f'Matsubara (K={K})')
    ax2.set_xlabel('Time $t$')
    ax2.set_ylabel(r'$\mathrm{Im}[C(t)]$')
    ax2.set_title('Imaginary Part (Quantum Response)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    print('Coefficients\n')
    print('kap:', kap)
    print('gam:', gam)
    print('zet:', zet) 


