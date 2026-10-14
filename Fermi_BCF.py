import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt

class FermiBCF:
    """
    Bath correlation function (BCF) constructed from a pole-residue
    representation of the spectral density, and Fermi pole function

    Assumes simple poles, and that J(w) and F(w) also do not share any poles

    Uses hbar=1
    """

    def __init__(self, beta,mu=0):
        self.beta = beta
        self.mu = mu
        self.Jw_pol = None 
        self.F_pol = None

    # --------------------------------------------------
    # Input
    # --------------------------------------------------
    def set_Jw(self, pos_poles, pos_residues):
        r"""Define the pole-residue representation of the spectral density :math:`J(\omega)`.

            The spectral density is represented in terms of upper-half-plane poles :math:`p_j`
            and their residues :math:`r_j`:

            .. math::

                J(\omega) = \sum_{j=1}^N \left( \frac{r_j}{\omega - p_j} + \frac{r_j^*}{\omega - p_j^*} \right)

            where :math:`\text{Im}(p_j) > 0`. Microscopically, we adopt the convention:

            .. math::

                J(\omega) = \frac{\pi}{\hbar} \sum_{k} |t_{k}|^2 \left[ \delta(\omega - \omega_{k}) + \delta(\omega + \omega_{k}) \right]

            where :math:`t_k` are the system-bath coupling constants and :math:`\omega_k` are the bath frequencies.
            The bath correlation functions (BCFs) :math:`C^\sigma(t)` are related to :math:`J(\omega)` via:

            .. math::

                C^{\sigma}(t) = \frac{\hbar}{\pi} \int_{-\infty}^{\infty} \mathrm{d}\omega \, \frac{e^{\sigma i \omega t} J(\omega)}{1 + e^{\sigma \beta \hbar (\omega - \mu)}}

            where :math:`\sigma \in \{+1, -1\}` denotes the Grassmann excitation branch,
            :math:`\beta = 1 / (k_B T)` is the inverse temperature, and :math:`\mu` is the chemical potential.

            Parameters
            ----------
            pos_poles : array_like of complex
                Poles :math:`p_j` with positive imaginary part (:math:`\text{Im}(p_j) > 0`).
                Their complex conjugates :math:`p_j^*` are added automatically.
            pos_residues : array_like of complex
                Residues :math:`r_j` corresponding to `pos_poles`. Complex conjugate residues
                :math:`r_j^*` are added automatically.
            """
        self.Jw_pol_pos = np.asarray(pos_poles)
        self.Jw_pol_neg = np.conj(self.Jw_pol_pos)
        self.Jw_pol = np.concatenate([self.Jw_pol_pos,self.Jw_pol_neg])

        self.Jw_res_pos = np.asarray(pos_residues)
        self.Jw_res_neg =  np.conj(self.Jw_res_pos)
        self.Jw_res =  np.concatenate([self.Jw_res_pos,self.Jw_res_neg])
        
    def set_F_lorentzian_form(self,eta,k):
        """
        Define the pole-residue representation of the Fermi pole function F(ω).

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
        F_pol_pos = 1.j*eta[1:]
        F_res_pos = k[1:]/(F_pol_pos*2.)
        F_con = k[0]
        self.set_F(F_pol_pos,F_res_pos,F_con)

    def set_F(self, pos_poles, pos_residues,constant):
        """
        Define the pole-residue representation of the Fermi pole function F(ω).

        Parameters
        ----------
        pos_poles : array_like of complex
            Poles with positive imaginary part. Their complex conjugates are added
            automatically.
        pos_residues : array_like of complex
            Residues corresponding to `pos_poles`. Conjugate residues are added
            automatically.
    
        """
        self.F_pol_pos = np.asarray(pos_poles)
        self.F_pol_neg = np.conj(self.F_pol_pos)
        self.F_pol = np.concatenate([self.F_pol_pos,self.F_pol_neg])

        self.F_res_pos = np.asarray(pos_residues)
        self.F_res_neg =  np.conj(self.F_res_pos)
        self.F_res =  np.concatenate([self.F_res_pos,self.F_res_neg])

        self.F_con = constant

    def J(self, w):
        if self.Jw_pol is None: raise RuntimeError("Spectral density not set")
        w_arr = np.atleast_1d(w)
        result = np.sum(self.Jw_res[:, None] / (w_arr[None, :] - self.Jw_pol[:, None]), axis=0)
        return result[0] if np.isscalar(w) else result
    
    def F(self, w):
        if self.F_pol is None: raise RuntimeError("Fermi pole function not set")
        return np.sum(self.F_res[:,None] / (w[None,:] - self.F_pol[:,None]), axis=0)+self.F_con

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
        r"""Compute the fermionic bath correlation function using pole-residue expansions.
        The fermionic bath correlation function :math:`C^\sigma(t)` is defined by the integral:

        .. math::

            C^\sigma(t) = \frac{\hbar}{\pi} \int_{-\infty}^{\infty} \mathrm{d}\omega \, \frac{e^{\sigma i \omega t} J^\sigma(\omega)}{1 + e^{\sigma \beta \hbar (\omega - \mu)}}

        Decomposing the Fermi-Dirac distribution into Quantum Fluctuation (QF) and Quantum Statistical (QS) 
        contributions yields:

        .. math::

            C^\sigma(t) = \frac{\hbar}{2\pi} \int_{-\infty}^{\infty} \mathrm{d}\omega \, e^{\sigma i \omega t} J^\sigma(\omega)
            - \frac{1}{\pi} \int_{-\infty}^{\infty} \mathrm{d}\omega \, e^{\sigma i \omega t} J^\sigma(\omega) (\omega - \mu) F(\omega - \mu)

        where :math:`F(\omega) = \frac{\hbar}{2\omega} \tanh\left(\frac{\beta \hbar \omega}{2}\right)` is the Fermi Pole Function (FPF).

        Using a rational approximation for the FPF, :math:`F(\omega) \approx k_0 + \sum_{n=1}^K \frac{k_n}{\omega^2 + \eta_n^2}`,
        and the pole-residue decomposition of the spectral density :math:`J(\omega) = \sum_{j=1}^N \left( \frac{r_j}{\omega - p_j} + \frac{r_j^*}{\omega - p_j^*} \right)`, 
        the correlation function for :math:`t > 0` expands into a sum of exponentials and a prompt delta function:

        .. math::

            C^+(t) = \sum_{j=1}^N c_j e^{-\gamma_j t} + \sum_{n=1}^K c_n e^{-\gamma_n t} + \zeta \delta(t)

        The expansion parameters evaluate to:

        .. math::

            c_j &= i r_j \left[ \hbar - 2(p_j - \mu) F_K(p_j - \mu) \right], \quad &\gamma_j = -i p_j, \\
            c_n &= -i k_n J(\mu + i\eta_n), \quad &\gamma_n = \eta_n - i\mu, \\
            \zeta &= -2 k_0 \sum_{j=1}^N (r_j + r_j^*)

        The cs and gammas are stacked into kapp=[{c_j},{c_k}] and gam=[{gamma_j},{gamma_k}] when outputted.

        Due to the assumed symmetry of J(w), C^-(t) is simply the complex conjugate of the originally outputted one
        """
        if self.Jw_pol is None: raise RuntimeError("Spectral density not set")
        if self.F_pol is None: raise RuntimeError("F decomposition not set")

        # Find the frequencies and the Masks for the Jw and F coeffs
        gam=-1j*np.concatenate([self.Jw_pol_pos,self.F_pol_pos+self.mu])
        n_Jw=len(self.Jw_pol_pos)
        Jw_idx = np.arange(n_Jw)

        # Find the prefactors [more difficult...]
        kap=np.zeros_like(gam,dtype=complex)
        for indx,(Jw_pol_pos_i,Jw_res_pos_i) in enumerate(zip(self.Jw_pol_pos,self.Jw_res_pos)):
            kap[indx] =  1.j*Jw_res_pos_i*(1 - 2*(Jw_pol_pos_i-self.mu)*(self.evaluate(self.F_res,self.F_pol,Jw_pol_pos_i-self.mu)+self.F_con))
        
        for indx,(F_pol_pos_i,F_res_pos_i) in enumerate(zip(self.F_pol_pos,self.F_res_pos)):
            kap[indx+n_Jw] = -2.j * F_res_pos_i * F_pol_pos_i* self.evaluate(self.Jw_res,self.Jw_pol,F_pol_pos_i+self.mu)
         
        zeta=-2*self.F_con*np.sum(self.Jw_res_pos+self.Jw_res_pos.conj())

        return kap, gam, zeta

    
    def compute_mats_infin_bcf(self, K):
        r"""Compute the fermionic bath correlation function C^+(t) using a 
        Matsubara pole expansion with K thermal modes.
        """
        if self.Jw_pol is None:
            raise RuntimeError("Spectral density not set")

        # Fermionic Matsubara frequencies: \nu_n = (2n - 1) * \pi / \beta
        vns = (2 * np.arange(1, K + 1) - 1) * np.pi / self.beta
        # Decay rates: \gamma_j = -i*p_j (bath), \gamma_n = \nu_n - i*\mu (thermal)
        gam = np.concatenate([-1j * self.Jw_pol_pos, vns - 1j * self.mu])
        n_Jw = len(self.Jw_pol_pos)

        # 3. Expansion prefactors
        kap = np.zeros_like(gam, dtype=complex)

        # Bath modes: c_j = 2i * r_j * f(p_j - \mu) = i * r_j * [1 - tanh(\beta(p_j - \mu)/2)]
        kap[:n_Jw] = 1.j * self.Jw_res_pos * (1.0 - np.tanh(0.5 * self.beta * (self.Jw_pol_pos - self.mu)))

        # Thermal modes: c_n = (-2i / \beta) * J(\mu + i*\nu_n)
        for indx, vn in enumerate(vns):
            w_thermal = self.mu + 1.j * vn
            Jw_val = self.evaluate(self.Jw_res, self.Jw_pol, w_thermal)
            kap[indx + n_Jw] = (-2.j / self.beta) * Jw_val

        # High-frequency tail / Ishizaki-Tanimura residual contact term:
        # k_0 = \beta/4 - (2/\beta) \sum_{n=1}^K 1/\nu_n^2
        if K > 0:
            k0 = 0.25 * self.beta - (2.0 / self.beta) * np.sum(1.0 / vns**2)
        else:
            k0 = 0.25 * self.beta
        zeta = -2.0 * k0 * np.sum(self.Jw_res_pos + self.Jw_res_pos.conj())

        return kap, gam, zeta


    def compute_exact_bcf_grid(self, t, tol=1e-6, max_iter=8):
        """Compute exact C^+(t) via direct grid integration with automatic d_omega refinement.
        Uses vector dot-products and composite Simpson integration for high speed and low memory.
        """
        t_arr = np.atleast_1d(t)
        # Dynamically set fixed w_cutoff from bath bandwidth and Fermi tail
        max_pole_mag = np.max(np.abs(self.Jw_pol_pos)) if self.Jw_pol_pos is not None else 10.0
        w_cut = max(50.0, 15.0 * max_pole_mag, np.abs(self.mu) + 60.0 / self.beta)
        N = 2000  # Initial grid points (must be even for Simpson's rule)
        c_prev = None
        for i in range(max_iter):
            print(f'computing  exact bcf, iteration {i+1}/{max_iter}')
            w = np.linspace(-w_cut, w_cut, N)
            dx = w[1] - w[0]
            # Fermi-Dirac distribution
            f_w = 1.0 / (1.0 + np.exp(np.clip(self.beta * (w - self.mu), -100, 100)))
            # Composite Simpson's rule 1D integration weights
            simpson_coefs = np.ones(N)
            simpson_coefs[1:-1:2] = 4.0
            simpson_coefs[2:-2:2] = 2.0
            weights = (dx / (3.0 * np.pi)) * self.J(w) * f_w * simpson_coefs
            # Fast matrix-vector contraction: shape (N,) @ shape (N, len(t))
            c_curr = weights @ np.exp(1j * np.outer(w, t_arr))
            # Convergence check on halving d_omega
            if c_prev is not None and np.max(np.abs(c_curr - c_prev)) < tol:
                break
            c_prev = c_curr
            N *= 2  # Double N -> Halves d_omega while keeping w_cut fixed

        return c_curr[0] if np.isscalar(t) else c_curr
    

    
if __name__ == '__main__':
    # Initialize object
    beta=1
    bcf = FermiBCF(beta=beta,mu=2)

    # set F (with K pole A4 decomposition)
    K=4
    hbar=1
    from PyA4 import A4Decomposition

    A4decomp = A4Decomposition(beta,K=K,distribution='Fermi') # Initialize A4 decompostion
    eta, k = A4decomp.compute(doplot=True)
    bcf.set_F_lorentzian_form(eta,k)

    # set Jw (Debye bath)
    Gamma = 2.0  # Hybridization strength (peak value of J(w))
    W = 2.0      # Lead bandwidth / cutoff frequency
    mu_0 = 0.0   # Center of the conduction band (often 0 or equal to self.mu)
    # Upper-half-plane pole: p_1 = mu_0 + i*W
    Jw_pos_poles = [mu_0 + 1.j * W]
    # Residue for J(w) = Gamma * W^2 / ((w - mu_0)^2 + W^2)
    Jw_pos_residues = [-0.5j * Gamma * W]
    bcf.set_Jw(Jw_pos_poles, Jw_pos_residues)

    # --------------------------------------------------
    # Pole-Residue Expansion using A4
    t = np.linspace(0.01, 5.0, 200)
    kap,gam,zet=bcf.compute_bcf()
    c_pole = np.sum(kap[:, None] * np.exp(-gam[:, None] * t[None, :]), axis=0)
    # --------------------------------------------------
    #  Infinite Matsubara Expansion
    kap_mats, gam_mats, _ = bcf.compute_mats_infin_bcf(K=K)
    c_mats = np.sum(kap_mats[:, None] * np.exp(-gam_mats[:, None] * t[None, :]), axis=0)
    #  Exact Direct Grid Integration
    c_exact = bcf.compute_exact_bcf_grid(t)
    # --------------------------------------------------

    # Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Real Part
    ax1.plot(t, np.real(c_exact), 'k-', lw=2.5, label='Exact Grid')
    ax1.plot(t, np.real(c_pole), 'r--', lw=1.5, label='Pole-Residue')
    ax1.plot(t, np.real(c_mats), 'b:', lw=1.5, label='Matsubara (K=15)')
    ax1.set_xlabel('Time $t$')
    ax1.set_ylabel(r'$\mathrm{Re}[C^+(t)]$')
    ax1.set_title('Real Part (Quantum Fluctuations)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Imaginary Part
    ax2.plot(t, np.imag(c_exact), 'k-', lw=2.5, label='Exact Grid')
    ax2.plot(t, np.imag(c_pole), 'r--', lw=1.5, label='Pole-Residue')
    ax2.plot(t, np.imag(c_mats), 'b:', lw=1.5, label='Matsubara (K=15)')
    ax2.set_xlabel('Time $t$')
    ax2.set_ylabel(r'$\mathrm{Im}[C^+(t)]$')
    ax2.set_title('Imaginary Part (Quantum Response)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


    
    print('Coefficients\n')
    print('kap',kap)
    print('gam',gam)
    print('zet',zet) 


