__title__ = 'Fermi_BCF'
__author__ = 'A. C. Hunt'
__maintainer__ = 'A. C. Hunt'

import numpy as np
import matplotlib.pyplot as plt
from utils.wAAA import WeightedAAA         
DEBUG = False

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
        w_arr = np.atleast_1d(w)
        result = np.sum(self.F_res[:,None] / (w_arr[None,:] - self.F_pol[:,None]), axis=0)+self.F_con
        return result[0] if np.isscalar(w) else result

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
        gam_plus=-1j*np.concatenate([self.Jw_pol_pos,self.F_pol_pos+self.mu])
        gam_mnus=np.conj(gam_plus)
        n_Jw=len(self.Jw_pol_pos)

        # Find the prefactors [more difficult...]
        kap_plus=np.zeros_like(gam_plus,dtype=complex)
        kap_mnus=np.zeros_like(gam_mnus,dtype=complex)
        for indx,(Jw_pol_pos_i,Jw_res_pos_i) in enumerate(zip(self.Jw_pol_pos,self.Jw_res_pos)):
            kap_plus[indx] =  1.j*Jw_res_pos_i*(1 - 2*(Jw_pol_pos_i-self.mu)*(self.evaluate(self.F_res,self.F_pol,Jw_pol_pos_i-self.mu)+self.F_con))
            kap_mnus[indx] =  np.conj(1.j*Jw_res_pos_i*(1 + 2*(Jw_pol_pos_i-self.mu)*(self.evaluate(self.F_res,self.F_pol,Jw_pol_pos_i-self.mu)+self.F_con)))
        
        for indx,(F_pol_pos_i,F_res_pos_i) in enumerate(zip(self.F_pol_pos,self.F_res_pos)):
            kap_plus[indx+n_Jw] = -2.j * F_res_pos_i * F_pol_pos_i* self.evaluate(self.Jw_res,self.Jw_pol,F_pol_pos_i+self.mu)
            kap_mnus[indx+n_Jw] = np.conj(2.j * F_res_pos_i * F_pol_pos_i* self.evaluate(self.Jw_res,self.Jw_pol,F_pol_pos_i+self.mu))
         
        zeta=-2*self.F_con*np.sum(self.Jw_res_pos+self.Jw_res_pos.conj())

        # C^- carries +tanh (1/(1+e^{-x}) = 1/2 + tanh(x/2)/2), so its delta term has the opposite sign
        return {'+':(kap_plus, gam_plus, zeta), '-':(kap_mnus, gam_mnus, -zeta)}
    
    def compute_mats_infin_bcf(self, K):
        r"""Compute the fermionic bath correlation functions C^+(t) and C^-(t)
        using a Matsubara pole expansion with K thermal modes.
        """
        if self.Jw_pol is None:
            raise RuntimeError("Spectral density not set")

        # Fermionic Matsubara frequencies: \nu_n = (2n - 1) * \pi / \beta
        vns = (2 * np.arange(1, K + 1) - 1) * np.pi / self.beta
        
        # Decay rates:
        # C^+ branch: \gamma_j^+ = -i*p_j (bath), \gamma_n^+ = \nu_n - i*\mu (thermal)
        # C^- branch: \gamma_j^- = (\gamma_j^+)^*, \gamma_n^- = \nu_n + i*\mu
        gam_plus = np.concatenate([-1j * self.Jw_pol_pos, vns - 1j * self.mu])
        gam_mnus = np.conj(gam_plus)
        n_Jw = len(self.Jw_pol_pos)

        # Expansion prefactors
        kap_plus = np.zeros_like(gam_plus, dtype=complex)
        kap_mnus = np.zeros_like(gam_mnus, dtype=complex)

        # Bath modes:
        # c_j^+ = i * r_j * [1 - tanh(\beta(p_j - \mu)/2)]
        # c_j^- = [i * r_j * [1 + tanh(\beta(p_j - \mu)/2)]]*
        kap_plus[:n_Jw] = 1.j * self.Jw_res_pos * (1.0 - np.tanh(0.5 * self.beta * (self.Jw_pol_pos - self.mu)))
        kap_mnus[:n_Jw] = np.conj(1.j * self.Jw_res_pos * (1.0 + np.tanh(0.5 * self.beta * (self.Jw_pol_pos - self.mu))))

        # Thermal modes:
        # c_n^+ = (-2i / \beta) * J(\mu + i*\nu_n)
        # c_n^- = [(+2i / \beta) * J(\mu + i*\nu_n)]*
        for indx, vn in enumerate(vns):
            w_thermal = self.mu + 1.j * vn
            Jw_val = self.evaluate(self.Jw_res, self.Jw_pol, w_thermal)
            kap_plus[indx + n_Jw] = (-2.j / self.beta) * Jw_val
            kap_mnus[indx + n_Jw] = np.conj((2.j / self.beta) * Jw_val)

        # High-frequency tail / Ishizaki-Tanimura residual contact term:
        # k_0 = \beta/4 - (2/\beta) \sum_{n=1}^K 1/\nu_n^2
        if K > 0:
            k0 = 0.25 * self.beta - (2.0 / self.beta) * np.sum(1.0 / vns**2)
        else:
            k0 = 0.25 * self.beta
        zeta = -2.0 * k0 * np.real(np.sum(self.Jw_res_pos + np.conj(self.Jw_res_pos)))

        # C^- carries +tanh, so its delta term has the opposite sign
        return {'+':(kap_plus, gam_plus, zeta), '-':(kap_mnus, gam_mnus, -zeta)}

    def compute_iaaa_bcf_dan2023(self, K, w_grid):
        r"""Compute the fermionic bath correlation functions C^+(t) and C^-(t)
        fitting fs using AAA+variable projection uses the grid supplied by user.
        """
        if self.Jw_pol is None:
            raise RuntimeError("Spectral density not set")

        beta, mu = self.beta, self.mu
        fs_grid = -0.5 * np.tanh(0.5 * beta * (w_grid - mu))

        r_aaa = WeightedAAA(w_grid, fs_grid, rtol=0, mmax=K, weights=None)
        P_f_all, R_f_all = r_aaa.poles(), r_aaa.residues()
        # Discard real-axis poles (Im(P) ~ 0) and zero-residue edge artifacts (|R| ~ 0)
        valid = (
        np.isfinite(P_f_all) 
        & np.isfinite(R_f_all)
        & (np.abs(np.imag(P_f_all)) > 1e-10)  # Removes real-axis oscillating poles
        & (np.abs(R_f_all) > 1e-12))           # Removes tiny-residue edge artifacts
        P_f_all, R_f_all = P_f_all[valid], R_f_all[valid]     

        from utils.VarPro4AAA import RealRationalVarPro
        varpro = RealRationalVarPro(w_grid, fs_grid) #initialize class
        sigma, omega, k, residual = varpro.fit(P_f_all,R_f_all)
        # get the new poles and residues back out
        n = len(sigma)
        poles = []
        residues = []
        for j in range(n):
            sig = sigma[j]
            om = omega[j]
            # Complex conjugate poles (matching pair convention in pair_aaa_poles)
            p = sig - 1j * om
            p_conj = sig + 1j * om
            poles.extend([p, p_conj])
            # Map basis coefficients back to complex residues (R_j = a_j + i*b_j)
            # k[1 + 2j] corresponds to 2 * Re(R_j)
            # k[2 + 2j] corresponds to 2 * Im(R_j)
            k_real = k[1 + 2*j]
            k_imag = k[2 + 2*j]
            a_j = 0.5 * k_real
            b_j = 0.5 * k_imag
            R = a_j + 1j * b_j
            R_conj = a_j - 1j * b_j
            residues.extend([R, R_conj])

        P_f_all  = np.array(poles, dtype=complex)
        R_f_all = np.array(residues, dtype=complex)
        # Constant term: use the one VarPro fitted alongside the poles
        c0 = k[0]
        

        #  Extract ALL bath poles & residues for Delta(w) = 2 * J(w) 
        P_g_plus = self.Jw_pol_pos
        R_g_plus = 2.0 * self.Jw_res_pos 
        P_g_mnus = np.conj(P_g_plus)
        R_g_mnus = np.conj(R_g_plus)
        P_g_all = np.concatenate([P_g_plus, P_g_mnus])
        R_g_all = np.concatenate([R_g_plus, R_g_mnus])

        # Fitted helper functions \tilde{f}^s(z) and \tilde{\Delta}(z) (Eqs. 18a,b)
        def f_s_tilde(z):
            z_arr = np.atleast_1d(z)
            vals = np.sum(R_f_all[:, None] / (z_arr[None, :] - P_f_all[:, None]), axis=0) + c0 #important!!
            return vals[0] if np.isscalar(z) else vals
        def Delta_tilde(z):
            z_arr = np.atleast_1d(z)
            vals = np.sum(R_g_all[:, None] / (z_arr[None, :] - P_g_all[:, None]), axis=0)
            return vals[0] if np.isscalar(z) else vals

        if DEBUG:
            #plot the fit of the Fermi function
            import matplotlib.pyplot as plt
            plt.scatter(w_grid ,fs_grid,label='exact')
            plt.scatter(w_grid ,f_s_tilde(w_grid),label=f'AAA, K={K}')
            plt.legend()
            plt.show()

        # Partition Fermi poles into UHP (sigma = +) and LHP (sigma = -)
        is_uhp = np.imag(P_f_all) > 0
        is_lhp = np.imag(P_f_all) < 0
        P_f_plus, R_f_plus = P_f_all[is_uhp], R_f_all[is_uhp]
        P_f_mnus, R_f_mnus = P_f_all[is_lhp], R_f_all[is_lhp]

        #  Construct C^+ branch (sigma = +1) via Eq. (20a,b)
        nu_g_plus = -1j * P_g_plus
        d_g_plus  = 1j * R_g_plus * (0.5 + f_s_tilde(P_g_plus)) #they use the rational approximant directly (thus including c0)
        nu_f_plus = -1j * P_f_plus
        d_f_plus  = 1j * R_f_plus * Delta_tilde(P_f_plus)
        gam_plus = np.concatenate([nu_g_plus, nu_f_plus])
        kap_plus = np.concatenate([d_g_plus, d_f_plus])

        # Construct C^- branch (sigma = -1) via Eq. (20a,b)
        nu_g_mnus = 1j * P_g_mnus
        d_g_mnus  = 1j * R_g_mnus * (-0.5 + f_s_tilde(P_g_mnus))
        nu_f_mnus = 1j * P_f_mnus
        d_f_mnus  = 1j * R_f_mnus * Delta_tilde(P_f_mnus)
        gam_mnus = np.concatenate([nu_g_mnus, nu_f_mnus])
        kap_mnus = np.concatenate([d_g_mnus, d_f_mnus])

        return {'+': (kap_plus, gam_plus, 0.0), '-': (kap_mnus, gam_mnus, 0.0)}

    def compute_aaa_bcf_dan2023(self, K, w_max=100.0, n_pts=1001,weight_AAA_fit=False):
        r"""Compute the fermionic bath correlation functions C^+(t) and C^-(t)
        using Dan et al., 2023 barycentric expansion of fs(w)
        """
        if self.Jw_pol is None:
            raise RuntimeError("Spectral density not set")

        beta, mu = self.beta, self.mu

        # ## Build symmetric equally-spaced grid
        # half_N = (N - 1) // 2
        # dw = np.linspace(-w_max, w_max, 2 * half_N + 1)
        # #  Shift by mu and explicitly clamp the center to eliminate float epsilon noise
        # w_grid = mu + dw
        # w_grid[half_N] = mu
        # w_grid=np.round(w_grid,5)

        ## Build symmetric logarithmically spaced points grid
        N = n_pts if n_pts % 2 != 0 else n_pts + 1
        half_N = (N - 1) // 2
        w_min = 1e-6
        w_pos = np.logspace(np.log10(w_min), np.log10(w_max), half_N)
        w_grid = np.concatenate([mu - w_pos[::-1], [mu], mu + w_pos])

        # w_grid = np.linspace(mu - w_max, mu + w_max, N)
        fs_grid = -0.5 * np.tanh(0.5 * beta * (w_grid - mu))

        if weight_AAA_fit ==True:
            r_aaa = WeightedAAA(w_grid, fs_grid, rtol=0, mmax=K, weights=self.J(w_grid))
        else:
            r_aaa = WeightedAAA(w_grid, fs_grid, rtol=0, mmax=K, weights=None)
        P_f_all, R_f_all = r_aaa.poles(), r_aaa.residues()
        # Discard real-axis poles (Im(P) ~ 0) and zero-residue edge artifacts (|R| ~ 0)
        valid = (
        np.isfinite(P_f_all) 
        & np.isfinite(R_f_all)
        & (np.abs(np.imag(P_f_all)) > 1e-10)  # Removes real-axis oscillating poles
        & (np.abs(R_f_all) > 1e-12))           # Removes tiny-residue edge artifacts
        P_f_all, R_f_all = P_f_all[valid], R_f_all[valid]     

        # Extract asymptotic constant term shift = r(0) [this should be zero, but for some reason it is not :( - think Dan etal used symmetrized coords or sth]
        c0 = np.sum(R_f_all / (P_f_all-mu))

        #  Extract ALL bath poles & residues for Delta(w) = 2 * J(w) 
        P_g_plus = self.Jw_pol_pos
        R_g_plus = 2.0 * self.Jw_res_pos 
        P_g_mnus = np.conj(P_g_plus)
        R_g_mnus = np.conj(R_g_plus)
        P_g_all = np.concatenate([P_g_plus, P_g_mnus])
        R_g_all = np.concatenate([R_g_plus, R_g_mnus])

        # Fitted helper functions \tilde{f}^s(z) and \tilde{\Delta}(z) (Eqs. 18a,b)
        def f_s_tilde(z):
            z_arr = np.atleast_1d(z)
            vals = np.sum(R_f_all[:, None] / (z_arr[None, :] - P_f_all[:, None]), axis=0) + c0 #important!!
            return vals[0] if np.isscalar(z) else vals
        def Delta_tilde(z):
            z_arr = np.atleast_1d(z)
            vals = np.sum(R_g_all[:, None] / (z_arr[None, :] - P_g_all[:, None]), axis=0)
            return vals[0] if np.isscalar(z) else vals

        if DEBUG:
            #plot the fit of the Fermi function
            import matplotlib.pyplot as plt
            plt.scatter(w_grid ,fs_grid,label='exact')
            plt.scatter(w_grid ,f_s_tilde(w_grid),label=f'AAA, K={K}')
            plt.legend()
            plt.show()

        # Partition Fermi poles into UHP (sigma = +) and LHP (sigma = -)
        is_uhp = np.imag(P_f_all) > 0
        is_lhp = np.imag(P_f_all) < 0
        P_f_plus, R_f_plus = P_f_all[is_uhp], R_f_all[is_uhp]
        P_f_mnus, R_f_mnus = P_f_all[is_lhp], R_f_all[is_lhp]

        #  Construct C^+ branch (sigma = +1) via Eq. (20a,b)
        nu_g_plus = -1j * P_g_plus
        d_g_plus  = 1j * R_g_plus * (0.5 + f_s_tilde(P_g_plus)) #they use the rational approximant directly (thus including c0)
        nu_f_plus = -1j * P_f_plus
        d_f_plus  = 1j * R_f_plus * Delta_tilde(P_f_plus)
        gam_plus = np.concatenate([nu_g_plus, nu_f_plus])
        kap_plus = np.concatenate([d_g_plus, d_f_plus])

        # Construct C^- branch (sigma = -1) via Eq. (20a,b)
        nu_g_mnus = 1j * P_g_mnus
        d_g_mnus  = 1j * R_g_mnus * (-0.5 + f_s_tilde(P_g_mnus))
        nu_f_mnus = 1j * P_f_mnus
        d_f_mnus  = 1j * R_f_mnus * Delta_tilde(P_f_mnus)
        gam_mnus = np.concatenate([nu_g_mnus, nu_f_mnus])
        kap_mnus = np.concatenate([d_g_mnus, d_f_mnus])

        return {'+': (kap_plus, gam_plus, 0.0), '-': (kap_mnus, gam_mnus, 0.0)}

    

    def exact_Ct(self, t,  w_cutoff=1000.0, n_pts=20000,tol=1e-6, max_iter=8, branch='+'):
        """Compute exact C(t) via Fast Fourier Transform (FFT) over C(w).
        """
        t_arr = np.atleast_1d(t)
        max_pole_mag = np.max(np.abs(self.Jw_pol_pos)) if getattr(self, 'Jw_pol_pos', None) is not None else 10.0
        w_cut = max(w_cutoff, 15.0 * max_pole_mag, np.abs(self.mu) + 60.0 / self.beta)
        # Start with power-of-2 grid size for optimal FFT performance
        c_prev = None
        for i in range(max_iter):
            print(f'computing exact bcf (FFT), iteration {i+1}/{max_iter}')
            # Uniform frequency grid excluding endpoint for exact FFT periodicity
            w = np.linspace(-w_cut, w_cut, n_pts, endpoint=False)
            # Evaluate C(w)
            Cw = self.exact_Cw(w,branch=branch)
            # Natural FFT time grid: dt = pi / w_cut
            dt = np.pi / w_cut
            t_fft = np.arange(n_pts) * dt
            if branch=='+':
                # Inverse FFT computes integral_w C+(w) exp(+i w t) dw
                c_fft = (2.0 * w_cut) * np.exp(-1j * w_cut * t_fft)  * np.fft.ifft(Cw)
            elif branch=='-':
                # FFT computes integral_w C-(w) exp(-i w t) dw
                c_fft = (2.0 * w_cut) * np.exp(-1j * w_cut * t_fft)  * np.fft.fft(Cw)/n_pts
            # Interpolate FFT time grid to target user time grid t_arr
            c_real = np.interp(t_arr, t_fft, np.real(c_fft))
            c_imag = np.interp(t_arr, t_fft, np.imag(c_fft))
            c_curr = c_real + 1j * c_imag
            # Convergence check on doubling frequency grid resolution
            if c_prev is not None and np.max(np.abs(c_curr - c_prev)) < tol:
                break     
            c_prev = c_curr
            n_pts *= 2  # Double grid density (halves d_omega)
        return c_curr[0] if np.isscalar(t) else c_curr
    
    def exact_Cw(self, w, branch='+'):
        """Compute exact fermionic spectral correlation function C(w)."""
        w_arr = np.atleast_1d(w)
        if branch=='+':
            f_w = 1.0 / (1.0 + np.exp(np.clip(self.beta * (w_arr - self.mu), -100, 100)))
        elif branch=='-':
            f_w = 1.0 / (1.0 + np.exp(np.clip(-self.beta * (w_arr - self.mu), -100, 100)))
        else:
            raise NameError ('need to select either + or - branch')
        c_w = (1.0 / np.pi) * self.J(w_arr) * f_w
        return c_w[0] if np.isscalar(w) else c_w

    def iA4_Cw(self, w):
        """Fermionic spectral correlation function C+(w) for the iA4 approximation of F(w)"""
        if self.Jw_pol is None: raise RuntimeError("Spectral density not set")
        if self.F_pol is None: raise RuntimeError("Fermi pole function decomposition not set")
        w_arr = np.atleast_1d(w)
        Jw = self.J(w_arr)
        Fw_mu = self.F(w_arr-self.mu)
        c_w_class=0
        c_w_QS=Jw*(w_arr-self.mu)*Fw_mu/np.pi
        c_w_QF=Jw/(2*np.pi)
        c_w = c_w_class - c_w_QS + c_w_QF
        return c_w[0] if np.isscalar(w) else c_w
    
if __name__ == '__main__':
    # Initialize object
    branch='+' #the branch to calculate
    beta=10
    K=19
    mu=2

    # set Jw (Debye bath)
    bcf = FermiBCF(beta=beta,mu=mu)
    Gamma = 2.0  
    W = 2.0      
    mu_0 = mu
    # Upper-half-plane pole: p_1 = mu_0 + i*W
    Jw_pos_poles = [mu_0 + 1.j * W]
    # Residue for J(w) = Gamma * W^2 / ((w - mu_0)^2 + W^2)
    Jw_pos_residues = [-0.5j * Gamma * W]
    bcf.set_Jw(Jw_pos_poles, Jw_pos_residues)

    #get the iA4 F (with N = K pole iA4 decomposition)
    from PyiA4 import iA4Decomposition
    A4decomp = iA4Decomposition(beta,N=K,J_func=bcf.J,distribution='Fermi',w_max=200) # Initialize A4 decompostion
    eta, k = A4decomp.compute(doplot=False)
    bcf.set_F_lorentzian_form(eta,k)

    # --------------------------------------------------
    # Pole-Residue Expansion using A4
    t = np.linspace(0.01, 5.0, 200)
    kap,gam,zet=bcf.compute_bcf()[branch]
    c_pole = np.sum(kap[:, None] * np.exp(-gam[:, None] * t[None, :]), axis=0)
    # --------------------------------------------------
    #  Infinite Matsubara Expansion
    # kap_mats, gam_mats, _ = bcf.compute_mats_infin_bcf(K=K)[branch]
    kap_mats, gam_mats, _ = bcf.compute_aaa_bcf_dan2023(K, w_max=30.0, n_pts=1000)[branch]
    
    c_mats = np.sum(kap_mats[:, None] * np.exp(-gam_mats[:, None] * t[None, :]), axis=0)
    #  Exact Direct Grid Integration
    c_exact = bcf.exact_Ct(t,branch=branch)
    # --------------------------------------------------

    # Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    # Real Part
    ax1.plot(t, np.real(c_exact), 'k-', lw=2.5, label='Exact Grid')
    ax1.plot(t, np.real(c_pole), 'r--', lw=1.5, label=f'iA4 (N={K})')
    ax1.plot(t, np.real(c_mats), 'b:', lw=1.5, label=f'Matsubara (K={K})')
    ax1.set_xlabel('Time $t$')
    ax1.set_ylabel(r'$\mathrm{Re}[C(t)]$')
    ax1.set_title('Real Part (Quantum Fluctuations)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    # Imaginary Part
    ax2.plot(t, np.imag(c_exact), 'k-', lw=2.5, label='Exact Grid')
    ax2.plot(t, np.imag(c_pole), 'r--', lw=1.5, label=f'iA4 (N={K})')
    ax2.plot(t, np.imag(c_mats), 'b:', lw=1.5, label=f'Matsubara (K={K})')
    ax2.set_xlabel('Time $t$')
    ax2.set_ylabel(r'$\mathrm{Im}[C(t)]$')
    ax2.set_title('Imaginary Part (Quantum Response)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


    # #frequency-domain testing
    # w_arr=np.linspace(-100,100,1000)
    # # Plotting
    # fig, ax = plt.subplots(1, 1, figsize=(12, 4.5))
    # ax.plot(w_arr,bcf.iA4_Cw(w_arr),label='iA4')
    # ax.plot(w_arr,bcf.exact_Cw(w_arr),label='exact')
    # plt.legend()
    # plt.tight_layout()
    # plt.show()


    # exit()

    
    print('Coefficients\n')
    print('kap',kap)
    print('gam',gam)
    print('zet',zet) 


