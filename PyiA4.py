__title__ = 'iA4Decomposition'
__author__ = 'A. C. Hunt, K. G. Near'
__maintainer__ = 'A. C. Hunt'

import numpy as np
import matplotlib.pyplot as plt
import os
from utils.wAAA import WeightedAAA
from utils.wVarPro import weightedVarPro

class iA4Decomposition():
    """
    A class to calc the improved A4 (iA4) rational decomposition of thermal quantum statistics
    for more effective management of Matsubara decay terms.

    The radius of gyration, :math:`\\mathcal{R}^2(\\omega)`, is defined as:

    .. math::

        \\mathcal{R}^2(\\omega) = \\frac{\\hbar}{2\\omega} \\left[
        \\coth \\left( \\frac{\\beta \\hbar \\omega}{2} \\right) -
        \\frac{2}{\\beta \\hbar \\omega} \\right]

    Its analogue for the Fermi function is:

    .. math::

        \\mathcal{F}(\\omega) =  \\frac{\\hbar}{2\\omega}
        \\tanh \\left( \\frac{\\beta \\hbar \\omega}{2} \\right) 

    This class decomposes the two functions in form F_x(\\omega)
    .. math::

        F_x(\\omega) = k_0 + \\sum_{n=1}^N \\frac{k_n}{\\omega^2 + \\eta_n^2}

    where :math:`k_n` and :math:`\\eta_n` are the iA4 coefficients.

    """
    def __init__(self,beta, J_func, N=4,mu=0,w_max=None,N_support=10000,distribution='Bose',quiet=True,weight_fit=True,K=None):
        """
        Initialize an iA4 spectral decomposition.

        Parameters
        ----------
        beta : float
            Inverse temperature :math:`\\beta = 1/(k_B T)`.
        J_func    : function
            Spectral density function
        N : int, optional
            Number of poles (pairs +-i eta_n) retained in the iA4 decomposition.
            Defaults to 4.
        w_max : float, optional
            Maximum frequency used to construct the support grid.
            Bose: support is w in [0, w_max] (fitted in w^2, as Rg and w J(w) are even).
            Fermi, J symmetric about mu: x = w - mu in [0, w_max], fitted in x^2, with N_support//2+1 points.
            Fermi otherwise: support is x = w - mu for w in [-w_max, w_max] (both sides of mu, fitted in x).
            Defaults to 500/beta [such that beta w_max/2 = 250]
        N_support : int, optional
            Number of support points used in the rational approximation.
            Defaults to 10000.

        Notes
        -----
        The support grid and decomposition coefficients are generated
        lazily when first accessed.
        """
        # inputs
        self.beta=beta
        self.J_func=J_func
        self.N = N if K is None else K   # K: old name for N, still accepted
        self.mu=mu
        # fitting parameters
        self.w_max = 500/(beta) if w_max == None else w_max
        self.N_support=N_support
        # distribution parameters (Bose/Fermi)
        self.distribution=distribution
        self.quiet = quiet
        self.weight_fit = weight_fit

    def _log(self, *args, **kwargs):
        """Helper for printing"""
        if not self.quiet:
            print(*args, **kwargs)

    @property
    def fit_in_w2(self):
        """
        True if the fit is done in x^2 (x = w - mu) on [0, w_max]: always for Bose, and for Fermi when
        J(mu+x) = J(mu-x), so that the weight |x J(mu+x)| is symmetric in x. Otherwise the fit is done in x.
        """
        if self.distribution!='Fermi':
            return True
        x = np.linspace(0,self.w_max,1001)
        Jp, Jm = self.J_func(self.mu+x), self.J_func(self.mu-x)
        return bool(np.allclose(Jp,Jm,rtol=1e-8,atol=1e-12*np.max(np.abs(Jp))))

    @property
    def support(self):
        """
        Frequency support grid used for the AAA decomposition.

        The support is generated lazily on first access according to
        the initialized parameters

        Returns
        -------
        support : ndarray
            One-dimensional array of frequency support points.
        """
        if not hasattr(self, "_support"):
            self._log("computing support")
            if self.distribution=='Fermi' and self.fit_in_w2:
                # symmetric weight: half grid with the same spacing as the two-sided one
                self._support = np.linspace(0,self.w_max,self.N_support//2+1,dtype=np.complex128)
            elif self.distribution=='Fermi':
                # x = w - mu over the full window w in [-w_max, w_max]: the weight J(mu+x) differs
                # either side of mu, so both signs of x are needed
                self._support = np.linspace(-self.w_max,self.w_max,self.N_support,dtype=np.complex128) - self.mu
            else:
                self._support = np.linspace(0,self.w_max,self.N_support,dtype=np.complex128)
        return self._support

    @property 
    def Rg(self):
        """
        Radius of gyration evaluated on the frequency support grid.

        The radius of gyration is generated lazily on first access according to
        the initialized parameters.

        Returns
        -------
        Rg : ndarray
            Ring-polymer radius of gyration evaluated at the support points.
        """

        if not hasattr(self, "_Rg"):
            self._log("computing Radius of Gyration")
            support=self.support # generate support if needed
            self._Rg=np.zeros_like(support)
            for i, wi in enumerate(support):
                if wi!=0:
                    self._Rg[i] = (1/(2*wi))*(1/np.tanh(self.beta*wi/2) - 2/(self.beta*wi))
                else: # treat the 0 divergence nicely
                    self._Rg[i] = (self.beta)/12
        return self._Rg

    @property 
    def Fp(self):
        """
        Fermi pole function evaluated on the frequency support grid.

        This is generated lazily on first access according to
        the initialized parameters.

        Returns
        -------
        Fp : ndarray
            Fermi pole function evaluated at the support points.
        """

        if not hasattr(self, "_Fp"):
            self._log("computing Fermi pole function")
            support=self.support # generate support if needed
            self._Fp=np.zeros_like(support)
            for i, wi in enumerate(support): 
                if wi!=0:
                    self._Fp[i] = (1/(2*wi))*(np.tanh(self.beta*wi/2))
                else: # treat the 0 divergence nicely
                    self._Fp[i] = (self.beta)/4
        return self._Fp
    

    def compute(self, doplot=False):
        """
        A4 decomposition of the Radius of Gyration/ Fermi pole function.
        Adds the results to the class object

        Parameters
        ----------
        outpath : str
            File path for saved outputs
        extension : str
            File extension for saved outputs
        doplot : bool
            If True, show plots of the original function and AAA approximants
        
        Returns
        -------
        eta_n : ndarray
            Poles of the A4 approximant. Padded with a nan at eta_0 (as this term is the k_0 constant term in expansion)
        k_n : ndarray
            Residues of the A4 approximant, with k_0 being the constant term in the expansion
        """

        if not hasattr(self, "_iA4Complete") or doplot: # recompute if a plot is requested
            self._log('computing iA4 decomposition')
            # Load in fitting data
            if self.distribution=='Bose':
                self.Fx = self.Rg + 0j   
                self.weights = self.support*self.J_func(self.support)
                self.decomposed_func='Radius of Gyration'

            elif self.distribution=='Fermi':
                self.Fx = self.Fp + 0j    
                self.weights = self.support*self.J_func(self.support+self.mu) #weights from shifting w <- w-mu in integral
                self.decomposed_func='Fermi Pole Function'
            else:
               raise ValueError( f"Unknown distribution '{self.distribution}'. "
                                "Expected 'Bose' or 'Fermi'.")
            if self.weight_fit==False: #remove J(w) weighting if specified
                self.weights = np.ones_like(self.support)
                                            
            # Compute residues and poles (complex)
            support = self.support+ 0j    
            if not self.fit_in_w2:
                # fit in x (support has both signs, so x^2 would repeat points): N pole pairs +-i eta
                r=WeightedAAA(support, self.Fx, mmax=2*self.N+1,rtol=0,weights=self.weights)
                self.pol,self.res,original_fit=r.poles(),r.residues(),r(support)
                # map the UHP poles (one per +-i eta pair) onto the x^2 plane; drop Im(p^2), whose sign
                # just follows the tiny Re(p) and would trip the conjugate-pair filter below
                pol_z = np.real(self.pol[np.imag(self.pol) > 0]**2) + 0j
            else:
                r=WeightedAAA(support**2, self.Fx, mmax=self.N+1,rtol=0,weights=self.weights)
                self.pol,self.res,original_fit=r.poles(),r.residues(),r(support**2)
                pol_z = self.pol

            # Project onto the correct poles (in the x^2 plane)
            # keep poles with Re<0, taking only one of each complex-conjugate pair (else eta_n is duplicated)
            mask = (np.real(pol_z) < -1e-50) & (np.imag(pol_z) > -1e-8*np.abs(pol_z))
            pol_pos = pol_z[mask]
            if len(pol_pos) < self.N:
                self._log(f'Warning: only {len(pol_pos)} of {self.N} AAA poles usable (rest off the negative real axis)')
            eta_n = np.sqrt(-np.real(pol_pos))

            ### Do weighted least-squares projection (normal A4, but with weighting)
            # Calculate the basis functions
            phi = np.zeros((len(support), len(pol_pos)+1), dtype=complex)
            phi[:, 0] = 1
            for j in range(len(pol_pos)):
                phi[:, j+1] = 1 / (support**2 + eta_n[j]**2)
            # Scale phi and self.Fx by the weights, so lstsq minimises sum |W (fit - Fx)|^2: the
            # same objective as the weighted AAA, the weighted VarPro and error_A4/error_iA4 below
            phi_weighted = phi * self.weights[:, np.newaxis]
            Fx_weighted = self.Fx * self.weights
            # Project the weighted error onto the weighted basis functions
            k_n = np.linalg.lstsq(phi_weighted, Fx_weighted, rcond=None)[0]

            # Make sure k_n and eta_n are real
            self.k_n = np.real(k_n)
            self.eta_n = np.real(eta_n)

            # Reconstruct fitted curve using original unweighted basis functions
            fit_A4 = phi @ self.k_n

            ### Do weighted varpro to optimize instead (iA4)
            refiner = weightedVarPro(support=support, F=self.Fx , weights=self.weights)
            self.eta_tilde_n, self.k_tilde_n, residual = refiner.fit(self.eta_n)
            fit_iA4 = self.k_tilde_n[0] + sum(self.k_tilde_n[n + 1] / (support**2 + self.eta_tilde_n[n] ** 2) for n in range(len(self.eta_tilde_n)))

            # Compute Weighted sqrd errors 
            self.error_AAA = np.sum(np.abs((self.Fx - original_fit)*self.weights)**2)
            self.error_A4 = np.sum(np.abs((self.Fx - fit_A4)*self.weights)**2)
            self.error_iA4 = np.sum(np.abs((self.Fx - fit_iA4)*self.weights)**2)
            self._log(f'Error from original AAA approximant: {self.error_AAA:.2e}')
            self._log(f'Error from A4: {self.error_A4:.2e}')
            self._log(f'Error from iA4: {self.error_iA4:.2e}')

            if doplot: # Plot results
                plt.figure()
                plt.plot(support.real,self.J_func(support.real).real,'r',label='Jw')
                plt.plot(support.real, self.Fx.real , 'k-', label='Exact')
                plt.plot(support.real, original_fit.real, 'r--', label=f'AAA (error={self.error_AAA:.2e})')
                plt.plot(support.real, fit_A4.real, 'g--', label=f'A4 (error={self.error_A4:.2e})')
                plt.plot(support.real, fit_iA4.real, 'b--', label=f'iA4 (error={self.error_iA4:.2e})')
                plt.xlabel(r'$\omega$')
                labels={'Bose':r'\mathcal{R}^2(\omega)','Fermi':r'\mathcal{P}^2(\omega)'}
                plt.ylabel(r'$f(\omega)$')
                plt.title(rf'A4 Approximation of ${labels[self.distribution]}$ (for use in the {self.distribution} function)')
                plt.legend()
                plt.grid(True)
                # plt.savefig('plot.pdf')
                plt.show()

        self._iA4Complete=True
        if self.error_iA4<self.error_A4:
            return np.array([np.nan,*self.eta_tilde_n]),self.k_tilde_n
        else:
            self._log('\n defaulting to normal least-squares as VarPro gave inferior results')
            return np.array([np.nan,*self.eta_n]),self.k_n

    def printparams(self):
        ''' builds string of parameters used in the decomposition'''
        self._PARAMETERS = ("beta", "N", "w_max", "N_support", "distribution")
        return  "\n".join(f"{name} = {getattr(self, name)}" for name in self._PARAMETERS if hasattr(self, name))


    def writetofile(self,outpath='.',extension='.txt'):
        ''' Writes the A4 and AAA decomposition, along with all parameters used to a file'''
        # Run the A4 if needed
        self.compute()
        # Save results, making directory if needed
        os.makedirs(outpath, exist_ok=True)
        AAAdata = np.column_stack((np.real(self.pol),np.imag(self.pol),np.real(self.res),np.imag(self.res),))
        AAAheader=f"AAA decomposition of {self.decomposed_func}.\n\n{self.printparams()}\n\n{'pol_real':<22}{'pol_imag':<22}{'res_real':<22}{'res_imag':<22}"
        np.savetxt(os.path.join(outpath, f'AAA_poles_residues{extension}'),AAAdata,header=AAAheader, fmt="%22.16e %22.16e %22.16e %22.16e")
        A4data = np.column_stack((np.array([np.nan,*self.eta_n]),self.k_n))
        A4header=f"A4 decomposition of {self.decomposed_func}.\n\n{self.printparams()}\nNote that the eta_n=nan corresponds to the constant term in the expansion\n\n{'eta_n':<22}{'k_n':<22}"
        np.savetxt(os.path.join(outpath, f'weighted_A4_decomp{extension}'),A4data,header=A4header, fmt="%22.16e %22.16e")
        iA4data = np.column_stack((np.array([np.nan,*self.eta_tilde_n]),self.k_tilde_n))
        iA4header=f"iA4 decomposition of {self.decomposed_func}.\n\n{self.printparams()}\nNote that the eta_n=nan corresponds to the constant term in the expansion\n\n{'eta_n':<22}{'k_n':<22}"
        np.savetxt(os.path.join(outpath, f'iA4_decomp{extension}'),iA4data,header=iA4header, fmt="%22.16e %22.16e")
        self._log(f'Files saved successfully in {outpath}')
        # save the arrays of interest to a .npz for benchmarking and checking etc
        np.savez_compressed(
            os.path.join(outpath, f'calculation_arrays'), 
            support=self.support, 
            Jw=self.J_func(self.support), 
            Fx=self.Fx,
            W=self.weights
    )

    

if __name__=='__main__':
 
    # example J(w) function for the weightign
    def j_drude(omega, lam=1.0, gam=1.0):
        """Drude-Lorentz spectral density: J(w) = 2 * lambda * (gamma * w) / (w^2 + gamma^2)."""
        return 2.0 * lam * (gam * omega) / (omega**2 + gam**2)

    A4decomp=iA4Decomposition(beta=1000,J_func=j_drude,N=4,distribution='Bose',N_support=10000,quiet=False)
    A4decomp.compute(doplot=True)
    A4decomp.writetofile(outpath='data')
