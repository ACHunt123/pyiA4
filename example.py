from PyiA4 import iA4Decomposition

 # example J(w) function for the weightign
def j_drude(omega, lam=1.0, gam=1.0):
    """Drude-Lorentz spectral density: J(w) = 2 * lambda * (gamma * w) / (w^2 + gamma^2)."""
    return 2.0 * lam * (gam * omega) / (omega**2 + gam**2)

A4decomp=iA4Decomposition(beta=1000,
                          J_func=j_drude,
                          K=7,
                          distribution='Fermi',
                          N_support=10000)
A4decomp.compute(doplot=True)
A4decomp.writetofile(outpath='data')
