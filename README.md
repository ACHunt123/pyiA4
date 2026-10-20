# PyiA4: Python implementation of iA4 spectral decomposition methods

A Python implementation of the **Improved A4 rational decomposition** for thermal quantum statistics, designed to efficiently approximate Bose and Fermi functions.

This code decomposes thermal functions into a **very small number of exponential terms**, enabling faster and more stable numerical simulations (e.g., for HEOM).

---

## Overview

The central objects decomposed (assuming units where $\hbar=1$) are:

### Bose function
Via the ring-polymer radius of gyration:

$$\mathcal{R}^2(\omega) = \frac{1}{2\omega} \left[ \coth \left( \frac{\beta\omega}{2} \right) - \frac{2}{\beta\omega} \right]$$

### Fermi function
Via the 'Fermi pole function':

$$
\mathcal{F}(\omega) = \frac{1}{2\omega}
\tanh\left(\frac{\beta\omega}{2}\right)
$$

These are both approximated in the form:

$$
F(\omega) = k_0 + \sum_{n=1}^K \frac{k_n}{\omega^2 + \eta_n^2}
$$

where the coefficients $(k_n, \eta_n)$ are obtained via rational approximation.

---

## Features

* Supports **Bose** and **Fermi** thermal distributions.
* Automatic pole selection for fixed $K$.
* Optional plotting for diagnostics.

---

## Repository Structure

```text
├── Bose_BCF.py          # Calculation of Bose BCF for arbitrary J(w)
├── Fermi_BCF.py         # Calculation of Fermi BCF for real J(w)
├── convrg_BCF.py        # Master convergence script for Fermionic/Bosonic iA4 + more 
├── example.py           # Example usage
├── PyiA4.py             # Improved A4 method (results can be inserted into Bose/Fermi_BCF.py as shown in their __main__'s)
├── README.md            # Project documentation
├── utils                # Contains weighted AAA and VarPro and other stuff
└── tests                # Tests (not setup yet)
```

## Basic Usage
To approximate a bath correlation function to a specified tolerance, create a `TCFConvergence` object, load up the spectral density from the poles in the upper-half of the complex plane, and run and plot if necessary.

```python
from convrg_BCF import TCFConvergence
conv = TCFConvergence(beta=1000,
                        Jw_pos_residues=[1/2],
                        Jw_pos_poles=[1.j],
                        distribution='Bose')
conv.run(method='ia4', target_tol=1e-3)
conv.save_all()
```

To yield the decomposition of the Fermi pole function or Bosonic radius of gyration, create an `iA4Decomposition` object, specifying the inverse temperature, number of poles, and spectral density function (hbar is set to 1). Then call `compute()` to obtain the A4 coefficients.

Then compute the decomposition, and plot if neccessary

```python
from PyA4 import A4Decomposition
def j_drude(omega, lam=1.0, gam=1.0): return 2.0 * lam * (gam * omega) / (omega**2 + gam**2)
iA4=iA4Decomposition(beta=1000,
                          J_func=j_drude,
                          K=7,
                          distribution='Fermi',
                          N_support=10000)

eta_n, k_n = iA4.compute(doplot=True)
```
