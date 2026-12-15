# PyiA4

Python code for decomposing Bose and Fermi bath correlation functions (BCFs) into a small number of
exponentials for HEOM, using the improved A4 (iA4) method, with AAA, VP-AAA (AAA + variable
projection), Padé and Matsubara for comparison. Units: ħ = 1.

## Overview

The central objects decomposed (assuming units where $\hbar=1$) are:

### Bose function
Via the ring-polymer radius of gyration, which is related to the Bose function $n(\omega) = 1/(e^{\beta\omega}-1)$ by

$$\mathcal{R}^2(\omega) = \frac{1 + 2n(\omega)}{2\omega} - \frac{1}{\beta\omega^2},$$

giving

$$\mathcal{R}^2(\omega) = \frac{1}{2\omega} \left[ \coth \left( \frac{\beta\omega}{2} \right) - \frac{2}{\beta\omega} \right]$$

### Fermi function
Via the 'Fermi pole function', which is related to the Fermi function $f(\omega) = 1/(e^{\beta\omega}+1)$ by

$$\mathcal{F}(\omega) = \frac{1 - 2f(\omega)}{2\omega},$$

giving

$$
\mathcal{F}(\omega) = \frac{1}{2\omega}
\tanh\left(\frac{\beta\omega}{2}\right)
$$

These are both approximated in the form:

$$
K(\omega) = k_0 + \sum_{n=1}^N \frac{k_n}{\omega^2 + \eta_n^2}
$$

where the coefficients $(k_n, \eta_n)$ are obtained via rational approximation.

## Files

```text
├── convrg_BCF.py   # TCFConvergence: fits each method with increasing K until the TCF error hits a target
├── PyiA4.py        # iA4Decomposition: the iA4 fit of the Bose / Fermi thermal function
├── Bose_BCF.py     # BoseBCF: exact and decomposed BCFs for a bosonic bath
├── Fermi_BCF.py    # FermiBCF: exact and decomposed BCFs for a fermionic bath (incl. Dan et al. AAA)
├── utils/          # weighted AAA, VarPro, Padé and other helpers
├── example.py      # minimal example
└── script.py       # stand-alone benchmark for a semicircular bosonic bath
```

## Usage

Give J(ω) by its poles and residues in the upper half plane, then converge one or more methods:

```python
from convrg_BCF import TCFConvergence

conv = TCFConvergence(beta=1000, distribution='Bose',
                      Jw_pos_poles=[1j], Jw_pos_residues=[0.5])
conv.run_multiple(methods=['ia4', 'vpaaa'], target_tol=1e-3)
conv.print_summary()
conv.save_all()          # bath expansions, error histories and plots
```

Methods: `ia4`, `unweighted_ia4`, `aaa`, `vpaaa`, `pade` (Bose only), `matsubara`.
The frequency grid is set automatically (`automatic_gridspec`).

To get only the iA4 decomposition of the thermal function:

```python
from PyiA4 import iA4Decomposition

# fermionic J(w) >= 0 for all w (not odd like a bosonic J): here a Lorentzian band centred at w = 0.
# mu enters only the Fermi function, not J.
J = lambda w: 1.0 / (w**2 + 1.0)
iA4 = iA4Decomposition(beta=1000, J_func=J, N=7, mu=0.0, distribution='Fermi')
eta_n, k_n = iA4.compute(doplot=True)
```

`python example.py` runs a short Fermi example and prints the summary table.
