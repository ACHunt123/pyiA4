from  pyA4.Bose_BCF import BoseBCF
from  pyA4.PyA4 import A4Decomposition
from scipy.interpolate import AAA as scipy_AAA
import numpy as np
import matplotlib.pyplot as plt


### Compare BCF expansion for a Debye bath: AAA vs A4
beta=1000
Ktot=7 #total num
wavefunction_method=False

# plotting array 
t_arr=np.linspace(0,20,1000)
K=Ktot-2 # as there are two non-matsubara poles

if wavefunction_method:
    Keff = Ktot*2
else:
    Keff = Ktot


# setup the Jw
Omega_D = 1
gamma_D = 0.5
lambda_D = 1
### Setup the bath
Xi_d = np.sqrt(Omega_D**2 - gamma_D**2)
Jw_pos_poles = [Xi_d + 1.j * gamma_D,  -Xi_d + 1.j * gamma_D   ]
res_val = (0.5* lambda_D * Omega_D**2) / (1.j * Xi_d)
Jw_pos_residues= [res_val, -res_val]
bcf = BoseBCF(beta=beta)
bcf.set_Jw(Jw_pos_poles, Jw_pos_residues)

### Calculate the BCF for the A4
# perform the A4 decomposition on Rg
A4decomp=A4Decomposition(beta=beta,K=K,distribution='Bose',N_support=100000,rational_decomposition_type='AAA',w_max=1000)
eta,k=A4decomp.compute(doplot=0)
bcf.set_Rg_lorentzian_form(eta,k)
kap,gam,zet = bcf.compute_bcf()
bcf_A4 = np.sum(kap[:,None]*np.exp(-gam[:,None]*t_arr[None,:]),axis=0)
print(f'number of exponentials for A4: {len(gam)}')


### Do the AAA on Sbeta on same support as for A4 then invert the thing
omega=A4decomp.support+1e-15
Sbeta=(1/np.pi)*(bcf.J(omega)*(1/np.tanh(beta*omega/2)/2 - (1/2)))
r=scipy_AAA(omega, Sbeta, max_terms=Keff+1,rtol=0)
poles,residues,approximation=r.poles(),r.residues(),r(omega)
# fourier transform back to get the AAA BCF approximation
mask=np.imag(poles)>0
poles=poles[mask]
residues=residues[mask]
bcf_AAA=np.sum(2*np.pi*1.j*residues[:,None]*np.exp(1.j*poles[:,None]*t_arr[None,:]),axis=0)
if wavefunction_method:
    effective_num_expos = len(poles)
else:
    gams=1.j*poles[:,None]
    real_freqs=poles[np.abs(np.real(poles))<1e-10]
    cmplx_freqs=poles[np.abs(np.real(poles))>1e-10]
    effective_num_expos = len(real_freqs)+2*len(cmplx_freqs)
    print(f'frequencies {gams}')
print(f'number of exponentials for AAA: {effective_num_expos}')


### Get the exact BCF 
omega=np.linspace(-1000,1000,100000)
domega = omega[1]-omega[0]
bcf_exact = (1/np.pi)*np.sum(bcf.J(omega)[:,None]*((np.cos(omega[:,None]*t_arr[None,:])/np.tanh(beta*omega[:,None]/2))/2
                  - (1.j/2)*np.sin(omega[:,None]*t_arr[None,:])) ,axis=0)*domega

### plotting
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
# --- Top Axis: Real Part ---
ax1.plot(t_arr, np.real(bcf_exact), label='exact', linestyle=':', color='black', linewidth=2.5)
ax1.plot(t_arr, np.real(bcf_A4), label='A4', color='red', alpha=0.8)
ax1.plot(t_arr, np.real(bcf_AAA), label='AAA', color='green', alpha=0.8)

ax1.set_ylabel('Re[C(t)]')
ax1.set_title('Bath Correlation Function')
ax1.axhline(0, color='gray', linestyle='--', alpha=0.5) # Optional: adds a zero baseline
ax1.legend()

# --- Bottom Axis: Imaginary Part ---
ax2.plot(t_arr, np.imag(bcf_exact), label='im exact', linestyle=':', color='black', linewidth=2.5)
ax2.plot(t_arr, np.imag(bcf_A4), label='im A4', color='red', alpha=0.8)
ax2.plot(t_arr, np.imag(bcf_AAA), label='im AAA', color='green', alpha=0.8)

ax2.set_ylabel('Im[C(t)]')
ax2.set_xlabel('Time (t)')
ax2.axhline(0, color='gray', linestyle='--', alpha=0.5)
ax2.legend()

# Adjust spacing so labels don't overlap
plt.tight_layout()
plt.show()
