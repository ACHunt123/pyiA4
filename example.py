from convrg_BCF import TCFConvergence

## general params
beta=10
distribution=['Fermi','Bose'][0]
mu=0
methods = ['ia4','aaa']
target_tol        = 1e-3   

## setup the J(w) for each distribution (they have different symetries)
if distribution=='Fermi':
    Gamma = 2.0  
    W = 2.0      
    mu_0 = mu
    Jw_pos_poles = [mu_0 + 1.j * W]
    Jw_pos_residues = [-0.5j * Gamma * W]
elif distribution == 'Bose':
    Jw_pos_poles = [1.j]
    Jw_pos_residues = [1/2]

# setup object for convergence
conv = TCFConvergence(beta=beta,mu=mu,quiet=True,
                    Jw_pos_residues=Jw_pos_residues,
                    Jw_pos_poles=Jw_pos_poles,
                    distribution=distribution)
# go time
conv.run_multiple(methods=methods, target_tol=target_tol)

# Only print the final summary table
conv.print_summary()
# conv.save_all(show=True)