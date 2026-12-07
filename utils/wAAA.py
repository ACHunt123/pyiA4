import numpy as np

from scipy.linalg import svd, eigvals

 

class WeightedAAA:
    """
    AAA rational approximation with weighting.
    Written to mimic the scipy frontend
    """
    def __init__(self, z, F, weights=None, rtol=1e-13, mmax=100):
        """
        Fits a rational function R(z) to data F at points z.

        Parameters:
        z       : Array of sample points (frequencies).
        F       : Array of function values (spectral density J(w)).
        weights : Optional array of weights. Higher weight = algorithm tries harder here.
        rtol    : Relative error tolerance to stop the algorithm.
        mmax    : Maximum number of poles (support points) to allow.
        """

        # Standardize inputs to complex arrays (required for AAA math)
        self.z = np.atleast_1d(z).astype(complex)
        self.F = np.atleast_1d(F).astype(complex)
        M = len(self.z)

        # Initialize weights (default is all 1s - equal priority everywhere)
        if weights is None:
            self.weights = np.ones(M, dtype=float)
        else:
            self.weights = np.atleast_1d(np.real(weights)).astype(float)

        # Internal barycentric storage
        self.z_supp = []  # Support points
        self.f_supp = []  # Function values at support points
        self.w_bary = []  # Barycentric weights

        # Track which points haven't been selected yet
        active_idx = list(range(M))
        R = np.full(M, np.mean(self.F), dtype=complex)
        # Normalization factor for relative tolerance
        F_norm = np.max(np.abs(self.F * self.weights))

        # CORE AAA LOOP
        for m in range(mmax):
            # Find the point with the maximum WEIGHTED error
            errors = np.abs(self.weights[active_idx] * (self.F[active_idx] - R[active_idx]))

            max_err_idx_in_active = np.argmax(errors)
            max_err_idx = active_idx[max_err_idx_in_active]
            max_err = errors[max_err_idx_in_active]

            # Check convergence
            if max_err <= rtol * F_norm:
                break

            # Move worst point into support arrays
            self.z_supp.append(self.z[max_err_idx])
            self.f_supp.append(self.F[max_err_idx])
            active_idx.pop(max_err_idx_in_active)  # Remove from active search pool

            # Update Cauchy matrix: C_{ij} = 1 / (z_active_i - z_supp_j)
            C = np.zeros((len(active_idx), m + 1), dtype=complex)
            for j in range(m + 1):
                C[:, j] = 1.0 / (self.z[active_idx] - self.z_supp[j])

            # Form the Loewner matrix A
            # Weights directly scale the rows
            A = np.zeros((len(active_idx), m + 1), dtype=complex)
            for j in range(m + 1):
                A[:, j] = self.weights[active_idx] * C[:, j] * (self.F[active_idx] - self.f_supp[j])

            # Solve SVD to find the new barycentric weights
            # The weights are the right singular vector corresponding to the smallest singular value
            _, _, Vh = svd(A, full_matrices=False)
            self.w_bary = Vh[-1, :].conj()

            # Update the global approximation R for the next error check
            N = C @ (self.w_bary * self.f_supp)
            D = C @ self.w_bary
            R[active_idx] = N / D
            R[max_err_idx] = self.F[max_err_idx] # The support point is fit exactly


        # Convert lists to arrays for final math
        self.z_supp = np.array(self.z_supp)
        self.f_supp = np.array(self.f_supp)

        # Automatically extract poles and residues
        self._calculate_poles_and_residues()


    def _calculate_poles_and_residues(self):
        """Extracts the poles and residues from the barycentric form."""
        m = len(self.z_supp)

        # Find Poles via Generalized Eigenvalue Problem
        E = np.zeros((m + 1, m + 1), dtype=complex)
        B = np.zeros((m + 1, m + 1), dtype=complex)

        for i in range(m):
            E[i, i] = self.z_supp[i]
            E[i, m] = 1.0
            E[m, i] = self.w_bary[i]
            B[i, i] = 1.0

        eigvals_raw = eigvals(E, B)

        # Filter out "infinite" eigenvalues caused by the empty row in B (threshold relative to the data scale)
        scale = max(1.0, np.max(np.abs(self.z_supp), initial=0.0))
        valid_idx = np.isfinite(eigvals_raw) & (np.abs(eigvals_raw) < 1e14 * scale)
        self._poles = eigvals_raw[valid_idx]

        # Calculate Residues: r_k = N(p_k) / D'(p_k)
        self._residues = np.zeros(len(self._poles), dtype=complex)
        for i, p in enumerate(self._poles):
            diff = p - self.z_supp
            N_p = np.sum(self.w_bary * self.f_supp / diff)
            D_prime_p = -np.sum(self.w_bary / (diff**2))
            self._residues[i] = N_p / D_prime_p


    # ==========================================
    # PUBLIC INTERFACE (Mimics scipy_AAA)
    # ==========================================
    def poles(self):
        return self._poles
    
    def residues(self):
        return self._residues
    
    def __call__(self, z_eval):
        """Evaluates the fitted rational function at new frequencies."""
        z_eval = np.atleast_1d(z_eval).astype(complex)
        # Vectorised barycentric evaluation; support points are fit exactly
        diff = z_eval[:, None] - self.z_supp[None, :]
        on_supp = diff == 0
        with np.errstate(divide='ignore', invalid='ignore'):
            C = 1.0 / diff
            res = (C @ (self.w_bary * self.f_supp)) / (C @ self.w_bary)
        rows, cols = np.nonzero(on_supp)
        res[rows] = self.f_supp[cols]
        # If input was real, clean up microscopic imaginary artifacts
        if np.isrealobj(z_eval) or all(np.isreal(ze) for ze in z_eval):
            res = np.real(res)
        return res[0] if res.size == 1 else res