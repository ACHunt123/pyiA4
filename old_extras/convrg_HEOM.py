# HEOM DYNAMICS!!!

    # def _system_matrices(self, zeta):
    #     p = self.params
    #     H = np.array([[-p['eps'], p['Delta']], [p['Delta'], p['eps']]], dtype=complex)
    #     q = np.array([[-1, 0], [0, 1]], dtype=complex)
    #     I = np.eye(2, dtype=complex)
    #     Vx = np.kron(q, I) - np.kron(I, q.T)
    #     Xi = -0.5 * zeta * (Vx @ Vx)
    #     return H, q, Xi

    # def _feom_run(self, C_ks, gam_ks, zeta, dt, L, rho0):
    #     """One Feom HEOM run from system density rho0. Returns (t, rho(t))."""
    #     from Feom.src.bosons.initialize.setup import Setup, SimConfig

    #     H, q, Xi = self._system_matrices(zeta)
    #     cfg = SimConfig(
    #         {'s_mat': q, 'H_mat': H},
    #         {'C_ks': np.asarray(C_ks, dtype=complex),
    #          'gam_ks': np.asarray(gam_ks, dtype=complex), 'zeta': zeta},
    #         {'dt': dt, 'tmax': self.params['tmax'], 'L': L, 'noSIA': False},
    #         {'correction_type': 'same_for_each_ADO', 'Xi': Xi},
    #     )
    #     tmp_dir = f"tmp_{uuid.uuid4().hex[:8]}"
    #     with _quiet(self.params['quiet']):
    #         sim = Setup(cfg)
    #         sim.set_initial_ADOs(np.asarray(rho0, dtype=complex), '0th')
    #         try:
    #             sim.generate_input_files(tmp_folder=tmp_dir)
    #             sim.insert_executable()
    #             sim.go(cleanup=0)
    #             t = np.asarray(sim.t_arr)
    #             rho = np.asarray(sim.rho)
    #         finally:
    #             try:
    #                 sim.safe_cleanup()
    #             except Exception:
    #                 pass
    #             shutil.rmtree(tmp_dir, ignore_errors=True)
    #     return t, rho

    # def run_heom(self, C_ks, gam_ks, zeta, dt, L):
    #     rho0 = np.array([[0, 0], [0, 1]], dtype=complex)
    #     t, rho = self._feom_run(C_ks, gam_ks, zeta, dt, L, rho0)
    #     return t, (rho[:, 1, 1] - rho[:, 0, 0]).real

    # @staticmethod
    # def _dyn_diff(t_old, y_old, t_new, y_new):
    #     y_new = np.interp(t_old, t_new, y_new)
    #     d = y_new - y_old
    #     if not np.all(np.isfinite(d)):
    #         return np.inf, np.inf
    #     return np.sqrt(np.mean(d**2)), np.max(np.abs(d))

    # def converge_dynamics(self, method, rms_tol=1e-3, max_abs_tol=5e-3,
    #                       dt_init=None, L_init=None):
    #     # Halve dt and +L until tolerance is reached
    #     if method not in self.results:
    #         raise RuntimeError(f"Run the TCF convergence for {method!r} first.")
    #     r = self.results[method]
    #     name = METHOD_LABELS[method]
    #     ctl = self.loop['heom']
    #     C, gam, zeta = r['C_ks'], r['gam_ks'], r['zeta']

    #     prev = getattr(self, '_last_heom', None)
    #     dt = dt_init if dt_init is not None else (prev[0] if prev else self.params['dt'])
    #     L = L_init if L_init is not None else (max(1, prev[1] - 1) if prev else self.params['L'])
# colourblind-safe, also distinguishable in greyscale
DYN_STYLES = {
        'aaa':       dict(label="AAA",       linestyle="-",              linewidth=1.4, color="#000000", zorder=2),
        'ia4':        dict(label="iA4",        linestyle="--",             linewidth=1.4, color="#56B4E9", zorder=3),
        'pade':      dict(label="Padé",      linestyle=(0, (3, 1, 1, 1)), linewidth=1.4, color="#CC79A7", zorder=2),
        'matsubara': dict(label="Matsubara", linestyle="-.",             linewidth=1.2, color="#0072B2", zorder=2),
    }
    #     history = []   # (stage, dt, L, rms, max)
    #     t0 = time.perf_counter()

    #     print(f"\n--- {name} HEOM: Stage 1, dt (L = {L}, W = {r['W']}) ---")
    #     t_old, sz_old = self.run_heom(C, gam, zeta, dt, L)
    #     dt_converged = False
    #     while True:
    #         test_dt = dt * 0.5
    #         if test_dt < ctl['dt_min']:
    #             print(f"  [!] dt floor ({ctl['dt_min']}) reached.")
    #             break
    #         t_new, sz_new = self.run_heom(C, gam, zeta, test_dt, L)
    #         rms, mx = self._dyn_diff(t_old, sz_old, t_new, sz_new)
    #         history.append(('dt', test_dt, L, rms, mx))
    #         print(f"[{name} dt] {dt:.4g} -> {test_dt:.4g} | RMS={rms:.3e}  max={mx:.3e}")
    #         if rms < rms_tol and mx < max_abs_tol:
    #             dt_converged = True
    #             print(f"{name}: dt converged at {dt:.4g}")
    #             break
    #         dt, t_old, sz_old = test_dt, t_new, sz_new

    #     print(f"\n--- {name} HEOM: Stage 2, L (dt = {dt:.4g}) ---")
    #     L_converged = False
    #     while True:
    #         if L >= ctl['L_max']:
    #             print(f"  [!] L ceiling ({ctl['L_max']}) reached.")
    #             break
    #         try:
    #             t_new, sz_new = self.run_heom(C, gam, zeta, dt, L + 1)
    #         except MemoryError:
    #             print(f"  [X] out of memory at L = {L + 1}.")
    #             break
    #         rms, mx = self._dyn_diff(t_old, sz_old, t_new, sz_new)
    #         history.append(('L', dt, L + 1, rms, mx))
    #         print(f"[{name} L ] {L} -> {L + 1} | RMS={rms:.3e}  max={mx:.3e}")
    #         if rms < rms_tol and mx < max_abs_tol:
    #             L_converged = True
    #             print(f"{name}: L converged at {L}")
    #             break
    #         L, t_old, sz_old = L + 1, t_new, sz_new

    #     self.rms_tol, self.max_abs_tol = rms_tol, max_abs_tol
    #     r['heom'] = {
    #         'dt': dt, 'L': L, 't': t_old, 'sz': sz_old,
    #         'rms_tol': rms_tol, 'max_abs_tol': max_abs_tol,
    #         'dt_converged': dt_converged, 'L_converged': L_converged,
    #         'history': history, 'time_seconds': time.perf_counter() - t0,
    #     }
    #     self._last_heom = (dt, L)
    #     print(f"{name} HEOM final: dt={dt:.4g} L={L} W={r['W']} "
    #           f"({r['heom']['time_seconds']:.1f} s)")
    #     return dt, L

    # def run_dynamics(self, methods=None, rms_tol=1e-3, max_abs_tol=5e-3):
    #     self.rms_tol, self.max_abs_tol = rms_tol, max_abs_tol
    #     methods = list(self.results) if methods is None else list(methods)
    #     print(f"\n{'='*14} HEOM dynamics convergence (RMS tol {rms_tol:.1e}, "
    #           f"max tol {max_abs_tol:.1e}) {'='*14}")
    #     for m in methods:
    #         self.converge_dynamics(m, rms_tol=rms_tol, max_abs_tol=max_abs_tol)
    #     return {m: self.results[m]['heom'] for m in methods}

    #  def plot_dynamics(self, save_path=None, show=True):
    #         """Converged <σ_z>(t) of each method, same look as dynamics_sim's
    #         converged_plots.pdf."""
    #         with plt.rc_context(self.PAPER_RC):
    #             fig, ax = plt.subplots(figsize=(3.4, 2.6))
    #             for m, r in self.results.items():
    #                 h = r.get('heom')
    #                 if h:
    #                     ax.plot(h['t'], h['sz'], **self.DYN_STYLES[m])
    #             ax.set_xlabel(r"$t$")
    #             ax.set_ylabel(r"$\langle \sigma_z(t) \rangle$")
    #             ax.legend(frameon=False, loc="upper right", handlelength=2.5)
    #             fig.tight_layout()
    #             if save_path:
    #                 fig.savefig(save_path, bbox_inches="tight")
    #             if show:
    #                 plt.show()
    #             else:
    #                 plt.close(fig)
    #         return fig
