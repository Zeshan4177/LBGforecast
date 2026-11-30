import jax
# jax >= 0.4.25 exposes the config object on the top-level module
try:
    from jax.config import config
except ModuleNotFoundError:
    config = jax.config
config.update("jax_enable_x64", True)

import numpy as np
import scipy.linalg
import jax.numpy as jnp
import jax_cosmo as jc
from jax_cosmo import Cosmology
from jax import jacfwd
from functools import partial


from lbg_forecast.angular_power import cl_theory_CMB
from lbg_forecast.angular_power import cl_data_CMB
from lbg_forecast.angular_power import cl_data_CMB_nagaraj
from lbg_forecast.angular_power import compare_cls
from lbg_forecast.angular_power import define_cosmo
from lbg_forecast.angular_power import pk
from lbg_forecast.angular_power import pk_lin
from lbg_forecast.angular_power import z_eff

from lbg_forecast.modified_likelihood import gaussian_log_likelihood
from lbg_forecast.modified_likelihood import marginalised_log_likelihood
import lbg_forecast.utils as utils


# Tracer order of the probes in cl_theory_CMB: u, g, r dropouts, then CMB lensing (k = kappa).
# The C_ells follow jax_cosmo's ordering, (i, j) for i <= j, so the data vector is
# [ncls, nell] flattened spectrum-major, and the data covariance uses the same layout.
TRACERS = ("u", "g", "r", "k")
CL_NAMES = tuple(TRACERS[i] + TRACERS[j]
                 for i in range(len(TRACERS)) for j in range(i, len(TRACERS)))
# ('uu', 'ug', 'ur', 'uk', 'gg', 'gr', 'gk', 'rr', 'rk', 'kk')

# Named subsets of C_ells for the Fisher forecast (see select_cls)
CL_SUBSETS = {
    "all":        CL_NAMES,
    "tracers":    ("uu", "ug", "ur", "gg", "gr", "rr"),    # galaxy clustering only
    "cmb_cross":  ("uk", "gk", "rk"),                      # galaxy x CMB lensing only
    "cmb":        ("uk", "gk", "rk", "kk"),                # cross + CMB lensing auto
    "no_kk":      tuple(c for c in CL_NAMES if c != "kk"),
    "autos":      ("uu", "gg", "rr", "kk"),
    "gal_autos":  ("uu", "gg", "rr"),
    "crosses":    tuple(c for c in CL_NAMES if c[0] != c[1]),
    "gal_crosses": ("ug", "ur", "gr"),
}


def _cl_index(c):
    """Index into CL_NAMES of one spectrum, given as an int or a name like 'gk' (order free)"""
    if isinstance(c, (int, jnp.integer)) and not isinstance(c, bool):
        if not 0 <= int(c) < len(CL_NAMES):
            raise ValueError(f"C_ell index {c} out of range 0..{len(CL_NAMES) - 1}")
        return int(c)
    name = str(c).lower().replace("kappa", "k")
    for pair in (name, name[::-1]):
        if pair in CL_NAMES:
            return CL_NAMES.index(pair)
    raise ValueError(f"Unknown C_ell '{c}', options are {CL_NAMES} or subsets {tuple(CL_SUBSETS)}")


def select_cls(cls=None):
    """
    Resolve a C_ell selection into sorted indices of CL_NAMES.

    cls - None or "all" for every spectrum, a subset name from CL_SUBSETS
          (e.g. "tracers", "cmb_cross"), or an iterable mixing spectrum names
          ("ug", "gk", ...; 'k' is CMB lensing, tracer order doesn't matter),
          integer indices into CL_NAMES, and subset names.
    """
    if cls is None:
        cls = "all"
    if isinstance(cls, (str, int, jnp.integer)):
        cls = [cls]
    idx = set()
    for c in cls:
        if isinstance(c, str) and c in CL_SUBSETS:
            idx.update(CL_NAMES.index(n) for n in CL_SUBSETS[c])
        else:
            idx.add(_cl_index(c))
    if not idx:
        raise ValueError("Empty C_ell selection")
    return sorted(idx)


def cl_data_indices(cls, nell):
    """Indices into the flattened [ncls * nell] data vector for the selected C_ells"""
    idx = jnp.array(select_cls(cls))
    return (idx[:, None] * nell + jnp.arange(nell)[None, :]).ravel()


@jax.jit
def _nz_jvp_chunk(cosmo, nz_params, bias_params, ell, ndens, red, tangents):
    """Derivative of cl_theory_CMB along each row of tangents, shape [ntangents, ndata]"""

    def cl_nz(nz):
        return cl_theory_CMB(cosmo, nz, bias_params, ell, ndens, red)

    return jax.vmap(lambda t: jax.jvp(cl_nz, (nz_params,), (t,))[1])(tangents)


def nz_jacobian(cosmo, nz_params, bias_params, ell, ndens, red, chunk_size=5):
    """
    Jacobian of cl_theory_CMB w.r.t. nz_params, same as jacfwd(cl_theory_CMB, argnums=1),
    but only chunk_size tangent directions are pushed through the cls at a time.
    The PNG term makes the density kernel ell dependent, so jacfwd over all the
    PCA coefficients at once needs several GB of GPU memory.
    """
    n = nz_params.shape[0]
    # pad the basis with zero tangents so every chunk has the same shape (one compilation)
    n_chunks = -(-n // chunk_size)
    basis = jnp.zeros((n_chunks * chunk_size, n), dtype=nz_params.dtype)
    basis = basis.at[jnp.arange(n), jnp.arange(n)].set(1.0)

    columns = [
        _nz_jvp_chunk(cosmo, nz_params, bias_params, ell, ndens, red,
                      basis[i * chunk_size : (i + 1) * chunk_size])
        for i in range(n_chunks)
    ]
    # jacobian is [ndata, nparams]
    return jnp.concatenate(columns, axis=0)[:n].T


def param_jacobian(fun, params, chunk_size=3):
    """
    Jacobian of fun w.r.t. params, same as jacfwd(fun)(params), but only chunk_size
    tangent directions are pushed through the cls at a time (see nz_jacobian).
    The growth factor ODE in the interloper bias makes jacfwd over all the
    parameters at once run out of GPU memory.
    """
    params = jnp.asarray(params, dtype=jnp.float64)
    n = params.shape[0]
    n_chunks = -(-n // chunk_size)
    basis = jnp.zeros((n_chunks * chunk_size, n), dtype=params.dtype)
    basis = basis.at[jnp.arange(n), jnp.arange(n)].set(1.0)

    # every chunk has the same shape, so this compiles once
    jvp_chunk = jax.jit(lambda tangents: jax.vmap(lambda t: jax.jvp(fun, (params,), (t,))[1])(tangents))

    columns = [jvp_chunk(basis[i * chunk_size : (i + 1) * chunk_size]) for i in range(n_chunks)]
    # jacobian is [ndata, nparams]
    return jnp.concatenate(columns, axis=0)[:n].T


class Likelihood:
    def __init__(self, path, n_override=None, mismatch_nag=None, override_seed=None, no_noise=False):
        """
        P - N(z) covariance of PCA parameters
        C - Data covariance (includes cosmic variance + cut sky)
        ----------------------------------------------------------
        _mean_vec_u, _mean_vec_g, _mean_vec_r - mean of pca coefficients
        _cov_u, _cov_g, _cov_r - covariance matrix of pca coefficients

        """
        print("Initialising likelihood")

        self._mean_vec_u = jnp.load(path+"/4pca_data/npca_means_u.npy")
        self._mean_vec_g = jnp.load(path+"/4pca_data/npca_means_g.npy")
        self._mean_vec_r = jnp.load(path+"/4pca_data/npca_means_r.npy")

        self._cov_u = jnp.load(path+"/4pca_data/npca_cov_u.npy")
        self._cov_g = jnp.load(path+"/4pca_data/npca_cov_g.npy")
        self._cov_r = jnp.load(path+"/4pca_data/npca_cov_r.npy")

        if(mismatch_nag is not None):
            '''Data has nag dust, theory has popcosmos dust'''
            self._mean_vec_u_pop = jnp.load(path+"/4pca_data/npca_means_u.npy")
            self._mean_vec_g_pop = jnp.load(path+"/4pca_data/npca_means_g.npy")
            self._mean_vec_r_pop = jnp.load(path+"/4pca_data/npca_means_r.npy")

            self._cov_u_pop = jnp.load(path+"/4pca_data/npca_cov_u.npy")
            self._cov_g_pop = jnp.load(path+"/4pca_data/npca_cov_g.npy")
            self._cov_r_pop = jnp.load(path+"/4pca_data/npca_cov_r.npy")

            self.nz_params_mean_pop = jnp.hstack(
                (self._mean_vec_u_pop, self._mean_vec_g_pop, self._mean_vec_r_pop)
            )

            self._mean_vec_u = jnp.load(path+"/4pca_data/npca_means_u_nag.npy")
            self._mean_vec_g = jnp.load(path+"/4pca_data/npca_means_g_nag.npy")
            self._mean_vec_r = jnp.load(path+"/4pca_data/npca_means_r_nag.npy")

            self._cov_u = jnp.load(path+"/4pca_data/npca_cov_u_nag.npy")
            self._cov_g = jnp.load(path+"/4pca_data/npca_cov_g_nag.npy")
            self._cov_r = jnp.load(path+"/4pca_data/npca_cov_r_nag.npy")

        self._npca = len(self._mean_vec_u)

        zero_block = jnp.zeros((self._npca, self._npca))
        self.P = jnp.block(
            [
                [self._cov_u, zero_block, zero_block],
                [zero_block, self._cov_g, zero_block],
                [zero_block, zero_block, self._cov_r],
            ]
        )
        self._inv_P = jnp.linalg.inv(self.P)

        self._ell = jnp.arange(200, 1000, 1)
        self._fsky = 0.35
        seed = 100
        if(override_seed is not None):
            seed = override_seed

        self.b_lbg = 3.585/(1+3.585)

        self.nz_params_mean = jnp.hstack(
            (self._mean_vec_u, self._mean_vec_g, self._mean_vec_r)
        )

        self.nden_u = 8000/utils.DEG2_TO_ARCMIN2
        self.nden_g = 14000/utils.DEG2_TO_ARCMIN2
        self.nden_r = 1100/utils.DEG2_TO_ARCMIN2

        if n_override is not None:
            if n_override == 'max':
                self.nden_u = 10000/utils.DEG2_TO_ARCMIN2
                self.nden_g = 18000/utils.DEG2_TO_ARCMIN2
                self.nden_r = 1900/utils.DEG2_TO_ARCMIN2

            if n_override == 'min':
                self.nden_u = 6000/utils.DEG2_TO_ARCMIN2
                self.nden_g = 10000/utils.DEG2_TO_ARCMIN2
                self.nden_r = 300/utils.DEG2_TO_ARCMIN2

        self.ndens = jnp.array([self.nden_u, self.nden_g, self.nden_r])

        # growth_bias_I: b(z) = b_0*(1+z)/(1+z_eff) for LBGs, b_I/D(z) for interlopers (z<1.5)
        # b_0 is the bias at the effective redshift of the u, g, r dropouts,
        # z_eff is fixed at the fiducial (mean) n(z) and is not varied.
        # b_I is the constant clustering (Balmer break) interloper amplitude. The interlopers
        # are the same physical population whichever dropout selection they leak into, so a
        # single b_I is shared by all three samples. The interloper bias is b_I/D(z), so
        # b_I = 1.4*D(0.8) = 1.4*(2/3) = 0.933 gives an interloper bias of 1.4 at z = 0.8
        #self._z_eff = z_eff(self.nz_params_mean, self.ndens)
        self._z_eff_u, self._z_eff_g, self._z_eff_r = z_eff(define_cosmo(), self.nz_params_mean, self.ndens)
        self._b_lbg_u = 3.0
        self._b_lbg_g = 4.0
        self._b_lbg_r = 5.0
        self._b_I = 0.933
        self._f_NL = 0.0

        # [b_0_u, b_0_g, b_0_r, b_I, z_eff_u, z_eff_g, z_eff_r, f_NL],
        # the z_eff are not free
        self._bias_params = jnp.array([self._b_lbg_u,
                                       self._b_lbg_g,
                                       self._b_lbg_r,
                                       self._b_I,
                                       self._z_eff_u,
                                       self._z_eff_g,
                                       self._z_eff_r,
                                       self._f_NL
        ])

        self._cosmo_fid = define_cosmo()

        _o_m = self._cosmo_fid.Omega_c + self._cosmo_fid.Omega_b
        _s8 = self._cosmo_fid.sigma8*jnp.sqrt(_o_m/0.3)

        self._derived_params = jnp.array([_o_m, _s8])

        # Generate mock data
        if(mismatch_nag is not None):
            mean_cl, covmat = cl_data_CMB_nagaraj(
                self._cosmo_fid,
                self.nz_params_mean,
                self._bias_params,
                self._ell,
                self._fsky,
                self.ndens,
                seed
            )
        else:
            mean_cl, covmat = cl_data_CMB(
            self._cosmo_fid,
            self.nz_params_mean,
            self._bias_params,
            self._ell,
            self._fsky,
            self.ndens,
            seed
            )

        self.cl_mean = mean_cl
        if(no_noise==True):
            self.cl_mean = cl_theory_CMB(self._cosmo_fid, self.nz_params_mean, self._bias_params, self._ell, self.ndens, red=1.0)

        # data covariance
        self.C = covmat
        self._inv_C = jnp.linalg.inv(self.C)
        self.det_C = jnp.linalg.det(self.C)

        # jacobian #need to change if you want uncertanties with nagaraj
        self._jacobian = nz_jacobian
        self.T = self._jacobian(self._cosmo_fid, self.nz_params_mean,
                                 self._bias_params, self._ell, self.ndens, 1.0)
        
        self.Cm = self.C + self.T @ self.P @ self.T.T

        print("Initialisation Complete")

    def mu_vec_ww(self, params, red=1.0):
        """Reduced theory vector for fisher forecast"""

        ####Stuff for W&W (convert z=2.6 sigma8 to z=0.0)
        norm_diff = pk_lin(self._cosmo_fid, 1/8, 0.0)/pk_lin(self._cosmo_fid, 1/8, 2.6)
        ####
        cosmo_obj = jc.Planck15(sigma8=params[0]*jnp.sqrt(norm_diff))
        bias_params = self._bias_params
        # only b_0_u is varied; the interloper amplitude b_I stays at its fiducial value
        bias_params = bias_params.at[0].set(params[1])
        nz_params = self.nz_params_mean
    
        return cl_theory_CMB(cosmo_obj, nz_params, bias_params, self._ell, self.ndens, red=red)
    
    def mu_vec_sig(self, params):
        """Reduced theory vector for fisher forecast"""

        ####Stuff for W&W (convert z=2.6 sigma8 to z=0.0)
        norm_diff = pk_lin(self._cosmo_fid, 1/8, 0.0)/pk_lin(self._cosmo_fid, 1/8, 2.6)
        ####
        cosmo_obj = jc.Planck15(sigma8=params[0]*jnp.sqrt(norm_diff))
        bias_params = self._bias_params
        # only b_0_u is varied; the interloper amplitude b_I stays at its fiducial value
        bias_params = bias_params.at[0].set(params[1])
        nz_params = self.nz_params_mean
    
        return cl_theory_CMB(cosmo_obj, nz_params, bias_params, self._ell, self.ndens, red=1.0)
    
    def mu_vec(self, params, red=1.0):
        """Reduced theory vector for fisher forecast

        params = [sigma8, Omega_c, Omega_b, h, n_s, b_0_u, b_0_g, b_0_r, b_I, f_NL]
        """

        cosmo_obj = jc.Planck15(sigma8=params[0],
                                Omega_c=params[1],
                                Omega_b=params[2],
                                h=params[3],
                                n_s=params[4])

        bias_params = self._bias_params
        bias_params = bias_params.at[0].set(params[5])    # b_0_u
        bias_params = bias_params.at[1].set(params[6])    # b_0_g
        bias_params = bias_params.at[2].set(params[7])    # b_0_r
        bias_params = bias_params.at[3].set(params[8])    # b_I
        bias_params = bias_params.at[7].set(params[9])    # f_NL
        nz_params = self.nz_params_mean
    
        return cl_theory_CMB(cosmo_obj, nz_params, bias_params, self._ell, self.ndens, red=red)
    
    def mu_vec_nag(self, params):
        """Reduced theory vector for fisher forecast
        USE ONLY WITH mismatch_nag=True"""

        cosmo_obj = jc.Planck15(sigma8=params[0],
                                Omega_c=params[1],
                                Omega_b=params[2],
                                h=params[3],
                                n_s=params[4])

        bias_params = self._bias_params
        bias_params = bias_params.at[0].set(params[5])    # b_0_u
        bias_params = bias_params.at[1].set(params[6])    # b_0_g
        bias_params = bias_params.at[2].set(params[7])    # b_0_r
        bias_params = bias_params.at[3].set(params[8])    # b_I
        bias_params = bias_params.at[7].set(params[9])    # f_NL
        nz_params = self.nz_params_mean_pop
    
        return cl_theory_CMB(cosmo_obj, nz_params, bias_params, self._ell, self.ndens, red=1.0)
    
    def mu_vec_deriv(self, params, red=1.0):
        """Reduced theory vector for fisher forecast

        params = [Omega_m, S8, Omega_b, h, n_s, b_0_u, b_0_g, b_0_r, b_I, f_NL]
        """

        o_m = params[0]
        s8 = params[1]

        cosmo_obj = jc.Planck15(sigma8=s8/jnp.sqrt(o_m/0.3),
                                Omega_c=o_m-params[2],
                                Omega_b=params[2],
                                h=params[3],
                                n_s=params[4])

        bias_params = self._bias_params
        bias_params = bias_params.at[0].set(params[5])    # b_0_u
        bias_params = bias_params.at[1].set(params[6])    # b_0_g
        bias_params = bias_params.at[2].set(params[7])    # b_0_r
        bias_params = bias_params.at[3].set(params[8])    # b_I
        bias_params = bias_params.at[7].set(params[9])    # f_NL
        nz_params = self.nz_params_mean
    
        return cl_theory_CMB(cosmo_obj, nz_params, bias_params, self._ell, self.ndens, red=red)

    def logL(self, params):
        """marginalised likelihood"""

        cosmo_obj = jc.Planck15(sigma8=params[0],
                        Omega_c=params[1],
                        Omega_b=params[2],
                        h=params[3],
                        n_s=params[4])

        bias_params = self._bias_params
        bias_params = bias_params.at[0].set(params[5])    # b_0_u
        bias_params = bias_params.at[1].set(params[6])    # b_0_g
        bias_params = bias_params.at[2].set(params[7])    # b_0_r
        bias_params = bias_params.at[3].set(params[8])    # b_I
        bias_params = bias_params.at[7].set(params[9])    # f_NL

        nz_params = self.nz_params_mean

        T = self.T
        C = self.C
        P = self.P

        t = cl_theory_CMB(cosmo_obj, nz_params, bias_params, self._ell)
        c = self.cl_mean

        return marginalised_log_likelihood(c, t, C, P, T)

    
    def _fisher(self, mu_fun, cov, params, cls=None):
        """
        F = J^T C^-1 J using only the selected C_ells (see select_cls).
        The jacobian rows and the covariance sub-block are selected *before* inverting,
        which is the correct Gaussian likelihood for the reduced data vector
        (taking a sub-block of the full inverse covariance would not be).
        """
        return self._fisher_from_jac(param_jacobian(mu_fun, params), cov, cls)

    def _fisher_from_jac(self, dmudp, cov, cls=None):
        # Done on the CPU: with several Likelihoods in memory the GPU has no room left to
        # copy and factorise an [8000, 8000] covariance. cov is copied over one spectrum
        # (block of rows) at a time, because np.asarray(cov) would keep a host copy alive.
        nell = len(self._ell)
        rows = np.asarray(cl_data_indices(cls, nell))
        cov_sub = np.concatenate([np.asarray(cov[i * nell : (i + 1) * nell])[:, rows]
                                  for i in select_cls(cls)])
        dmudp = np.asarray(dmudp)[rows]
        factor = scipy.linalg.cho_factor(cov_sub, overwrite_a=True)
        return jnp.asarray(dmudp.T @ scipy.linalg.cho_solve(factor, dmudp))

    def fisher_subsets(self, params, subsets, red=1.0, marg=True):
        """
        Fisher matrices for several C_ell selections, computing the (expensive)
        jacobian only once. subsets is a dict {label: cls} or a list of cls (each
        anything select_cls accepts). marg=True uses the N(z)-marginalised covariance Cm,
        False the fixed N(z) covariance C. Returns {label: F}.
        """
        if not isinstance(subsets, dict):
            subsets = {str(s): s for s in subsets}
        dmudp = param_jacobian(partial(self.mu_vec, red=red), params)
        cov = self.Cm if marg else self.C
        return {label: self._fisher_from_jac(dmudp, cov, cls) for label, cls in subsets.items()}

    def fisher(self, params, red=1.0, cls=None):
        """Fisher matrix with fixed N(z). cls selects the C_ells used, see select_cls"""
        return self._fisher(partial(self.mu_vec, red=red), self.C, params, cls)

    def fisher_marg(self, params, red=1.0, cls=None):
        """Fisher matrix with marginalised N(z). cls selects the C_ells used, see select_cls"""
        return self._fisher(partial(self.mu_vec, red=red), self.Cm, params, cls)

    def fisher_deriv(self, params, red=1.0, cls=None):
        return self._fisher(partial(self.mu_vec_deriv, red=red), self.C, params, cls)

    def fisher_marg_deriv(self, params, red=1.0, cls=None):
        return self._fisher(partial(self.mu_vec_deriv, red=red), self.Cm, params, cls)

    def fisher_ww(self, params, red=1.0, cls=None):
        return self._fisher(partial(self.mu_vec_ww, red=red), self.C, params, cls)

    def fisher_sig(self, params, cls=None):
        return self._fisher(self.mu_vec_ww, self.C, params, cls)

    def plot_data_cls(self):
        """Plot mock data used for inference that was initalised with class"""

        # data initilaised in lhood
        data_cl = self.cl_mean

        # theory vector evaluated at mean redshift distribution
        nz_params = self.nz_params_mean
        cosmo = self._cosmo_fid
        bias_params = self._bias_params
        theory_cl = cl_theory_CMB(cosmo, nz_params, bias_params, self._ell, self.ndens)

        # plot together
        compare_cls(data_cl, theory_cl, self._ell, figure_size=(15, 10), fontsize=18, ncls=4)
