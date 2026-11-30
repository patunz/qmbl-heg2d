# Slater-Jastrow-backflow state for QMBL's 2D electron gas (HEG2D, square cell, Gamma twist).
# Apache-2.0.
#
# Contract (QMBL verifier, `--state jax:state.py:build`): build(instance) returns
# apply_fn(params, x) with x float64 of shape (batch, N * 2), Cartesian positions in bohr, the
# N_up spin-up electrons first; it returns (sign, log|psi|), both of shape (batch,).
#
# psi(R) = exp(J(R)) det[phi_k(y_i)]_up det[phi_k(y_i)]_dn
#   y_i  = r_i + sum_{j != i} eta_{s_i s_j}(r_ij) d_ij            (backflow, d_ij minimum image)
#   J    = sum_{i<j} u_{s_i s_j}(r_ij) + sum_{i<j} sum_s p_s sum_{G in shell s} cos(G . d_ij)
#   phi  = 1, cos(k . y), sin(k . y) for the closed-shell k of each spin (real orbitals).
# u and eta carry the factor (r - Lc)^3 for r < Lc = L / 2 and vanish beyond, so both are C^2 and
# only the nearest image enters: psi is periodic under r_i -> r_i + L e, antisymmetric within a
# spin. u satisfies the 2D Kato cusps: du/dr(0) = 1 (antiparallel), 1/3 (parallel).

import numpy as np
import jax
import jax.numpy as jnp

N_U = 8      # polynomial terms in u (per spin channel)
N_ETA = 8    # polynomial terms in eta (per spin channel)
N_P = 4      # shells of G in the plane-wave Jastrow


def geometry(instance):
    if instance["model"] != "HEG2D" or instance["lattice"] != "square":
        raise ValueError("this state is written for HEG2D on the square cell")
    p = instance["params"]
    if p.get("twist", "Gamma") != "Gamma":
        raise ValueError("Gamma twist only")
    n_up, n_dn, rs = int(p["N_up"]), int(p["N_dn"]), float(p["rs"])
    L = np.sqrt((n_up + n_dn) * np.pi) * rs
    return n_up, n_dn, L


def _closed_shell(ns, L):
    """The ns lowest |k|^2 of 2 pi / L * Z^2 as (k0 present, half-set of +-k pairs)."""
    m = np.array([(a, b) for a in range(-8, 9) for b in range(-8, 9)])
    e = np.sum(m ** 2, 1)
    order = np.lexsort((m[:, 1], m[:, 0], e))
    m, e = m[order], e[order]
    if ns and ns < len(e) and e[ns] == e[ns - 1]:
        raise ValueError(f"{ns} electrons do not fill a closed shell")
    occ = m[:ns]
    half = [v for v in occ if (v[0] > 0) or (v[0] == 0 and v[1] > 0)]
    has0 = any((v == 0).all() for v in occ)
    assert has0 + 2 * len(half) == ns
    return np.array(half, dtype=float).reshape(-1, 2) * (2 * np.pi / L)


def _g_shells(L, n_shells):
    m = np.array([(a, b) for a in range(-6, 7) for b in range(-6, 7)])
    e = np.sum(m ** 2, 1)
    shells = sorted(set(e[e > 0].tolist()))[:n_shells]
    G = [m[e == s] * (2 * np.pi / L) for s in shells]
    return G


def init_params():
    return {
        "u_par": np.zeros(N_U), "u_anti": np.zeros(N_U),          # alpha_0, alpha_2.. (alpha_1 from cusp)
        "eta_par": np.zeros(N_ETA), "eta_anti": np.zeros(N_ETA),
        "p": np.zeros(N_P),
    }


def build(instance):
    n_up, n_dn, L = geometry(instance)
    n = n_up + n_dn
    Lc = L / 2.0
    k_up = jnp.asarray(_closed_shell(n_up, L))
    k_dn = jnp.asarray(_closed_shell(n_dn, L))
    G = [jnp.asarray(g) for g in _g_shells(L, N_P)]
    spin = np.array([0] * n_up + [1] * n_dn)
    same = jnp.asarray(spin[:, None] == spin[None, :])
    offdiag = jnp.asarray(~np.eye(n, dtype=bool))
    iu = np.triu_indices(n, 1)

    def poly_cut(r, c):
        # (r - Lc)^3 sum_l c_l r^l for r < Lc, else 0
        pw = r[..., None] ** jnp.arange(c.shape[-1])
        val = jnp.sum(c * pw, -1)
        return jnp.where(r < Lc, (r - Lc) ** 3 * val, 0.0)

    def u_coeffs(free, gamma):
        a0 = free[0]
        a1 = (3 * Lc ** 2 * a0 - gamma) / Lc ** 3
        return jnp.concatenate([free[:1], a1[None], free[1:]])

    def orbitals(y, k):
        # (n_s, n_s): columns 1, cos(k.y), sin(k.y)
        ph = y @ k.T
        cols = [jnp.ones((y.shape[0], 1)), jnp.cos(ph), jnp.sin(ph)]
        return jnp.concatenate(cols, axis=1)

    def single(params, x):
        r = x.reshape(n, 2)
        d = r[:, None, :] - r[None, :, :]
        d = d - L * jnp.round(d / L)                                # minimum image
        r2 = jnp.sum(d ** 2, -1)
        dist = jnp.sqrt(jnp.where(offdiag, r2, 1.0))                # safe at i == j
        # Jastrow
        cu_par = u_coeffs(params["u_par"], 1.0 / 3.0)
        cu_anti = u_coeffs(params["u_anti"], 1.0)
        u = jnp.where(same, poly_cut(dist, cu_par), poly_cut(dist, cu_anti))
        J = jnp.sum(u[iu])
        dp = d[iu]                                                  # (pairs, 2)
        for s, g in enumerate(G):
            J = J + params["p"][s] * jnp.sum(jnp.cos(dp @ g.T))
        # backflow
        eta = jnp.where(same, poly_cut(dist, params["eta_par"]), poly_cut(dist, params["eta_anti"]))
        eta = jnp.where(offdiag, eta, 0.0)
        y = r + jnp.sum(eta[..., None] * d, axis=1)
        s1, l1 = jnp.linalg.slogdet(orbitals(y[:n_up], k_up))
        s2, l2 = jnp.linalg.slogdet(orbitals(y[n_up:], k_dn))
        return s1 * s2, l1 + l2 + J

    def apply_fn(params, x):
        params = {k: jnp.asarray(v) for k, v in params.items()}
        return jax.vmap(lambda xi: single(params, xi))(x)

    return apply_fn
