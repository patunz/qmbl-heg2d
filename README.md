# qmbl-heg2d

A Slater-Jastrow-backflow variational state for the two-dimensional electron gas, written for
[QMBL: Open Problems](https://github.com/quantum-many-body-leaderboard/open-problems) and scored with
the QMBL [verifier](https://github.com/quantum-many-body-leaderboard/verifier).

| file | what |
|---|---|
| `state.py` | the state, in the verifier's `jax:` contract: `build(instance)` returns `apply_fn(params, x) -> (sign, log|psi|)` |
| `train.py` | VMC optimisation by stochastic reconfiguration; its local energy uses the verifier's Ewald sum and forward-Laplacian kinetic energy (`qrec_verify/continuum.py`) |
| `params.npz` | the optimised parameters for `HEG2D/square_26_P_13_13_1` (N = 26, 13 up and 13 down, rs = 1, square cell, Gamma twist) |
| `results/square_26_P_13_13_1/` | training log, our own measurement, two verifier scores and their combination, `logpsi-check` |

## The state

psi(R) = exp(J(R)) det[phi_k(y_i)]_up det[phi_k(y_i)]_dn, with real plane-wave orbitals (1, cos k.y, sin k.y) over
the closed shell of each spin, evaluated at backflow coordinates y_i = r_i + sum_j eta(r_ij) d_ij (d_ij the minimum
image). J is a pair term u(r_ij) plus a plane-wave term on the first four shells of G. u and eta are polynomials
times (r - L/2)^3 for r < L/2 and zero beyond, separately for parallel and antiparallel spins, so both are C^2 and
only the nearest image enters; u satisfies the 2D cusp conditions. 36 parameters.

## Result

On `HEG2D/square_26_P_13_13_1`, `op_verify.py score` (verifier at 382be16, two seeds, 65,536 samples each) gives
-0.196164(88) and -0.196040(87) hartree per electron, combined -0.196101(62), against QMBL's best variational value
-0.185(5) (Tanatar and Ceperley, 1989). The result agrees within errors with the fixed-node backflow DMC energy
-0.1961 listed by QMBL as a projected estimate.

## Reproduce

    git clone https://github.com/quantum-many-body-leaderboard/verifier && (cd verifier && git checkout 382be16)
    pip install -r verifier/requirements.txt "jax[cuda12]==0.8.3"
    python train.py --instance-file instance.json --verifier verifier --out run --iters 2000 --measure 1000

`instance.json` is https://qmbl.org/api/i/HEG2D/square_26_P_13_13_1.json. About 7 minutes on one A100.

The work was done by an AI system (Claude Opus 5.5 in Claude Code) with a person approving the target, the compute
and the publication. Apache-2.0.
