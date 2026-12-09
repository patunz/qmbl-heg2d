# qmbl-heg2d

A Slater-Jastrow-backflow variational state for the electron gas in two and three dimensions, written for
[QMBL: Open Problems](https://github.com/quantum-many-body-leaderboard/open-problems) and scored with
the QMBL [verifier](https://github.com/quantum-many-body-leaderboard/verifier).

| file | what |
|---|---|
| `state.py` | the 2D state (square cell, Gamma twist), in the verifier's `jax:` contract: `build(instance)` returns `apply_fn(params, x) -> (sign, log|psi|)` |
| `state3d.py` | the same state in 3D (simple cubic cell, Gamma twist) |
| `train.py` | VMC optimisation by stochastic reconfiguration; its local energy uses the verifier's Ewald sum and forward-Laplacian kinetic energy (`qrec_verify/continuum.py`) |
| `params.npz` | the optimised parameters for `HEG2D/square_26_P_13_13_1` (our first entry, commit 43ae4d9) |
| `checkpoints/<instance>.npz` | the optimised parameters of every other instance below |
| `results/<instance>/` | training log, our own measurement, two verifier scores and their combination, the QMBL instance file, `logpsi-check` and its configurations |

## The state

psi(R) = exp(J(R)) det[phi_k(y_i)]_up det[phi_k(y_i)]_dn, with real plane-wave orbitals (1, cos k.y, sin k.y) over
the closed shell of each spin, evaluated at backflow coordinates y_i = r_i + sum_j eta(r_ij) d_ij (d_ij the minimum
image). A fully polarised gas has one determinant. J is a pair term u(r_ij) plus a plane-wave term on the first
four shells of G. u and eta are polynomials times (r - L/2)^3 for r < L/2 and zero beyond, separately for parallel
and antiparallel spins, so both are C^2 and only the nearest image enters; u satisfies the cusp conditions
(2D: 1 and 1/3; 3D: 1/2 and 1/4). 36 parameters.

Since the first entry `state.py` changed in two places, neither of which changes psi for given parameters: a fully
polarised gas skips the empty determinant, and `init_params(instance)` starts u from a repulsive pair term whose
range grows with rs. With all coefficients at zero the cusp term alone is u = gamma r (1 - 2r/L)^3, which is
attractive on the scale of the cell: at low density the electrons clump and the optimisation does not recover.
`params.npz` of the first entry gives the same log psi with this `state.py`: `op_verify.py logpsi-check` against
`results/square_26_P_13_13_1/configs.npz` passes with a largest difference of 1e-13.

## Results

Two `op_verify.py score` runs per instance on our side (verifier at 382be16, seeds 1 and 2, 65,536 samples each),
combined with `op_verify.py combine`; hartree per electron. "Listed" is QMBL's best variational energy on
9 December 2026; the HEG3D instances had none.

| instance | N | rs | verifier, combined | listed |
|---|---|---|---|---|
| `HEG2D/square_26_P_13_13_1` | 26 | 1 | -0.196101(62) | -0.185 |
| `HEG2D/square_21_P_21_0_10` | 21 | 10 | -0.0853841(26) | -0.08492 |
| `HEG2D/square_21_P_21_0_20` | 21 | 20 | -0.0464548(13) | -0.046335 |
| `HEG2D/square_21_P_21_0_30` | 21 | 30 | -0.03201709(90) | -0.031965 |
| `HEG2D/square_21_P_21_0_40` | 21 | 40 | -0.02446306(77) | -0.0244335 |
| `HEG2D/square_21_P_21_0_5` | 21 | 5 | -0.1463623(39) | -0.14505 |
| `HEG2D/square_26_P_13_13_10` | 26 | 10 | -0.0853415(49) | -0.08433 |
| `HEG2D/square_26_P_13_13_20` | 26 | 20 | -0.0462384(22) | -0.045865 |
| `HEG2D/square_26_P_13_13_30` | 26 | 30 | -0.0318510(15) | -0.031655 |
| `HEG2D/square_26_P_13_13_5` | 26 | 5 | -0.149457(10) | -0.14685 |
| `HEG2D/square_37_P_37_0_10` | 37 | 10 | -0.0846366(48) | -0.084405 |
| `HEG2D/square_37_P_37_0_20` | 37 | 20 | -0.0462833(11) | -0.046145 |
| `HEG2D/square_37_P_37_0_30` | 37 | 30 | -0.03190717(93) | -0.031887 |
| `HEG2D/square_42_P_21_21_1` | 42 | 1 | -0.230543(36) | -0.22255 |
| `HEG2D/square_42_P_21_21_10` | 42 | 10 | -0.0854425(37) | -0.084495 |
| `HEG2D/square_42_P_21_21_20` | 42 | 20 | -0.0462341(16) | -0.045895 |
| `HEG2D/square_42_P_21_21_30` | 42 | 30 | -0.0318408(12) | -0.031675 |
| `HEG2D/square_42_P_21_21_5` | 42 | 5 | -0.149632(11) | -0.148 |
| `HEG3D/sc_14_P_7_7_0.1` | 14 | 0.1 | 106.9335(72) | none |
| `HEG3D/sc_14_P_7_7_0.2` | 14 | 0.2 | 25.4089(18) | none |
| `HEG3D/sc_14_P_7_7_0.3` | 14 | 0.3 | 10.69843(86) | none |
| `HEG3D/sc_14_P_7_7_0.4` | 14 | 0.4 | 5.6821(11) | none |
| `HEG3D/sc_14_P_7_7_0.6` | 14 | 0.6 | 2.21818(43) | none |
| `HEG3D/sc_14_P_7_7_0.7` | 14 | 0.7 | 1.51498(32) | none |
| `HEG3D/sc_14_P_7_7_0.8` | 14 | 0.8 | 1.07082(19) | none |
| `HEG3D/sc_14_P_7_7_0.9` | 14 | 0.9 | 0.77507(15) | none |
| `HEG3D/sc_14_P_7_7_3` | 14 | 3 | -0.073403(36) | none |
| `HEG3D/sc_14_P_7_7_30` | 14 | 30 | -0.0228868(21) | none |
| `HEG3D/sc_14_P_7_7_4` | 14 | 4 | -0.082073(27) | none |
| `HEG3D/sc_14_P_7_7_40` | 14 | 40 | -0.0177403(19) | none |
| `HEG3D/sc_14_P_7_7_6` | 14 | 6 | -0.074032(18) | none |
| `HEG3D/sc_14_P_7_7_60` | 14 | 60 | -0.0122100(16) | none |
| `HEG3D/sc_14_P_7_7_7` | 14 | 7 | -0.068580(14) | none |
| `HEG3D/sc_14_P_7_7_70` | 14 | 70 | -0.0105383(16) | none |
| `HEG3D/sc_14_P_7_7_8` | 14 | 8 | -0.063518(11) | none |
| `HEG3D/sc_14_P_7_7_80` | 14 | 80 | -0.0092585(15) | none |
| `HEG3D/sc_14_P_7_7_9` | 14 | 9 | -0.058930(10) | none |
| `HEG3D/sc_14_P_7_7_90` | 14 | 90 | -0.0082455(16) | none |
| `HEG3D/sc_38_P_19_19_0.5` | 38 | 0.5 | 3.20939(20) | none |
| `HEG3D/sc_38_P_19_19_1` | 38 | 1 | 0.525818(67) | none |
| `HEG3D/sc_38_P_19_19_2` | 38 | 2 | -0.015376(30) | none |
| `HEG3D/sc_54_P_27_27_15` | 54 | 15 | -0.0401805(22) | none |
| `HEG3D/sc_54_P_27_27_3` | 54 | 3 | -0.074795(11) | none |
| `HEG3D/sc_54_P_27_27_4` | 54 | 4 | -0.0821296(79) | none |
| `HEG3D/sc_54_P_27_27_7.5` | 54 | 7.5 | -0.0653250(35) | none |

On some HEG3D instances the energy is below a listed coupled-cluster or extrapolated FCIQMC value; those are
not variational bounds. `results/<instance>/entry.json` lists them under `below_estimates`.
The verifier's gate warnings (heavy tails of the local energy, R-hat, thermalisation) are in the score files.
In `results/sc_14_P_7_7_0.4/score_*.json` the local paths and the host name were replaced; nothing else in any
score file was edited.

## Reproduce

    git clone https://github.com/quantum-many-body-leaderboard/verifier && (cd verifier && git checkout 382be16)
    pip install -r verifier/requirements.txt "jax[cuda12]==0.8.3"
    python train.py --instance-file results/<instance>/instance.json --verifier verifier --out run --iters 1500 --measure 400

For HEG3D add `--trust 0.02`, and `--lr 0.01` below rs = 3. The number of iterations and chains of each run is in
the entry's README in the QMBL repository. Where a run
had a first stage on a CPU, `train.log` is the last stage.

The work was done by an AI system (Claude Opus 5.5 and Claude Fable 5.2 in Claude Code) with a person approving
the targets, the compute and the publication. Apache-2.0.
