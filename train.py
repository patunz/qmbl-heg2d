# VMC optimisation of state.py by stochastic reconfiguration. Apache-2.0.
#
# The local energy uses the QMBL verifier's own pieces (qrec_verify/continuum.py, Apache-2.0):
# its Ewald sum and its forward-Laplacian kinetic energy, so training and scoring share the
# Hamiltonian convention. Pass the verifier checkout with --verifier.
#
#   python train.py --instance-file I.json --verifier ../verifier --out run/ [--iters 1500]

import argparse, json, sys, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--instance-file", required=True)
ap.add_argument("--verifier", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--iters", type=int, default=1500)
ap.add_argument("--chains", type=int, default=4096)
ap.add_argument("--moves", type=int, default=20, help="all-electron moves per iteration")
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--diag", type=float, default=1e-3, help="SR diagonal shift (relative)")
ap.add_argument("--trust", type=float, default=0.1, help="largest step per iteration, in the SR metric")
ap.add_argument("--init", default=None, help="params .npz to start from")
ap.add_argument("--measure", type=int, default=400, help="measurement blocks after training")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

sys.path.insert(0, str(Path(a.verifier).resolve()))
from qrec_verify import continuum as CT
sys.path.insert(0, str(Path(__file__).resolve().parent))
import state as ST2
import state3d as ST3

inst = json.load(open(a.instance_file))
ST = {"HEG2D": ST2, "HEG3D": ST3}[inst["model"]]
cell = CT.cell_from_instance(inst)
n, dim = cell.n, cell.dim
_, _, L = ST.geometry(inst)
assert np.allclose(cell.A, L * np.eye(dim)), (cell.A, L)
ew = CT.Ewald.build(cell.A)
pe = ew.energy_fn(n)
apply_fn = ST.build(inst)

params = ST.init_params(inst)
if a.init:
    with np.load(a.init) as z:
        params = {k: np.asarray(z[k]) for k in z.files}
flat0, unravel = ravel_pytree({k: jnp.asarray(v) for k, v in params.items()})
print(f"N={n} L={L:.4f} params={flat0.size}", flush=True)


def logabs1(p, x):
    return apply_fn(unravel(p), x[None])[1][0]


def eloc1(p, x):
    ke = CT.kinetic_fn(lambda y: logabs1(p, y).astype(jnp.complex128), n * dim)(x)
    return jnp.real(ke) + pe(x)


eloc = jax.jit(jax.vmap(eloc1, in_axes=(None, 0)))
grad_logabs = jax.jit(jax.vmap(jax.grad(logabs1), in_axes=(None, 0)))
logabs_b = jax.jit(jax.vmap(logabs1, in_axes=(None, 0)))


@jax.jit
def sweep(p, key, x, step):
    la = logabs_b(p, x)                              # with the current parameters, never a stale value
    def body(carry, k):
        x, la, acc = carry
        k1, k2 = jax.random.split(k)
        xn = x + step * jax.random.normal(k1, x.shape)
        xn = jnp.mod(xn, L)
        lan = logabs_b(p, xn)
        ok = jnp.log(jax.random.uniform(k2, la.shape)) < 2 * (lan - la)
        x = jnp.where(ok[:, None], xn, x)
        la = jnp.where(ok, lan, la)
        return (x, la, acc + jnp.mean(ok)), None
    (x, _, acc), _ = jax.lax.scan(body, (x, la, 0.0), jax.random.split(key, a.moves))
    return x, acc / a.moves


def blocking_error(e):
    e = np.asarray(e, float)
    best = e.std() / np.sqrt(len(e))
    while len(e) >= 32:
        e = 0.5 * (e[: len(e) // 2 * 2 : 2] + e[1 : len(e) // 2 * 2 : 2])
        best = max(best, e.std() / np.sqrt(len(e)))
    return best


out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
key = jax.random.PRNGKey(a.seed)
key, k0 = jax.random.split(key)
x = jax.random.uniform(k0, (a.chains, n * dim)) * L
p = flat0
step = 0.3 * cell.rs
for _ in range(30):                                  # burn-in with step tuning
    key, k = jax.random.split(key)
    x, acc = sweep(p, k, x, step)
    step *= float(np.clip(acc / 0.5, 0.7, 1.3))
print(f"burn-in done, step {step:.4f}", flush=True)

hist = []
t0 = time.time()
for it in range(a.iters):
    key, k = jax.random.split(key)
    x, acc = sweep(p, k, x, step)
    step *= float(np.clip(acc / 0.5, 0.9, 1.1))      # keep ~50 % acceptance as the state sharpens
    e = eloc(p, x)
    O = grad_logabs(p, x)
    em = jnp.mean(e)
    Oc = O - O.mean(0)
    g = 2 * Oc.T @ (e - em) / e.shape[0]
    S = Oc.T @ Oc / e.shape[0]
    S = S + a.diag * jnp.diag(jnp.diag(S)) + 1e-8 * jnp.eye(S.shape[0])
    dp = jnp.linalg.solve(S, g)
    # trust region on the parameter change, measured by the SR metric
    norm = float(jnp.sqrt(dp @ S @ dp))
    lr = a.lr * min(1.0, a.trust / max(norm * a.lr, 1e-12))
    p = p - lr * dp
    ev = float(jnp.var(e))
    hist.append({"it": it, "E": float(em) / n, "var": ev / n, "acc": float(acc)})
    if it % 25 == 0 or it == a.iters - 1:
        print(f"it {it:5d}  E/N {float(em)/n:.6f}  var/N {ev/n:.5f}  acc {float(acc):.2f}  "
              f"|dp|_S {norm:.3g}  {time.time()-t0:.0f}s", flush=True)
        np.savez(out / "params.npz", **{k: np.asarray(v) for k, v in unravel(p).items()})
json.dump(hist, open(out / "history.json", "w"))

# measurement with fixed parameters: one block = mean over the chains after one sweep
blocks = []
for b in range(a.measure):
    key, k = jax.random.split(key)
    x, acc = sweep(p, k, x, step)
    blocks.append(float(jnp.mean(eloc(p, x))) / n)
E, err = float(np.mean(blocks)), blocking_error(blocks)
res = {"instance": inst["instance_id"] if "instance_id" in inst else a.instance_file,
       "energy_per_site": E, "sigma_per_site": err, "blocks": len(blocks), "chains": a.chains,
       "moves_per_block": a.moves, "step": step}
json.dump(res, open(out / "measure.json", "w"), indent=1)
np.savez(out / "params.npz", **{k: np.asarray(v) for k, v in unravel(p).items()})
print(json.dumps(res), flush=True)
