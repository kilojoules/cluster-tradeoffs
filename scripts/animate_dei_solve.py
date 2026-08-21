"""Animate one complete DEI solve: random start -> converged layout.

Replays a single optimization exactly as `scheduled_sgd_solve` runs it - same
schedule arrays, same ADAM state, same penalty - but stepped from Python so the
layout can be recorded along the way. The solver itself hides its iterations
inside a `fori_loop` and returns only the endpoint.

Four panels: the farm, AEP, the FunWake schedule with a marker on the current
step, and the closest turbine pair against the 3D constraint the OMAE runs
never enforced.

    pixi run python scripts/animate_dei_solve.py --mode liberal
    pixi run python scripts/animate_dei_solve.py --mode conservative   # ~70 min

Outputs paper_v3/figures/dei_solve_<mode>.mp4 (and a .png of the last frame).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.collections import EllipseCollection
from matplotlib.patches import Polygon as MplPolygon

import dei_case as dc
from schedules import funwake_iter192

from pixwake.optim.sgd import boundary_penalty, spacing_penalty

print = partial(print, flush=True)
BLUE, RED = "#2E6FB7", "#C8382E"


def trajectory(case, aep_fn, x0, y0, schedule_apply, total_iter, lr_init,
               record_every):
    """Step scheduled_sgd_solve's loop in Python, recording the layout."""
    bnd = case["boundary"]
    min_spacing = dc.MIN_SPACING_D * dc.D

    def objective(x, y):
        return -aep_fn(x, y)

    def penalty(x, y):
        return (boundary_penalty(x, y, bnd, 100.0)
                + spacing_penalty(x, y, min_spacing, 100.0))

    grad_obj = jax.jit(jax.grad(objective, argnums=(0, 1)))
    grad_con = jax.jit(jax.grad(penalty, argnums=(0, 1)))

    g0x, g0y = grad_obj(x0, y0)
    alpha0 = jnp.mean(jnp.concatenate([jnp.abs(g0x), jnp.abs(g0y)])) / lr_init
    steps = jnp.arange(total_iter)
    lr_arr, alpha_arr, b1_arr, b2_arr = jax.vmap(
        lambda s: schedule_apply(s, total_iter, jnp.float64(lr_init), alpha0))(steps)

    @jax.jit
    def step(t, x, y, mx, my, vx, vy):
        lr, alpha, b1, b2 = lr_arr[t], alpha_arr[t], b1_arr[t], b2_arr[t]
        gox, goy = jax.grad(objective, argnums=(0, 1))(x, y)
        gcx, gcy = jax.grad(penalty, argnums=(0, 1))(x, y)
        jx, jy = gox + alpha * gcx, goy + alpha * gcy
        mx = b1 * mx + (1 - b1) * jx
        my = b1 * my + (1 - b1) * jy
        vx = b2 * vx + (1 - b2) * jx ** 2
        vy = b2 * vy + (1 - b2) * jy ** 2
        it = t + 1
        mhx, mhy = mx / (1 - b1 ** it), my / (1 - b1 ** it)
        vhx, vhy = vx / (1 - b2 ** it), vy / (1 - b2 ** it)
        eps = 1e-12
        x = x - lr * mhx / (jnp.sqrt(vhx) + eps)
        y = y - lr * mhy / (jnp.sqrt(vhy) + eps)
        return x, y, mx, my, vx, vy

    x, y = x0, y0
    mx = my = vx = vy = jnp.zeros_like(x0)
    frames, its = [(np.array(x), np.array(y))], [0]
    t0 = time.time()
    for t in range(total_iter):
        x, y, mx, my, vx, vy = step(t, x, y, mx, my, vx, vy)
        if (t + 1) % record_every == 0 or t == total_iter - 1:
            frames.append((np.array(x), np.array(y)))
            its.append(t + 1)
            if len(its) % 20 == 0:
                done = (t + 1) / total_iter
                print(f"  step {t+1}/{total_iter}  "
                      f"eta {(time.time()-t0)*(1-done)/max(done,1e-9)/60:.1f} min")
    return frames, np.array(its), np.array(lr_arr), np.array(alpha_arr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["liberal", "conservative"], default="liberal")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--A", type=float, default=0.04)
    ap.add_argument("--total-iter", type=int, default=5000)
    ap.add_argument("--lr-init", type=float, default=50.0)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    case = dc.load_case(args.A)
    with_n = args.mode == "conservative"
    aep_fn = dc.make_aep(case, with_neighbors=with_n)
    x0, y0 = dc.random_start(args.seed, case["boundary_np"])
    rec = max(1, args.total_iter // args.frames)

    print(f"solving {args.mode} (A={args.A}, seed={args.seed}, "
          f"{args.total_iter} iters, {dc.MIN_SPACING_D:.0f}D spacing)")
    frames, its, lr_arr, alpha_arr = trajectory(
        case, aep_fn, x0, y0, funwake_iter192(lr_init=args.lr_init),
        args.total_iter, args.lr_init, rec)

    print(f"scoring {len(frames)} frames...")
    aeps = np.array([float(aep_fn(jnp.asarray(a), jnp.asarray(b))) for a, b in frames])
    spac = np.array([dc.spacing_report(a, b) for a, b in frames])
    closest, nviol = spac[:, 0], spac[:, 1].astype(int)
    print(f"AEP {aeps[0]:.1f} -> {aeps[-1]:.1f} GWh   "
          f"closest pair {closest[0]:.2f}D -> {closest[-1]:.2f}D   "
          f"violations {nviol[0]} -> {nviol[-1]}")

    poly = case["boundary_np"]
    fig = plt.figure(figsize=(14, 7.8))
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.1], wspace=0.24, hspace=0.45)
    ax_m = fig.add_subplot(gs[:, 0])
    ax_a = fig.add_subplot(gs[0, 1])
    ax_s = fig.add_subplot(gs[1, 1])
    ax_c = fig.add_subplot(gs[2, 1])

    ax_m.add_patch(MplPolygon(poly / 1e3, closed=True, facecolor="0.96",
                              edgecolor="k", lw=1.6, zorder=1))
    if with_n:
        ax_m.plot(np.asarray(case["nx"]) / 1e3, np.asarray(case["ny"]) / 1e3, "^",
                  color="#F2C14E", ms=3, alpha=0.75, zorder=2,
                  label="neighbouring farms")
    circ = dc.MIN_SPACING_D * dc.D / 1e3
    rings = EllipseCollection(widths=circ, heights=circ, angles=0.0, units="xy",
                              offsets=np.empty((0, 2)),
                              offset_transform=ax_m.transData, facecolors="none",
                              edgecolors=BLUE, linewidths=0.7,
                              linestyles=(0, (3, 2)), alpha=0.6, zorder=4)
    ax_m.add_collection(rings)
    dots, = ax_m.plot([], [], "o", mfc=BLUE, mec="k", mew=0.25, ms=2.8, zorder=5)
    ax_m.set_aspect("equal")
    mg = 2.0
    ax_m.set_xlim(poly[:, 0].min() / 1e3 - mg, poly[:, 0].max() / 1e3 + mg)
    ax_m.set_ylim(poly[:, 1].min() / 1e3 - mg, poly[:, 1].max() / 1e3 + mg)
    ax_m.set_xlabel("easting (km)")
    ax_m.set_ylabel("northing (km)")
    if with_n:
        ax_m.legend(loc="lower right", fontsize=8)

    ax_a.plot(its, aeps, color=BLUE, lw=1.8)
    pa, = ax_a.plot([], [], "o", color=BLUE, ms=6)
    ax_a.set_ylabel("AEP (GWh)", fontsize=9)
    ax_a.grid(alpha=0.3)
    ax_a.set_title(f"{args.mode} objective", fontsize=10)

    ax_s.plot(np.arange(len(lr_arr)), lr_arr, color="0.25", lw=1.4)
    ps, = ax_s.plot([], [], "o", color="0.15", ms=6)
    # Linear, not log: warmup starts at exactly 0, which on a log axis stretches
    # the range over 30 decades and hides the bumps that make this schedule.
    ax_s.set_ylabel("learning rate", fontsize=9)
    ax_s.set_ylim(0, float(lr_arr.max()) * 1.08)
    ax_s.grid(alpha=0.3)
    ax_s.set_title("FunWake iter_192 schedule (warmup, cosine, two bumps)",
                   fontsize=10)

    # The schedule sets two things per step, not one: the learning rate above
    # and the constraint penalty weight here. FunWake ramps alpha up as the
    # learning rate decays - loose early so turbines can move, tight late so the
    # spacing and boundary constraints actually bind - with a deliberate dip at
    # t~0.6 that briefly relaxes them again.
    ax_c.plot(np.arange(len(alpha_arr)), alpha_arr, color=RED, lw=1.4)
    pc, = ax_c.plot([], [], "o", color=RED, ms=6)
    ax_c.set_xlabel("iteration")
    ax_c.set_ylabel(r"penalty weight $\alpha$", fontsize=9)
    ax_c.set_yscale("log")
    # alpha_base = 5*alpha0*lr_peak/lr, and the warmup starts at lr = 0 exactly,
    # so step 0 spikes ~10 decades above everything else. Scale to the schedule
    # after warmup or that single point flattens the whole curve.
    warm = max(1, int(0.03 * len(alpha_arr)))
    a_lo, a_hi = alpha_arr[warm:].min(), alpha_arr[warm:].max()
    ax_c.set_ylim(a_lo * 0.5, a_hi * 3.0)
    ax_c.grid(alpha=0.3)
    ax_c.set_title("Constraint penalty weight (same schedule)", fontsize=10)

    fig.suptitle(f"Danish Energy Island, A = {args.A}: one solve, "
                 f"{dc.MIN_SPACING_D:.0f}D spacing enforced",
                 fontsize=14, fontweight="bold", y=0.975)

    def update(k):
        fx, fy = frames[k]
        dots.set_data(fx / 1e3, fy / 1e3)
        rings.set_offsets(np.column_stack([fx / 1e3, fy / 1e3]))
        dm = np.sqrt(np.where(np.eye(len(fx)), np.inf,
                              (fx[:, None] - fx[None, :]) ** 2
                              + (fy[:, None] - fy[None, :]) ** 2))
        bad = dm.min(axis=1) < dc.MIN_SPACING_D * dc.D
        rings.set_edgecolors(np.where(bad, RED, BLUE))
        pa.set_data([its[k]], [aeps[k]])
        j = min(its[k], len(lr_arr) - 1)
        ps.set_data([j], [lr_arr[j]])
        pc.set_data([j], [alpha_arr[j]])
        return dots, rings, pa, ps, pc

    out = Path(args.out or f"paper_v3/figures/dei_solve_{args.mode}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    seq = list(range(len(frames))) + [len(frames) - 1] * (3 * args.fps)
    print(f"rendering {len(seq)} frames...")
    anim = animation.FuncAnimation(fig, update, frames=seq,
                                   interval=1000 / args.fps, blit=False)
    anim.save(str(out), writer=animation.FFMpegWriter(fps=args.fps, bitrate=3600))
    update(len(frames) - 1)
    fig.savefig(str(out.with_suffix(".png")), dpi=165, bbox_inches="tight")
    print(f"Saved: {out}")
    print(f"Saved: {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
