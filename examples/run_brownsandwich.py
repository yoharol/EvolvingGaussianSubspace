"""End-to-end Evolving Gaussian Subspace demo on PokeRTrace BrownSandwich (take1 fit -> take2 validation)."""

import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
import torch

from evolving_subspace.kernels import init_warp
from evolving_subspace.material import (
    Green7Material,
    MaterialParameterization,
    reference_stvk_base,
)
from evolving_subspace.observations import (
    TrackObservation,
    check_observation_derivatives,
    combined_observation,
    load_measured_forces,
)
from evolving_subspace.probe import PokeCase, check_boundary_derivatives
from evolving_subspace.solvers import (
    FrozenNewtonPCG,
    adapt_subspace,
    cold_solve,
    fit_material_lbfgsb,
)


SEED = 20261112
CONTACT_RADIUS_M = 0.016 / math.sqrt(2.0)
YOUNG_PA = 20000.0
POISSON = 0.3
QUARTIC_COMPRESSION_PA = 200000.0


def _score_case(poke: PokeCase, q: torch.Tensor, measured: dict, label: str, solve_s: float) -> dict:
    track_metrics = poke.track.metrics(q)
    pred_reaction = poke.reaction_vector(q).detach().cpu().numpy()
    meas_reaction = -measured["force_on_object_world_N"]
    F = torch.eye(3, device=poke.device, dtype=poke.dtype) + (poke.Bf @ q).reshape(-1, 3, 3)
    jac = torch.linalg.det(F)
    return dict(
        take=poke.take,
        press=poke.press,
        label=label,
        track_rms_px=track_metrics["track_rms_px"],
        track_median_px=track_metrics["track_median_px"],
        predicted_force_N=float(np.linalg.norm(pred_reaction)),
        measured_force_N=float(np.linalg.norm(meas_reaction)),
        force_norm_error_N=float(abs(np.linalg.norm(pred_reaction) - np.linalg.norm(meas_reaction))),
        force_vector_error_N=float(np.linalg.norm(pred_reaction - meas_reaction)),
        min_J=float(jac.min()),
        solve_seconds=solve_s,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/BrownSandwich_demo"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/brownsandwich"))
    parser.add_argument("--budget", type=float, default=40.0, help="Material L-BFGS-B wall budget (seconds).")
    parser.add_argument("--skip-checks", action="store_true", help="Skip focused analytic derivative checks.")
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float64)
    torch.backends.cuda.matmul.allow_tf32 = False
    init_warp()

    data_dir = args.data_dir
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    physics = dict(np.load(data_dir / "physics.npz"))
    geometry = dict(np.load(data_dir / "geometry.npz"))
    mat_field = dict(np.load(data_dir / "material_field.npz"))
    support = dict(np.load(data_dir / "support.npz"))
    cameras = json.loads((data_dir / "cameras.json").read_text())
    meta = {t: json.loads((data_dir / f"take{t}.json").read_text()) for t in (1, 2)}

    scale, mode_template = reference_stvk_base(
        young_pa=YOUNG_PA,
        poisson=POISSON,
        quartic_compression_pa=QUARTIC_COMPRESSION_PA,
        length_m=float(geometry["length_m"]),
    )
    mat = Green7Material(
        matrices=physics["matrices"],
        beta=mat_field["beta"],
        weights=physics["weights"],
        scale=scale,
        gauge=0.0,
        device=device,
    )
    params = MaterialParameterization(
        beta=mat_field["beta"],
        weights=physics["weights"],
        mode_template=mode_template,
    )
    theta0 = mat.theta(params.decode(np.zeros(params.size))[0])
    solver = FrozenNewtonPCG()

    t_start = time.perf_counter()
    print("=== Stage 1: Adapt training subspaces (take1, 5 presses) ===", flush=True)
    train_forces = load_measured_forces(data_dir / "force/take1_force.csv", meta[1]["episodes"])
    force_scale = float(np.sqrt(np.mean([r["force_magnitude_N"] ** 2 for r in train_forces.values()])))

    train_pokes = []
    rows = []
    adapt_train_s = 0.0
    for ep in meta[1]["episodes"]:
        poke = PokeCase(physics, geometry, support, ep, contact_radius_m=CONTACT_RADIUS_M, seed=SEED, device=device)
        _, adapt_info = adapt_subspace(poke, mat, theta0, max_steps=24, check=(not args.skip_checks and not train_pokes))
        adapt_train_s += adapt_info["seconds"]
        q0, _, sec = cold_solve(solver, poke, mat, theta0)
        poke.warm = q0.clone()

        sel_path = data_dir / f"tracks/take1_press{poke.press}_selection.npz"
        poke.track = TrackObservation(poke, sel_path, cameras)
        poke.force_scale = force_scale
        poke.force_target_vector = -torch.as_tensor(
            train_forces[poke.p]["force_on_object_world_N"], device=device, dtype=torch.float64
        )
        if not args.skip_checks and not train_pokes:
            check_boundary_derivatives(poke, q0, seed=SEED)
            check_observation_derivatives(poke, q0, seed=SEED)
            print("  [Checks] Residual GN, boundary gradient/cache, and observation gradient checks PASSED.", flush=True)

        row = _score_case(poke, q0, train_forces[poke.p], "initial", sec)
        rows.append(row)
        print(
            f"  [take1 press{poke.press}] adapt={adapt_info['steps']} steps ({adapt_info['seconds']:.2f}s) | "
            f"init track={row['track_rms_px']:.3f}px, force_err={row['force_norm_error_N']:.3f}N",
            flush=True,
        )
        train_pokes.append(poke)

    # Scalar force-scale warm start from take1 initial reactions.
    pred_vecs = np.array([poke.reaction_vector(poke.warm).detach().cpu().numpy() for poke in train_pokes])
    targ_vecs = np.array([-train_forces[poke.p]["force_on_object_world_N"] for poke in train_pokes])
    alpha = float(np.clip(np.sum(pred_vecs * targ_vecs) / np.sum(pred_vecs ** 2), *np.exp(params.bounds[-1])))
    v_init = np.zeros(params.size, dtype=np.float64)
    v_init[-1] = np.log(alpha)

    print(f"\n=== Stage 2: Fit heterogeneous Green7 material (450 params, alpha0={alpha:.3f}, budget={args.budget}s) ===", flush=True)
    v_opt, fit_info = fit_material_lbfgsb(
        train_pokes,
        mat,
        params,
        solver,
        combined_observation,
        initial=v_init,
        budget_s=args.budget,
        verbose=True,
    )
    coefficients, _ = params.decode(v_opt)
    theta_opt = mat.theta(coefficients)
    np.savez_compressed(
        out_dir / "material.npz",
        variables=v_opt,
        coefficients=coefficients,
        absolute_theta=theta_opt.detach().cpu().numpy(),
    )

    for poke in train_pokes:
        q_fit, _, sec = cold_solve(solver, poke, mat, theta_opt)
        rows.append(_score_case(poke, q_fit, train_forces[poke.p], "fitted", sec))
    train_pokes.clear()
    torch.cuda.empty_cache()

    print("\n=== Stage 3: Blind prediction on independent validation take (take2, 5 presses) ===", flush=True)
    val_forces = load_measured_forces(data_dir / "force/take2_force.csv", meta[2]["episodes"])
    adapt_val_s = 0.0
    for ep in meta[2]["episodes"]:
        poke = PokeCase(physics, geometry, support, ep, contact_radius_m=CONTACT_RADIUS_M, seed=SEED, device=device)
        _, adapt_info = adapt_subspace(poke, mat, theta0, max_steps=24, check=False)
        adapt_val_s += adapt_info["seconds"]
        q_init, _, sec_init = cold_solve(solver, poke, mat, theta0)
        q_fit, _, sec_fit = cold_solve(solver, poke, mat, theta_opt)

        sel_path = data_dir / f"tracks/take2_press{poke.press}_selection.npz"
        poke.track = TrackObservation(poke, sel_path, cameras)
        r_init = _score_case(poke, q_init, val_forces[poke.p], "initial", sec_init)
        r_fit = _score_case(poke, q_fit, val_forces[poke.p], "fitted", sec_fit)
        rows.extend([r_init, r_fit])
        print(
            f"  [take2 press{poke.press}] adapt={adapt_info['steps']} steps ({adapt_info['seconds']:.2f}s) | "
            f"track: {r_init['track_rms_px']:.3f} -> {r_fit['track_rms_px']:.3f} px | "
            f"force_err: {r_init['force_norm_error_N']:.3f} -> {r_fit['force_norm_error_N']:.3f} N",
            flush=True,
        )

    wall_s = time.perf_counter() - t_start

    def _mean(take: int, label: str, key: str) -> float:
        return float(np.mean([r[key] for r in rows if r["take"] == take and r["label"] == label]))

    summary = dict(
        object="BrownSandwich",
        train_take=1,
        validation_take=2,
        wall_seconds=wall_s,
        adapt_train_seconds=adapt_train_s,
        adapt_val_seconds=adapt_val_s,
        material_fit_seconds=fit_info["seconds"],
        fit_stop=fit_info["stop_reason"],
        global_stiffness_scale=float(np.exp(v_opt[-1])),
        train_initial_track_rms_px=_mean(1, "initial", "track_rms_px"),
        train_fitted_track_rms_px=_mean(1, "fitted", "track_rms_px"),
        train_initial_force_mae_N=_mean(1, "initial", "force_norm_error_N"),
        train_fitted_force_mae_N=_mean(1, "fitted", "force_norm_error_N"),
        val_initial_track_rms_px=_mean(2, "initial", "track_rms_px"),
        val_fitted_track_rms_px=_mean(2, "fitted", "track_rms_px"),
        val_initial_force_mae_N=_mean(2, "initial", "force_norm_error_N"),
        val_fitted_force_mae_N=_mean(2, "fitted", "force_norm_error_N"),
        rows=rows,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== Summary (Mean over 5 presses per take) ===")
    print(
        f"  Train (take1): track {summary['train_initial_track_rms_px']:.3f} -> {summary['train_fitted_track_rms_px']:.3f} px | "
        f"force MAE {summary['train_initial_force_mae_N']:.3f} -> {summary['train_fitted_force_mae_N']:.3f} N"
    )
    print(
        f"  Val   (take2): track {summary['val_initial_track_rms_px']:.3f} -> {summary['val_fitted_track_rms_px']:.3f} px | "
        f"force MAE {summary['val_initial_force_mae_N']:.3f} -> {summary['val_fitted_force_mae_N']:.3f} N"
    )
    print(f"  Timing: adapt_train={adapt_train_s:.2f}s, fit={fit_info['seconds']:.2f}s, adapt_val={adapt_val_s:.2f}s, total={wall_s:.2f}s")
    print(f"  Saved summary to {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
