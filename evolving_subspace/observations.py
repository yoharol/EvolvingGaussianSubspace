"""Multi-view 2D point-tracking and 3D reaction force observations."""

import csv
import numpy as np
import torch

from .field import spatial_maps
from .probe import PATCH_STIFFNESS


DEFAULT_HUBER_PX = 3.0


def build_projection_matrices(cameras: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Return 3x4 world-to-image projection matrices PS and 3x3 intrinsics KS."""
    ks = np.array([c["K_undistorted"] for c in cameras], dtype=np.float64)
    tcw = np.array([np.linalg.inv(c["T_world_from_cam"]) for c in cameras], dtype=np.float64)
    ps = ks @ tcw[:, :3, :]
    return ps, ks


def load_measured_forces(csv_path, episodes: list[dict]) -> dict[int, dict]:
    """Load baseline-subtracted 3D reaction force vectors at each episode peak frame."""
    with open(csv_path, "r", newline="") as f:
        rows = list(csv.DictReader(f))
    result = {}
    for ep in episodes:
        idx = int(ep["frame"])
        r = rows[idx]
        assert int(r["frame"]) == idx
        f_on_obj = np.array([float(r[k]) for k in ("fx", "fy", "fz")], dtype=np.float64)
        result[int(ep["episode"])] = dict(
            frame=idx,
            force_on_object_world_N=f_on_obj,
            force_magnitude_N=float(np.linalg.norm(f_on_obj)),
        )
    return result


class TrackObservation:
    """Rest-registered 2D pseudo-Huber point-track loss and analytic q-gradient."""

    def __init__(
        self,
        poke,
        selection_path,
        cameras: list[dict],
        huber_px: float = DEFAULT_HUBER_PX,
    ):
        self.poke = poke
        self.huber_px = float(huber_px)
        self.ps, self.ks = build_projection_matrices(cameras)
        self.data = dict(np.load(selection_path))

        d = self.data
        self.selected = d["locally_agree"]
        raw_w = d["quality_weight_candidate"] * self.selected
        self.weights = torch.as_tensor(raw_w / (3.0 * raw_w.sum(0, keepdims=True)), device=poke.device, dtype=poke.dtype)
        self.rest = torch.as_tensor(d["rest_world_candidate"], device=poke.device, dtype=poke.dtype)
        self.projection = torch.as_tensor(self.ps, device=poke.device, dtype=poke.dtype)
        self.rest_projected = self._project(self.rest)[0]

        motion = d["peak_uv"] - d["rest_uv"]
        assert np.isfinite(motion[self.selected]).all()
        self.motion = torch.as_tensor(np.where(self.selected[:, :, None], motion, 0.0), device=poke.device, dtype=poke.dtype)
        self.target = self.rest_projected + self.motion

        self.length_m = poke.length_m
        norm_pts = (self.rest - torch.as_tensor(poke.geometry["center_m"], device=poke.device, dtype=poke.dtype)) / self.length_m
        self.S, _ = spatial_maps(norm_pts, poke.raw, poke.bias, poke.k)
        self.indices = poke.Df.indices

    def _project(self, world: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.einsum("nj,ckj->nck", world, self.projection[:, :, :3]) + self.projection[:, :, 3]
        return h[:, :, :2] / h[:, :, 2:], h[:, :, 2]

    def positions(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        world = self.rest + self.length_m * (self.S @ q[self.indices].T)
        uv, depth = self._project(world)
        return world, uv, depth

    def loss(self, q: torch.Tensor) -> tuple[float, torch.Tensor]:
        _, uv, depth = self.positions(q)
        r = uv - self.target
        delta = self.huber_px
        root = (1.0 + r.square().sum(-1) / (delta ** 2)).sqrt()
        value = (self.weights * (root - 1.0)).sum()
        guv = self.weights[:, :, None] * r / (delta ** 2 * root[:, :, None])
        gh = torch.cat([guv, -(guv * uv).sum(-1, keepdim=True)], dim=-1) / depth[:, :, None]
        gx = torch.einsum("nck,ckj->nj", gh, self.projection[:, :, :3])
        grad = torch.zeros_like(q)
        grad[self.indices] = (self.length_m * self.S.T @ gx).T
        return float(value), grad

    def metrics(self, q: torch.Tensor) -> dict:
        _, uv, _ = self.positions(q)
        residual = (uv - self.target).detach().cpu().numpy()
        error = np.linalg.norm(residual, axis=-1)
        mask = self.selected
        return dict(
            track_rms_px=float(np.sqrt(np.mean(error[mask] ** 2))),
            track_median_px=float(np.median(error[mask])),
            track_count=int(mask.sum()),
        )


def combined_observation(
    poke,
    q: torch.Tensor,
    track_weight: float = 1.0,
    force_weight: float = 1.0,
) -> tuple[float, torch.Tensor, dict]:
    """Combined multi-view 2D tracking + 3D reaction force objective and gradient."""
    track_val, track_grad = poke.track.loss(q)
    error = (poke.reaction_vector(q) - poke.force_target_vector) / poke.force_scale
    force_val = 0.5 * float(error.square().sum())
    grad = track_weight * track_grad + force_weight * (poke.reaction_matrix.T @ error) / poke.force_scale
    return track_weight * track_val + force_weight * force_val, grad, dict(track_loss=track_val, force_loss=force_val)


@torch.no_grad()
def check_observation_derivatives(poke, q: torch.Tensor, seed: int = 20261112) -> list[dict]:
    """Focused finite-difference verification of tracking and combined observation gradients."""
    rng = np.random.default_rng(seed)
    records = []
    for name, fn in [("tracks", poke.track.loss), ("tracks_force", lambda state: combined_observation(poke, state))]:
        grad = fn(q)[1]
        d0 = grad / grad.norm()
        d1 = torch.as_tensor(rng.normal(size=len(q)), device=q.device, dtype=q.dtype)
        d1 /= d1.norm()
        for i, d in enumerate((d0, d1)):
            for eps in (1.0e-5, 1.0e-6):
                fd = (fn(q + eps * d)[0] - fn(q - eps * d)[0]) / (2.0 * eps)
                analytic = float(grad @ d)
                rel = abs(fd - analytic) / max(abs(fd), abs(analytic), 1.0e-12)
                records.append(dict(term=name, direction=i, epsilon=eps, relative_error=rel))
    assert max(r["relative_error"] for r in records) < 1.0e-4, records
    return records
