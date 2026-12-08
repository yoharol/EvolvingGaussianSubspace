"""Probe patch selection, pointwise flat-head boundary conditions, and unilateral floor support."""

import math
import numpy as np
import torch

from .field import CompactMap, pack_raw_state, spatial_maps


PATCH_STIFFNESS = 50000.0
DEFAULT_FLOOR_GAMMA_N_M3 = 5.0e10


def sample_surface(
    vertices: np.ndarray,
    faces: np.ndarray,
    count: int = 20000,
    seed: int = 20261112 + 17,
) -> dict[str, np.ndarray | float | int]:
    """Stratified area-CDF face sampling with uniform barycentric points."""
    rng = np.random.default_rng(seed)
    triangles = vertices[faces]
    edges = triangles[:, 1:] - triangles[:, :1]
    normal = np.cross(edges[:, 0], edges[:, 1])
    areas = 0.5 * np.linalg.norm(normal, axis=1)
    total = float(areas.sum())
    face = np.searchsorted(np.cumsum(areas), (np.arange(count) + rng.random(count)) * total / count)
    face = np.minimum(face, len(faces) - 1)
    uv = rng.random((count, 2))
    root = np.sqrt(uv[:, 0])
    bary = np.column_stack((1.0 - root, root * (1.0 - uv[:, 1]), root * uv[:, 1]))
    points = np.einsum("ni,nij->nj", bary, triangles[face])
    return dict(points=points, weights=np.full(count, total / count), total_area=total, seed=seed)


def ray_cast_first_hit(
    origins: np.ndarray,
    directions: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    """Vectorized Moller-Trumbore first-hit ray-triangle distances (inf if no hit)."""
    v0 = vertices[faces[:, 0]]  # (F, 3)
    e1 = vertices[faces[:, 1]] - v0
    e2 = vertices[faces[:, 2]] - v0

    t_hit = np.full(len(origins), np.inf, dtype=np.float64)
    eps = 1.0e-12
    # Broadcast in modest chunks so memory stays tiny even for many candidate rays.
    chunk = 64
    for start in range(0, len(origins), chunk):
        o = origins[start : start + chunk, None, :]  # (B, 1, 3)
        d = directions[start : start + chunk, None, :]
        pvec = np.cross(d, e2[None, :, :])
        det = np.sum(e1[None, :, :] * pvec, axis=-1)
        valid = np.abs(det) > eps
        inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)

        tvec = o - v0[None, :, :]
        u = np.sum(tvec * pvec, axis=-1) * inv_det
        valid &= (u >= -1.0e-7) & (u <= 1.0 + 1.0e-7)

        qvec = np.cross(tvec, e1[None, :, :])
        v = np.sum(d * qvec, axis=-1) * inv_det
        valid &= (v >= -1.0e-7) & (u + v <= 1.0 + 1.0e-7)

        t = np.sum(e2[None, :, :] * qvec, axis=-1) * inv_det
        valid &= t > 0.0
        t_masked = np.where(valid, t, np.inf)
        t_hit[start : start + chunk] = np.min(t_masked, axis=1)
    return t_hit


def local_support_candidate(
    rest: torch.Tensor,
    anchors: torch.Tensor,
    episode: dict,
    geometry: dict,
    support_area_m2: np.ndarray,
) -> dict:
    """Select bottom anchor points inside the circular footprint directly under the probe."""
    normal = np.asarray(geometry["table_normal"], dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    tip = np.asarray(episode["tip_world_m"], dtype=np.float64)
    center = tip - (tip @ normal + float(geometry["table_d"])) * normal
    bottom = rest[anchors].detach().cpu().numpy() * float(geometry["length_m"]) + np.asarray(geometry["center_m"])
    delta = bottom - center
    radial = np.linalg.norm(delta - (delta @ normal)[:, None] * normal, axis=1)
    radius_m = 0.016 / math.sqrt(2.0)
    return dict(
        bottom_world_m=bottom,
        area_m2=support_area_m2,
        fixed_mask=radial < radius_m,
        radius_m=radius_m,
        center_world_m=center,
        table_normal=normal,
        table_d=float(geometry["table_d"]),
    )


def configure_local_support(
    poke: "PokeCase",
    geometry: dict,
    support: dict,
    gamma: float = DEFAULT_FLOOR_GAMMA_N_M3,
) -> dict:
    """Apply local bottom glue footprint and area-weighted unilateral table floor penalty."""
    candidate = local_support_candidate(poke.rest, poke.anchors, poke.episode, geometry, support["area_m2"])
    bottom_ids = poke.anchors.clone()
    fixed = torch.as_tensor(candidate["fixed_mask"], device=poke.device, dtype=torch.bool)
    norm_w = torch.as_tensor(support["normalized_weights"], device=poke.device, dtype=poke.dtype)

    poke.anchor_weights.zero_()
    poke.anchor_weights[bottom_ids[fixed]] = norm_w[fixed]
    poke.anchors = bottom_ids[fixed]
    poke.bottom_ids = bottom_ids
    poke.bottom_fixed = fixed

    length_m = float(geometry["length_m"])
    n_surface = poke.surface_sample_count
    height_m = (poke.rest[:n_surface] @ poke.up - poke.floor_height) * length_m
    noncap = (height_m.abs() > 1.0e-7).to(poke.dtype)

    poke.floor_weights.zero_()
    poke.floor_weights[:n_surface] = gamma * (length_m ** 3) * poke.area[:n_surface] * noncap
    poke.floor_weights[bottom_ids] = norm_w

    nominal = poke.floor_height
    poke.floor_height = min(nominal, float((poke.rest @ poke.up).min()))
    return dict(
        fixed_samples=int(fixed.sum()),
        bottom_samples=len(bottom_ids),
        fixed_area_percent=float(
            candidate["area_m2"][candidate["fixed_mask"]].sum() / candidate["area_m2"].sum() * 100.0
        ),
        floor_points=int((poke.floor_weights > 0).sum()),
        floor_gamma_N_m3=gamma,
        numerical_floor_shift_mm=(nominal - poke.floor_height) * poke.length,
    )


class PokeCase:
    """Single press interaction with flat-head probe adhesion, bottom support, and table floor."""

    def __init__(
        self,
        physics: dict,
        geometry: dict,
        support: dict,
        episode: dict,
        contact_radius_m: float,
        seed: int = 20261112,
        surface_sample_count: int = 20000,
        floor_gamma: float = DEFAULT_FLOOR_GAMMA_N_M3,
        device: torch.device = torch.device("cuda"),
        dtype: torch.dtype = torch.float64,
    ):
        self.device = device
        self.dtype = dtype
        self.data = physics
        self.geometry = geometry
        self.episode = episode
        self.p = int(episode["episode"])
        self.take = int(episode["take"])
        self.press = int(episode["local_episode"]) + 1
        self.length = float(physics["length_mm"])
        self.length_m = float(geometry["length_m"])
        self.vertices = torch.as_tensor(physics["vertices"], device=device, dtype=dtype)
        self.surface_sample_count = surface_sample_count

        samples = sample_surface(physics["vertices"], physics["faces"], count=surface_sample_count, seed=seed + 17)
        anchor_pts = np.asarray(support["points"], dtype=np.float64)
        rest_np = np.concatenate([samples["points"], anchor_pts])

        self.rest = torch.as_tensor(rest_np, device=device, dtype=dtype)
        self.area = torch.as_tensor(np.r_[samples["weights"], np.zeros(len(anchor_pts))], device=device, dtype=dtype)
        self.anchors = torch.arange(surface_sample_count, len(rest_np), device=device)
        self.anchor_weights = torch.zeros(len(rest_np), device=device, dtype=dtype)
        self.up = torch.as_tensor(geometry["table_normal"], device=device, dtype=dtype)
        self.floor_height = float(
            (-float(geometry["table_d"]) - np.asarray(geometry["center_m"]) @ np.asarray(geometry["table_normal"]))
            / self.length_m
        )
        self.floor_weights = torch.zeros(len(rest_np), device=device, dtype=dtype)

        tip_np = (np.asarray(episode["tip_world_m"], dtype=np.float64) - np.asarray(geometry["center_m"])) / self.length_m
        tool_up = np.asarray(episode["up_world"], dtype=np.float64)
        self.tip = torch.as_tensor(tip_np, device=device, dtype=dtype)
        self.down = torch.as_tensor(-tool_up, device=device, dtype=dtype)
        self.radius = float(contact_radius_m) / self.length_m

        # Select probe-attached upper-surface samples via radial distance + first-hit visibility along -tool_up.
        diff = rest_np - tip_np
        axial = diff @ tool_up
        radial = np.linalg.norm(diff - axial[:, None] * tool_up, axis=1)
        candidates = np.flatnonzero((radial < self.radius) & (np.arange(len(rest_np)) < surface_sample_count))
        hits = ray_cast_first_hit(
            rest_np[candidates] + 2.0 * tool_up,
            np.broadcast_to(-tool_up, (len(candidates), 3)),
            physics["vertices"],
            physics["faces"],
        )
        candidates = candidates[np.isfinite(hits) & (np.abs(hits - 2.0) < 0.001 / self.length_m)]

        center_hit = float(
            ray_cast_first_hit(
                (tip_np + 2.0 * tool_up)[None],
                (-tool_up)[None],
                physics["vertices"],
                physics["faces"],
            )[0]
        )
        assert np.isfinite(center_hit), f"Central probe ray missed rest mesh on press {self.press}"
        hit_center = tip_np + (2.0 - center_hit) * tool_up
        candidates = candidates[np.linalg.norm(rest_np[candidates] - hit_center, axis=1) < self.radius]
        assert len(candidates) > 0, f"Probe footprint empty on press {self.press}"

        self.patch = torch.zeros(len(rest_np), device=device, dtype=torch.bool)
        self.patch[candidates] = True
        self.patch_indices = torch.nonzero(self.patch).flatten()
        self.patch_area = self.area[self.patch].sum()
        self.patch_weights = self.area[self.patch] / self.patch_area
        self.patch_center = (self.patch_weights[:, None] * self.rest[self.patch]).sum(0)

        # Pointwise flat-head no-slip anchors.
        n_vec = -self.down
        n_vec = n_vec / n_vec.norm()
        helper = torch.eye(3, device=device, dtype=dtype)[int(n_vec.abs().argmin())]
        u_vec = helper - (helper @ n_vec) * n_vec
        u_vec = u_vec / u_vec.norm()
        v_vec = torch.linalg.cross(n_vec, u_vec)
        self.probe_rotation = torch.stack([u_vec, v_vec, n_vec], dim=1)
        local = (self.rest[self.patch] - self.tip) @ self.probe_rotation
        local[:, 2] = 0.0
        self.probe_anchors = local
        self.patch_target = local @ self.probe_rotation.T + self.tip
        self.patch_displacement = self.patch_target - self.rest[self.patch]
        self.translation = (self.patch_weights[:, None] * self.patch_displacement).sum(0)
        self.travel = float(self.translation.norm())
        self.stroke = max(self.travel, self.radius)
        self.load_fraction = 1.0

        self.local_setup = configure_local_support(self, geometry, support, gamma=floor_gamma)

        # Initial PoU damping metric & frozen buffers populated via freeze().
        radii = torch.as_tensor(physics["radii"], device=device, dtype=dtype)
        k = int(len(radii))
        center_metric = (1.0 / radii.square().clamp(min=1.0e-30))[:, None].expand(-1, 3).reshape(-1)
        self.damping_metric = torch.cat(
            (
                center_metric,
                torch.ones(6 * k, device=device, dtype=dtype),
                torch.ones(9 * k, device=device, dtype=dtype),
                center_metric.clone(),
            )
        )
        self.initial_raw = pack_raw_state(
            torch.as_tensor(physics["centers"], device=device, dtype=dtype),
            torch.as_tensor(physics["precision"], device=device, dtype=dtype),
        )
        self.bias = torch.as_tensor(physics["bias"], device=device, dtype=dtype)
        self.k = k

        self.raw: torch.Tensor | None = None
        self.Bf: CompactMap | None = None
        self.Df: CompactMap | None = None
        self.meshDf: CompactMap | None = None
        self.constant_H: torch.Tensor | None = None
        self.reaction_matrix: torch.Tensor | None = None
        self.warm: torch.Tensor | None = None
        self.track = None
        self.force_target_vector: torch.Tensor | None = None
        self.force_scale: float = 1.0

    def freeze(self, raw_state: torch.Tensor) -> None:
        """Freeze kernel shapes into compact linear displacement and gradient maps."""
        self.raw = raw_state.clone()
        bulk_pts = torch.as_tensor(self.data["points"], device=self.device, dtype=self.dtype)
        _, g = spatial_maps(bulk_pts, self.raw, self.bias, self.k)
        s, _ = spatial_maps(self.rest, self.raw, self.bias, self.k)
        mesh_s, _ = spatial_maps(self.vertices, self.raw, self.bias, self.k)

        self.Bf = CompactMap(g)
        self.Df = CompactMap(s[:, None])
        self.meshDf = CompactMap(mesh_s[:, None])

        s_flat = self.Df.flat
        w = self.anchor_weights.clone()
        w[self.patch] += PATCH_STIFFNESS * self.patch_weights
        r = s_flat.T @ (w[:, None] * s_flat)
        grouped = torch.block_diag(r, r, r)
        inv = self.Df.inverse
        self.constant_H = grouped[inv[:, None], inv[None, :]]

        rows = []
        for i in range(3):
            loads = torch.zeros_like(self.rest)
            loads[self.patch, i] = PATCH_STIFFNESS * self.patch_weights
            rows.append(self.Df.T @ loads.flatten())
        self.reaction_matrix = torch.stack(rows)

    def position_energy_load(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        displacement = x - self.rest
        diff = displacement[self.patch] - self.load_fraction * self.patch_displacement
        load = self.anchor_weights[:, None] * displacement
        energy = 0.5 * (load * displacement).sum()
        patch_load = PATCH_STIFFNESS * self.patch_weights[:, None] * diff
        energy = energy + 0.5 * (patch_load * diff).sum()
        load[self.patch] += patch_load

        gap = (x @ self.up - self.floor_height).clamp(max=0.0)
        energy = energy + 0.5 * (self.floor_weights * gap.square()).sum()
        load = load + (self.floor_weights * gap)[:, None] * self.up
        return energy, load

    def boundary(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.rest + (self.Df @ q).reshape(-1, 3)
        energy, load = self.position_energy_load(x)
        return energy, self.Df.T @ load.flatten(), x

    def boundary_energy(self, q: torch.Tensor) -> torch.Tensor:
        x = self.rest + (self.Df @ q).reshape(-1, 3)
        return self.position_energy_load(x)[0]

    def boundary_hessian(self, q: torch.Tensor) -> torch.Tensor:
        x = self.rest + (self.Df @ q).reshape(-1, 3)
        weights = self.floor_weights * (x @ self.up < self.floor_height)
        s_flat = self.Df.flat
        gram = s_flat.T @ (weights[:, None] * s_flat)
        blocks = (self.up[:, None, None, None] * self.up[None, None, :, None] * gram[None, :, None, :]).reshape(
            len(q), len(q)
        )
        inv = self.Df.inverse
        return self.constant_H + blocks[inv[:, None], inv[None, :]]

    def reaction_vector(self, q: torch.Tensor) -> torch.Tensor:
        """Net probe reaction force on the object in Newtons (world frame)."""
        return self.reaction_matrix @ q - PATCH_STIFFNESS * self.translation


@torch.no_grad()
def check_boundary_derivatives(poke: PokeCase, q: torch.Tensor, seed: int = 20261112) -> dict:
    """Focused finite-difference check of boundary gradient and reaction cache."""
    gen = torch.Generator(device=poke.device).manual_seed(seed)
    direction = torch.randn(q.shape, device=poke.device, dtype=poke.dtype, generator=gen)
    direction /= direction.norm()
    _, g, _ = poke.boundary(q)
    analytic = float(g @ direction)
    records = []
    for eps in (1.0e-6, 1.0e-7):
        fd = float((poke.boundary_energy(q + eps * direction) - poke.boundary_energy(q - eps * direction)) / (2.0 * eps))
        records.append(
            dict(
                epsilon=eps,
                analytic=analytic,
                finite_difference=fd,
                relative_error=abs(analytic - fd) / max(abs(analytic), abs(fd), 1.0e-12),
            )
        )
    diff = (poke.Df @ q).reshape(-1, 3)[poke.patch] - poke.patch_displacement
    direct = (PATCH_STIFFNESS * poke.patch_weights[:, None] * diff).sum(0)
    cached = poke.reaction_vector(q)
    result = dict(
        boundary_gradient=records,
        reaction_cache_error_N=float((direct - cached).norm()),
    )
    assert records[-1]["relative_error"] < 1.0e-4, result
    assert result["reaction_cache_error_N"] < 1.0e-8, result
    return result
