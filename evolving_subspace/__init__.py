"""Evolving Gaussian Subspace: physics-based deformation reconstruction and material identification."""

from .field import (
    GaussianField,
    CompactMap,
    cofactor,
    exponential_frechet_basis,
    mixed_hessian,
    precision_to_hvec,
    spatial_maps,
    svec_inverse,
    unpack_raw,
)
from .material import (
    Green7Material,
    MaterialParameterization,
    reference_stvk_base,
)
from .observations import (
    TrackObservation,
    check_observation_derivatives,
    combined_observation,
    load_measured_forces,
)
from .probe import (
    PokeCase,
    check_boundary_derivatives,
    configure_local_support,
    local_support_candidate,
    sample_surface,
)
from .solvers import (
    FloorResidualGN,
    FrozenNewtonPCG,
    JointObjective,
    adapt_subspace,
    cold_solve,
    fit_material_lbfgsb,
    material_objective_and_grad,
)

__all__ = [
    "GaussianField",
    "CompactMap",
    "cofactor",
    "exponential_frechet_basis",
    "mixed_hessian",
    "precision_to_hvec",
    "spatial_maps",
    "svec_inverse",
    "unpack_raw",
    "Green7Material",
    "MaterialParameterization",
    "reference_stvk_base",
    "TrackObservation",
    "check_observation_derivatives",
    "combined_observation",
    "load_measured_forces",
    "PokeCase",
    "check_boundary_derivatives",
    "configure_local_support",
    "local_support_candidate",
    "sample_surface",
    "FloorResidualGN",
    "FrozenNewtonPCG",
    "JointObjective",
    "adapt_subspace",
    "cold_solve",
    "fit_material_lbfgsb",
    "material_objective_and_grad",
]
