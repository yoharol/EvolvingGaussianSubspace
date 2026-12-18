# Evolving Gaussian Subspace

Official reference implementation for:

> **Evolving Gaussian Subspace: Physics-Based Deformation Reconstruction with Adaptive Skinning Weights**  
> Yuhan Wu\*, Ruihan Gao\*, Yiyi Cai, Minchen Li, Nobuyuki Umetani (\*Equal contribution)

**[Project Page](https://yoharol.github.io/EvolvingGaussianSubspace/)** | **[arXiv](https://arxiv.org/abs/2612.14247)** | **[PDF](https://arxiv.org/pdf/2612.14247)** | **[PokeRTrace Dataset](https://huggingface.co/datasets/Ruihan28/PokeRTrace)** | **[Capture Code](https://github.com/RuihanGao/PokeRTrace_setup)** | **[Demo Bundle](https://drive.google.com/uc?id=1y6jEYZSY1E2aYc5pkjK8ccOqeZ4IKs9G)**

This lightweight repository provides the core differentiable Gaussian Partition-of-Unity (PoU) subspace solver, residual Schur-complement Gauss–Newton kernel adaptation, frozen-subspace Newton–PCG equilibrium solver with exact adjoint sensitivity, and a complete end-to-end training/validation example on the **PokeRTrace** real-world dataset (`BrownSandwich`).

## Core Method Components

- **Adaptive Gaussian PoU Subspace (`evolving_subspace/field.py`, `evolving_subspace/kernels.py`):**
  Log-Euclidean symmetric precision parameterization (`P = exp(H)`) with Daleckii–Krein Fréchet pullback and bitwise-reproducible NVIDIA Warp `fp64` kernels.
- **Residual Schur-Complement Gauss–Newton (`evolving_subspace/solvers.py`):**
  Per-interaction subspace adaptation from rest using exact bulk + boundary + unilateral floor residual Jacobians and exact elimination of the `12K` affine DOFs via Cholesky Schur complement.
- **Frozen-Subspace Equilibrium & Exact Adjoint (`evolving_subspace/solvers.py`, `evolving_subspace/material.py`):**
  Mixed-precision GEMM Hessian assembly paired with `fp64` matrix-free preconditioned CG (`FrozenNewtonPCG`), seven-mode anisotropic Green–Lagrange strain + quartic compression material field (`Green7Material`, 64 spatial anchors = 449 coefficients + global positive scale), and L-BFGS-B material optimization.
- **Multi-View Tracking + 3D Reaction Force Observations (`evolving_subspace/observations.py`, `evolving_subspace/probe.py`):**
  Rest-registered 2D pseudo-Huber point-tracking loss across 3 calibrated views and measured 3D probe reaction force supervision with flat-head pointwise adhesion and unilateral table floor contact.

## Installation

Requires a CUDA GPU with PyTorch (`float64`) and NVIDIA Warp:

```bash
git clone https://github.com/yoharol/EvolvingGaussianSubspace.git
cd EvolvingGaussianSubspace
pip install -r requirements.txt
pip install -e .
```

## Datasets

### 1. Preprocessed `BrownSandwich` Demo Bundle (~29.4 MiB)

To run the standalone quickstart example immediately (without running upstream 3DGS/surface/tracking preprocessing):

- Direct archive: [`BrownSandwich_demo.zip`](https://drive.google.com/uc?id=1y6jEYZSY1E2aYc5pkjK8ccOqeZ4IKs9G) (SHA-256: `d613c298333c546647b134d435a305eaa8eccfc128ab6a9e390581d80a1ae631`)
- Or download and verify automatically with `gdown`:

```bash
pip install gdown
python scripts/download_demo.py --dest data
```

### 2. Full PokeRTrace Real-World Dataset (~1.18 GiB, 8 Objects / 14 Takes)

The processed PokeRTrace release includes three-view rectified videos, recorder-aligned force/pose logs (9.163–9.349 Hz), surface tracks, calibrated cameras and indexed rest templates. Download individual takes from [Hugging Face](https://huggingface.co/datasets/Ruihan28/PokeRTrace), or use the original Google Drive distribution:

- **Full Dataset Folder:** [PokeRTrace_Dataset (Google Drive)](https://drive.google.com/drive/folders/1i8eJRHfBbFce9A62BIUmxCek6Dld9FmM)

Includes `BrownSandwich`, `CheeseBlock`, `YellowPuff`, `Octopus`, `BreadLoaf`, `Kiwi_Sitting`, `Kiwi_Lying`, and `Cow`, along with `dataset_manifest.json` and dataset documentation.

## Quickstart (`BrownSandwich` Fit + Independent `take2` Prediction)

```bash
python examples/run_brownsandwich.py \
  --data-dir data/BrownSandwich_demo \
  --output-dir outputs/brownsandwich \
  --budget 40
```

This script:
1. Adapts per-press Gaussian subspaces (`K = 64`) on `take1` (5 presses) and verifies analytic residual-GN, boundary, and observation derivatives on press 1.
2. Initializes global stiffness scale from `take1` reactions and fits the shared heterogeneous Green7 material field (`450` parameters) under a `40 s` L-BFGS-B wall-clock budget.
3. Independently adapts subspaces on the held-out `take2` capture (5 presses) using physics only, runs cold equilibrium predictions from `q = 0`, and evaluates 2D tracking RMS (`px`) and 3D reaction force norm error (`N`).

Verified output on NVIDIA RTX 3090 (mean over 5 presses per take):

| Split | Tracking RMS (`initial -> fitted`) | Force Norm MAE (`initial -> fitted`) | Adaptation Time |
| :--- | :--- | :--- | :--- |
| Train (`take1`) | `1.921 -> 1.693 px` | `5.892 -> 0.045 N` | `7.16 s` (5 presses) |
| Validation (`take2`, blind) | `2.496 -> 2.173 px` | `5.790 -> 0.053 N` | `8.05 s` (5 presses) |

Material fit (`L-BFGS-B`): `43.04 s` (`157.84 s` total end-to-end wall time including checks and cold re-solves).

## Repository Structure

```text
EvolvingGaussianSubspace/
├── evolving_subspace/
│   ├── __init__.py
│   ├── kernels.py        # NVIDIA Warp fp64 PoU, Daleckii-Krein, bulk & residual Jacobian kernels
│   ├── field.py          # GaussianField, CompactMap, mixed-precision Hessian contraction
│   ├── material.py       # Green7Material & volume-gauged log-scale parameterization
│   ├── probe.py          # Pointwise flat-head probe adhesion & unilateral floor support
│   ├── observations.py   # Multi-view 2D pseudo-Huber track loss & 3D reaction force loss
│   └── solvers.py        # FloorResidualGN (Schur Cholesky), FrozenNewtonPCG & L-BFGS-B fit
├── examples/
│   └── run_brownsandwich.py
├── scripts/
│   └── download_demo.py
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Optional capture code and native data reader

The `external/PokeRTrace` submodule pins the capture/processing source and CPU dataset reader. Initialize it when you want to inspect native captures or work with the acquisition pipeline (Git 2.30+):

```bash
git submodule update --init external/PokeRTrace
python -m pip install './external/PokeRTrace[hub]'
python scripts/download_pokertrace.py --take BrownSandwich/take1 --dest data/pokertrace
```

The downloader uses the exact dataset revision in [pokertrace_release.json](pokertrace_release.json). The existing BrownSandwich demo commands continue to use their preprocessed demo bundle. See [capture integration](docs/pokertrace_release.md) for the source and data versions.

## Citation

```bibtex
@misc{wu2026evolving,
  title         = {Evolving Gaussian Subspace: Physics-Based Deformation Reconstruction with Adaptive Skinning Weights},
  author        = {Wu, Yuhan and Gao, Ruihan and Cai, Yiyi and Li, Minchen and Umetani, Nobuyuki},
  year          = {2026},
  eprint        = {2612.14247},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.14247}
}
```

## License

Released under the [MIT License](LICENSE).
