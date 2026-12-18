# Optional PokeRTrace capture integration

Initialize `external/PokeRTrace` to use the capture/processing source and native dataset reader. The submodule pins an exact source commit; `pokertrace_release.json` independently pins the processed dataset revision. Both repositories use SHA-256 Git objects and need Git 2.30+ for source checkouts.

The processed dataset contains 14 takes with three-view video, force/pose CSVs, camera calibration, indexed templates and HDF5 tracks. Use `scripts/download_pokertrace.py --take BrownSandwich/take1 --dest data/pokertrace` to retrieve one take. For additional examples and collection/processing instructions, see the submodule README and `configs/paper/`.

The original solver installation and BrownSandwich fit/held-out commands retain their existing demo inputs. Native capture downloads go to a separate directory. Hardware and GPU-processing dependencies are installed separately when needed; the CPU reader requires neither.

Owned capture code is MIT; owned dataset/documentation are CC BY 4.0. Third-party terms are listed in the capture repository.
