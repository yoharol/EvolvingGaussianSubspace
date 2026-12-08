"""Download and extract the preprocessed BrownSandwich demo bundle from Google Drive."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


DEMO_FILE_ID = "1y6jEYZSY1E2aYc5pkjK8ccOqeZ4IKs9G"
DEMO_SHA256 = "d613c298333c546647b134d435a305eaa8eccfc128ab6a9e390581d80a1ae631"
DEMO_URL = f"https://drive.google.com/uc?id={DEMO_FILE_ID}"


def verify_sha256(path: Path) -> bool:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != DEMO_SHA256:
        raise RuntimeError(f"SHA-256 mismatch for {path}: expected {DEMO_SHA256}, got {digest}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("data"), help="Destination directory for extraction.")
    args = parser.parse_args()

    args.dest.mkdir(parents=True, exist_ok=True)
    zip_path = args.dest / "BrownSandwich_demo.zip"

    if not zip_path.exists():
        if shutil.which("gdown"):
            subprocess.run(["gdown", DEMO_ID_ARG := DEMO_FILE_ID, "-O", str(zip_path)], check=True)
        else:
            print(
                f"gdown is not installed. Either install it (`pip install gdown`) and re-run this script,\n"
                f"or manually download BrownSandwich_demo.zip from:\n  {DEMO_URL}\n"
                f"and place it at:\n  {zip_path}",
                file=sys.stderr,
            )
            sys.exit(1)

    verify_sha256(zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(args.dest)
    print(f"Verified and extracted to {args.dest / 'BrownSandwich_demo'}")


if __name__ == "__main__":
    main()
