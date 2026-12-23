"""Fetch the OpenArm V1 model into third_party/ at a pinned commit.

The PyPI wheel of openarm_mujoco only ships V2, so V1 has to come from source.
Only the v1/ directory is checked out.
"""

import subprocess
from pathlib import Path

URL = "https://github.com/enactic/openarm_mujoco.git"
COMMIT = "e7deadedb4efab16f7ae9dae0261bcefc726ae6e"
DEST = Path(__file__).resolve().parents[1] / "third_party" / "openarm_mujoco"


def git(*args: str) -> None:
    subprocess.run(["git", "-C", str(DEST), *args], check=True)


def main() -> None:
    if (DEST / "v1/single/single.xml").exists():
        print(f"already present: {DEST}")
        return
    DEST.mkdir(parents=True, exist_ok=True)
    git("init", "-q")
    git("remote", "add", "origin", URL)
    git("sparse-checkout", "set", "v1")
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", COMMIT)
    git("checkout", "-q", COMMIT)
    print(f"fetched OpenArm {COMMIT[:8]} into {DEST}")


if __name__ == "__main__":
    main()
