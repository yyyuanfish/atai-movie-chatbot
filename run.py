"""Launch from a fresh checkout using an isolated, self-contained environment."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent


def main():
    if sys.version_info < (3, 10):
        sys.exit("Please install Python 3.10 or newer and run this command again.")
    directory = ROOT / ".venv"
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    deps = ROOT / "requirements.txt"
    marker = directory / ".movieqa-installed"
    signature = hashlib.sha256(deps.read_bytes()).hexdigest()
    if not python.is_file():
        print("Creating a local Python environment in .venv ...", flush=True)
        venv.EnvBuilder(with_pip=True).create(directory)
        marker.unlink(missing_ok=True)
    if not marker.exists() or marker.read_text().strip() != signature:
        print(
            "Installing the small Python dependencies for this checkout ...", flush=True
        )
        subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "--disable-pip-version-check",
                "install",
                "-r",
                str(deps),
            ],
            check=True,
        )
        marker.write_text(signature)
    os.environ.setdefault("PYTHONUTF8", "1")
    command = [str(python), str(ROOT / "main.py"), *sys.argv[1:]]
    if os.name == "nt":
        try:
            sys.exit(subprocess.call(command))
        except KeyboardInterrupt:
            sys.exit(130)
    os.execv(str(python), command)


if __name__ == "__main__":
    main()
