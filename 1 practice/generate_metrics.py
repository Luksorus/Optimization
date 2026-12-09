"""Compatibility entry point; metrics are parsed by Roslyn in PowerShell 7."""

import shutil
import subprocess
from pathlib import Path


def main():
    pwsh = shutil.which("pwsh")
    if not pwsh:
        raise SystemExit("PowerShell 7 (pwsh) is required; run generate_metrics.ps1.")
    script = Path(__file__).with_suffix(".ps1")
    subprocess.run([pwsh, "-NoProfile", "-File", str(script)], check=True)


if __name__ == "__main__":
    main()
