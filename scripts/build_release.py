"""Build a native Cephalon release on Windows or Linux."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def require_python_314() -> None:
    if sys.version_info[:2] != (3, 14):
        found = f"{sys.version_info.major}.{sys.version_info.minor}"
        raise SystemExit(f"Cephalon requires Python 3.14; this script is running under Python {found}.")


def run(*args: str, cwd: Path = REPO_ROOT) -> None:
    subprocess.run(args, cwd=cwd, check=True)


def include_setup_tools(package_dir: Path) -> None:
    """Copy only the installer, worker source and their pinned model configuration."""
    for item in (
        "scripts/setup_retrieval_models.py",
        "scripts/jina_reranker_worker.py",
        "python/cephalon_core/__init__.py",
        "python/cephalon_core/config.py",
        "docs/rag/operations.md",
        "docs/rag/adaptive-research.md",
        "docs/rag/pdf-recovery.md",
        "docs/rag/research-workspace.md",
        "docs/rag/scientific-validation.md",
        "docs/rag/qasper-sample.json",
        "docs/rag/scientific-benchmark.md",
        "docs/rag/terra-comparison.md",
        "docs/rag/evaluation.md",
        "requirements-setup.txt",
    ):
        destination = package_dir / item
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / item, destination)


def main() -> None:
    require_python_314()
    os.environ["PYTHONNOUSERSITE"] = "1"

    run(sys.executable, "-m", "pip", "install", "--upgrade", "-r", "requirements-dev.txt")
    run(sys.executable, "scripts/preflight_runtime.py")
    run(sys.executable, "-m", "py_compile", "python/main.py", "scripts/smoke_ingest_query.py", "scripts/smoke_query.py")
    run(sys.executable, "-m", "pytest")
    run(sys.executable, "build_backend.py")
    run("cargo", "build", "--release", "--locked")

    package_dir = REPO_ROOT / "dist" / "cephalon-native"
    if package_dir.exists():
        shutil.rmtree(package_dir)
    package_dir.mkdir(parents=True)

    executable_name = "cephalon.exe" if os.name == "nt" else "cephalon"
    shutil.copy2(REPO_ROOT / "target" / "release" / executable_name, package_dir / executable_name)
    shutil.copytree(REPO_ROOT / "backend" / "engine", package_dir / "backend" / "engine")
    shutil.copytree(REPO_ROOT / "assets", package_dir / "assets")
    include_setup_tools(package_dir)
    run(sys.executable, "scripts/setup_retrieval_models.py", "--help", cwd=package_dir)
    engine = package_dir / "backend" / "engine" / ("engine.exe" if os.name == "nt" else "engine")
    run(sys.executable, "scripts/smoke_package.py", str(engine))
    if os.name != "nt":
        # Keep the icon next to the portable desktop entry as well as in the
        # asset directory. The desktop file must not capture the CI checkout
        # path, because users commonly move or extract this directory.
        shutil.copy2(REPO_ROOT / "assets" / "cephalon.svg", package_dir / "cephalon.svg")
    for filename in ("README.md", "LICENSE", "LOCAL_STARTUP_NOTES.md"):
        shutil.copy2(REPO_ROOT / filename, package_dir / filename)

    if os.name == "nt":
        (package_dir / "cephalon-launch.cmd").write_text(
            "@echo off\r\ncd /d \"%~dp0\"\r\nstart \"Cephalon\" \"%~dp0cephalon.exe\"\r\n",
            encoding="utf-8",
        )
    else:
        launcher = package_dir / "cephalon-launch.sh"
        launcher.write_text(
            "#!/bin/sh\n"
            "set -eu\n"
            "cd \"$(dirname \"$0\")\"\n"
            "exec ./cephalon \"$@\"\n",
            encoding="utf-8",
        )
        launcher.chmod(0o755)
        desktop_entry = "\n".join(
            [
                "[Desktop Entry]",
                "Type=Application",
                "Name=Cephalon",
                "Comment=Native Cephalon RAG workbench",
                # %k is the installed/moved desktop-file path. Resolve the
                # launcher relative to it at launch time instead of embedding
                # the GitHub Actions checkout path in Exec.
                'Exec=sh -c "cd \\\"$(dirname \\\"%k\\\")\\\" && exec ./cephalon-launch.sh"',
                "Icon=cephalon.svg",
                "Terminal=false",
                "Categories=Office;Utility;",
                "",
            ]
        )
        (package_dir / "cephalon.desktop").write_text(desktop_entry, encoding="utf-8")
        (package_dir / executable_name).chmod(0o755)

    print(f"Cephalon release build completed for {sys.platform}: {package_dir}")


if __name__ == "__main__":
    main()
