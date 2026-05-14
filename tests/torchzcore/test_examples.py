from __future__ import annotations

import subprocess
import sys
import os
from pathlib import Path

import pytest


TLM_ADJOINT_IMPULSE_CONFIG = Path(__file__).resolve().parents[2] / "examples" / "config" / "tlm_adjoint_impulse.yaml"


def tlm_adjoint_impulse_available() -> bool:
    if not TLM_ADJOINT_IMPULSE_CONFIG.exists():
        return False
    try:
        import netCDF4  # noqa: F401
    except ImportError:
        return False
    return True


def test_example_scripts_run_successfully():
    root = Path(__file__).resolve().parents[2]
    examples = [
        "mom6_hgrid.py",
        "cgrid_free_surface.py",
        "cgrid_momentum.py",
        "cgrid_core.py",
        "cgrid_ocean.py",
        "visual_solution.py",
        "tlm_adjoint_impulse.py",
        "realistic_run.py",
    ]

    for example in examples:
        if example == "tlm_adjoint_impulse.py" and not tlm_adjoint_impulse_available():
            continue
        env = os.environ.copy()
        env["PYTHONPATH"] = str(root / "python") + os.pathsep + env.get("PYTHONPATH", "")
        command = [sys.executable, str(root / "examples" / example)]
        if example == "tlm_adjoint_impulse.py":
            command.append(str(TLM_ADJOINT_IMPULSE_CONFIG))
        result = subprocess.run(
            command,
            cwd=root,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip()


def test_visual_example_writes_png_when_matplotlib_is_available():
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return

    root = Path(__file__).resolve().parents[2]
    output = root / "examples" / "output" / "visual_solution.png"
    if output.exists():
        output.unlink()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "python") + os.pathsep + env.get("PYTHONPATH", "")

    result = subprocess.run(
        [sys.executable, str(root / "examples" / "visual_solution.py")],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert output.exists()
    assert output.stat().st_size > 0


def test_tlm_adjoint_impulse_example_writes_png_when_matplotlib_is_available():
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return
    if not tlm_adjoint_impulse_available():
        pytest.skip("MOM6 hgrid/topography/restart fixtures or netCDF4 are unavailable")

    root = Path(__file__).resolve().parents[2]
    output = root / "examples" / "output" / "tlm_adjoint_impulse.png"
    if output.exists():
        output.unlink()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "python") + os.pathsep + env.get("PYTHONPATH", "")

    result = subprocess.run(
        [sys.executable, str(root / "examples" / "tlm_adjoint_impulse.py"), str(TLM_ADJOINT_IMPULSE_CONFIG)],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert output.exists()
    assert output.stat().st_size > 0


def test_vertical_column_impulse_example_writes_pngs_when_matplotlib_is_available():
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return

    root = Path(__file__).resolve().parents[2]
    output_dir = root / "examples" / "output" / "vertical_column_impulse"
    summary = output_dir / "vertical_column_impulse_summary.png"
    if output_dir.exists():
        for path in output_dir.glob("*.png"):
            path.unlink()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "python") + os.pathsep + env.get("PYTHONPATH", "")
    env["VERTICAL_COLUMN_IMPULSE_CASE"] = "synthetic"
    env["VERTICAL_COLUMN_IMPULSE_STEPS"] = "6"
    env["VERTICAL_COLUMN_IMPULSE_NZ"] = "12"

    result = subprocess.run(
        [sys.executable, str(root / "examples" / "vertical_column_impulse.py")],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert summary.exists()
    assert summary.stat().st_size > 0
    assert any(output_dir.glob("adjoint_backward_*.png"))
    assert any(output_dir.glob("tlm_forward_*.png"))
