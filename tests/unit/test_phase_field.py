import json
import math
from pathlib import Path

import numpy as np
import pytest

import panda_md as panda
from panda_md.cli.app import main
from panda_md.core.types import FloatArray


def _snapshot(path: Path, time_ms: float, planar_density: FloatArray, nx: int = 6, ny: int = 3) -> Path:
    path.mkdir()
    nz = planar_density.size
    (path / "case.toml").write_text(
        f"shape_xyz = [{nx}, {ny}, {nz}]\nh_um = 1.0\ntime_ms = {time_ms}\n", encoding="utf-8"
    )
    raw = path / "rho2.raw"
    # Keep the plane mean while making the x and y values different.
    lateral = np.linspace(-8.5, 8.5, nx * ny).reshape(ny, nx)
    (planar_density[:, None, None] + lateral).astype("<f4").tofile(raw)
    return raw


def test_phase_field_profile_uses_md_time_blocks(tmp_path: Path) -> None:
    raw_files = [
        _snapshot(tmp_path / str(index), index * 0.025, np.array([400.0, 320.0, 240.0]) + 80 * index)
        for index in range(4)
    ]
    pore, profiles = panda.phase_field_profile(raw_files, bulk_density_kg_m3=800, block="50 us")

    assert pore.width_nm == 3000
    assert pore.length_nm == 6000
    assert pore.base_aspect_ratio == 0.5
    assert profiles.frame is panda.Frame.PORE
    assert profiles.block_frame_counts == (2, 2)
    np.testing.assert_array_equal(profiles.coordinate_nm, [-1000, 0, 1000])
    np.testing.assert_allclose(profiles.block_start_ps, [0, 5e7])
    np.testing.assert_allclose(profiles.block_stop_ps, [2.5e7, 7.5e7])
    np.testing.assert_allclose(profiles.block_densities_per_nm3, [[0.55, 0.45, 0.35], [0.75, 0.65, 0.55]])
    assert profiles.mean().mean_density_per_nm3() == pytest.approx(0.55)


def test_phase_field_rejects_wrong_size(tmp_path: Path) -> None:
    raw = _snapshot(tmp_path / "snapshot", 0.025, np.array([400.0, 320.0, 240.0]))
    raw.write_bytes(b"\x00")
    with pytest.raises(panda.InvalidProfileError, match="expected 216 bytes"):
        panda.phase_field_profile(raw, bulk_density_kg_m3=800)


def test_run_phase_field_snapshot(tmp_path: Path) -> None:
    nz = 20
    pore = panda.SlitPore(width_nm=20_000, length_nm=60_000, base_aspect_ratio=0.5)
    z = (np.arange(nz) + 0.5) / nz - 0.5
    density = pore.interface("roll").profile(z, theta=120.0, phi=0.4, delta=0.0)
    _snapshot(tmp_path / "snapshot", 0.1, density * 800.0, nx=60, ny=30)
    config = tmp_path / "panda.toml"
    config.write_text(
        """
[pore]
type = "slit"
[profile]
phase_field = "snapshot/rho2.raw"
bulk_density_kg_m3 = 800
output = "profiles.npz"
pore_output = "pore.json"
[fit]
shape = "roll"
optimize = ["theta"]
fixed = { delta = 0.0 }
blocks = true
output = "result.json"
""".lstrip(),
        encoding="utf-8",
    )
    assert main(["run", str(config)]) == 0
    saved = panda.ProfileSet.load(tmp_path / "profiles.npz")
    assert saved.block_frame_counts == (1,)
    report = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert report["fit"]["values"]["theta"] == pytest.approx(120.0, abs=0.15)
    assert report["fit"]["spec"]["density_bulk_per_nm3"] == 1
    spec = panda.FitSpec(optimize=("theta",), fixed={"delta": 0.0}, density_bulk_per_nm3=1.0)
    blocks = panda.fit_blocks(pore.interface("roll"), saved, spec)
    assert math.isnan(blocks.sem("theta"))
