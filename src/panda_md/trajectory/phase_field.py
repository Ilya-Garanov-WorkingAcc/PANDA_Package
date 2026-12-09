"""Density profiles from JPhaseField slit-pore snapshots."""

import math
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from panda_md.core.enums import Orientation, ProfileCentering
from panda_md.core.errors import InvalidProfileError, PandaWarning
from panda_md.core.profile import ProfileSet
from panda_md.core.timing import TimeValue, to_picoseconds
from panda_md.core.trajectory import frame_indices
from panda_md.core.types import FloatArray
from panda_md.pores.slit import SlitPore
from panda_md.trajectory._profile_blocks import ProfileBlock, assemble_profiles, assign_blocks

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10
    import tomli as tomllib

_GridSize = Annotated[int, Field(strict=True, gt=0)]
_RAW_DTYPE = np.dtype("<f4")
_NM_PER_UM = 1000.0
_PS_PER_MS = 1e9


class _GridSnapshot(BaseModel):
    shape_xyz: tuple[_GridSize, _GridSize, _GridSize]
    h_um: float = Field(gt=0.0, allow_inf_nan=False)
    time_ms: float = Field(ge=0.0, allow_inf_nan=False)

    @classmethod
    def from_field(cls, path: Path) -> "_GridSnapshot":
        metadata = path.with_name("case.toml")
        try:
            with metadata.open("rb") as stream:
                return cls.model_validate(tomllib.load(stream))
        except (ValidationError, tomllib.TOMLDecodeError) as error:
            raise InvalidProfileError(f"{metadata}: {error}") from None


def phase_field_profile(
    fields: str | Path | Sequence[str | Path],
    *,
    bulk_density_kg_m3: float,
    start: TimeValue = 0.0,
    stop: TimeValue | None = None,
    block: TimeValue | None = None,
    stride: int = 1,
    orientation: Orientation | str = Orientation.AUTO,
) -> tuple[SlitPore, ProfileSet]:
    """Build the slit and block profiles from one raw density file or a time-ordered series.

    Each file is a headerless little-endian float32 mass density field (kg/m³), with x varying fastest.
    Its sibling `case.toml` gives `shape_xyz`, `h_um` and `time_ms`. The inputs must describe the
    same component and fixed, uniform grid of fluid cells. The z axis is normal to the plates.

    The profile stores rho/rho_bulk on PANDA's equivalent density scale, with pure phase = 1 nm⁻³.
    Use `density_bulk_per_nm3=1.0` for bulk-normalized fits. Negative plane averages are clipped with a warning.
    """
    if not math.isfinite(bulk_density_kg_m3) or bulk_density_kg_m3 <= 0.0:
        raise InvalidProfileError("bulk_density_kg_m3 must be positive and finite")
    paths = [Path(fields)] if isinstance(fields, (str, Path)) else [Path(path) for path in fields]
    if not paths:
        raise InvalidProfileError("give at least one phase-field density file")
    snapshots = [_GridSnapshot.from_field(path) for path in paths]
    all_times = np.array([snapshot.time_ms * _PS_PER_MS for snapshot in snapshots])
    if not np.all(np.isfinite(all_times)):
        raise InvalidProfileError("phase-field times must be finite in ps")
    indices = frame_indices(
        all_times,
        start=start,
        stop=stop,
        stride=stride,
        overlap_hint="list the phase-field snapshots in strictly increasing time order",
    )
    grid = snapshots[indices[0]]
    nx, ny, nz = grid.shape_xyz
    if nz < 2:
        raise InvalidProfileError("phase-field grid needs at least two cells along z")
    for index in indices:
        other = snapshots[index]
        if (other.shape_xyz, other.h_um) != (grid.shape_xyz, grid.h_um):
            raise InvalidProfileError(f"{paths[index]}: phase-field snapshots must share shape_xyz and h_um")
    h_nm = grid.h_um * _NM_PER_UM
    pore = SlitPore(width_nm=nz * h_nm, length_nm=max(nx, ny) * h_nm, base_aspect_ratio=min(nx, ny) / max(nx, ny))
    edges = np.linspace(*pore.coordinate_bounds_nm(), nz + 1)
    block_of_frame, count = assign_blocks(all_times[indices], None if block is None else to_picoseconds(block))
    blocks = [ProfileBlock(nz) for _ in range(count)]
    negative_bins = 0
    for index, block_index in zip(indices, block_of_frame, strict=True):
        if block_index < 0:
            continue
        density = _planar_density(paths[index], grid.shape_xyz) / bulk_density_kg_m3
        negative_bins += int(np.count_nonzero(density < 0.0))
        density = np.maximum(density, 0.0)
        particle_count = float(density.mean()) * pore.volume_nm3()
        blocks[block_index].add(density, particle_count, float(all_times[index]))
    if negative_bins:
        warnings.warn(
            f"clipped {negative_bins} negative phase-field plane average(s) to zero",
            PandaWarning,
            stacklevel=2,
        )
    return pore, assemble_profiles(
        blocks,
        edges,
        centering=ProfileCentering.PORE,
        orientation=Orientation(orientation),
        selection=paths[indices[0]].name,
        pore_volume_nm3=pore.volume_nm3(),
    )


def _planar_density(path: Path, shape_xyz: tuple[int, int, int]) -> FloatArray:
    nx, ny, nz = shape_xyz
    expected = nx * ny * nz * _RAW_DTYPE.itemsize
    actual = path.stat().st_size
    if actual != expected:
        raise InvalidProfileError(f"{path}: expected {expected} bytes for shape {shape_xyz}, found {actual}")
    field = np.fromfile(path, dtype=_RAW_DTYPE).reshape(nz, ny, nx)
    density: FloatArray = field.mean(axis=(1, 2), dtype=np.float64)
    if not np.all(np.isfinite(density)):
        raise InvalidProfileError(f"{path}: phase-field density contains NaN or infinity")
    return density
