"""Time blocking and profile assembly shared by particle and grid data."""

import math
import warnings
from collections.abc import Sequence

import numpy as np

from panda_md.core.enums import Frame, Orientation, ProfileCentering
from panda_md.core.errors import InvalidTrajectoryError, PandaWarning
from panda_md.core.profile import ProfileSet
from panda_md.core.types import FloatArray


class ProfileBlock:
    """Sums over the frames of the current block."""

    def __init__(self, bin_count: int) -> None:
        self.density_sum: FloatArray = np.zeros(bin_count)
        self.particle_sum: float = 0.0
        self.frame_count: int = 0
        self.start_ps: float = math.nan
        self.stop_ps: float = math.nan

    def add(self, density: FloatArray, particles: float, time_ps: float) -> None:
        if self.frame_count == 0:
            self.start_ps = time_ps
        self.density_sum += density
        self.particle_sum += particles
        self.frame_count += 1
        self.stop_ps = time_ps


def assign_blocks(times: FloatArray, block_ps: float | None) -> tuple[list[int], int]:
    """Block index of each frame (-1 for an incomplete final block) and number of complete blocks."""
    if block_ps is None:
        return [0] * times.size, 1
    if block_ps <= 0.0:
        raise ValueError(f"block length must be positive: {block_ps} ps")
    if times.size == 1:
        warnings.warn(
            f"a single frame: nothing to check the block length {block_ps:g} ps against; the profile has one block",
            PandaWarning,
            stacklevel=3,
        )
        return [0], 1
    spacing = float(np.median(np.diff(times)))
    elapsed = times - times[0]
    block_count = math.floor((elapsed[-1] + spacing) / block_ps + 1e-9)
    if block_count == 0:
        raise InvalidTrajectoryError(
            f"interval {elapsed[-1] + spacing:g} ps is shorter than one block of {block_ps:g} ps; reduce block"
        )
    assignment = [math.floor(value / block_ps + 1e-9) for value in elapsed]
    dropped = sum(1 for index in assignment if index >= block_count)
    if dropped > 1:  # a frame exactly on the boundary starts the next block
        warnings.warn(
            f"{dropped} last frame(s) do not make a complete block and are ignored", PandaWarning, stacklevel=3
        )
    return [index if index < block_count else -1 for index in assignment], block_count


def assemble_profiles(
    blocks: Sequence[ProfileBlock],
    edges: FloatArray,
    *,
    centering: ProfileCentering,
    orientation: Orientation,
    selection: str,
    pore_volume_nm3: float,
) -> ProfileSet:
    populated = [block for block in blocks if block.frame_count > 0]
    empty = len(blocks) - len(populated)
    if empty:
        warnings.warn(
            f"{empty} block(s) without frames (a time gap in the trajectory); skipped", PandaWarning, stacklevel=3
        )
    densities = np.array([block.density_sum / block.frame_count for block in populated])
    frame = Frame.PORE if centering is ProfileCentering.PORE else Frame.LIQUID
    flipped = False
    if orientation is Orientation.AUTO and frame is Frame.PORE and math.isclose(edges[0], -edges[-1]):
        centers = 0.5 * (edges[:-1] + edges[1:])
        if float(np.sum(centers * densities.mean(axis=0))) > 0.0:
            densities = densities[:, ::-1]
            flipped = True
    return ProfileSet(
        bin_edges_nm=edges,
        block_densities_per_nm3=densities,
        block_start_ps=np.array([block.start_ps for block in populated]),
        block_stop_ps=np.array([block.stop_ps for block in populated]),
        block_frame_counts=tuple(block.frame_count for block in populated),
        block_particle_counts=np.array([block.particle_sum / block.frame_count for block in populated]),
        frame=frame,
        centering=centering,
        selection=selection,
        pore_volume_nm3=pore_volume_nm3,
        flipped=flipped,
    )
