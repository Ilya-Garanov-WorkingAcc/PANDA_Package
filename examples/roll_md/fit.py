"""Fit the saved oxygen-density profiles of a water roll in a graphite slit."""

import json
from pathlib import Path

from panda_md import ProfileSet, SlitPore, fit_blocks


def main() -> None:
    directory = Path(__file__).resolve().parent
    metadata = json.loads((directory / "roll_md_metadata.json").read_text(encoding="utf-8"))
    profiles = ProfileSet.load(directory / "roll_md_profiles.npz")
    roll = SlitPore.model_validate(metadata["pore"]).interface("roll")

    fit = roll.fit(profiles.mean(), density_bulk_per_nm3=33.10)
    blocks = fit_blocks(roll, profiles, fit.spec)
    print(f"Mean-profile angle: {fit.values['theta']:.1f} deg")
    print(f"Delta: {fit.values['delta']:.3f}")
    print(f"Roll loss: {fit.loss:.3f}")
    print(f"Block mean: {blocks.mean('theta'):.1f} deg")
    print(f"Block SD: {blocks.std('theta'):.1f} deg")
    print(f"Effective layer: {fit.wall_layer_thickness_nm:.2f} nm")


if __name__ == "__main__":
    main()
