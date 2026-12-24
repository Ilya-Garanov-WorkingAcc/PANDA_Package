"""Reproduce the PANDA CPC article's synthetic roll fit from the repository root."""

from panda_md import FitSpec, ProfileSet, SlitPore, compare_shapes, fit_blocks


def main() -> None:
    pore = SlitPore(width_nm=8.0, length_nm=16.0)
    profiles = ProfileSet.load("examples/data/how_to_use_roll_blocks.npz")
    profile = profiles.mean()
    roll = pore.interface("roll")
    spec = FitSpec(density_bulk_per_nm3=30.0, fixed={"phi": 0.40})

    fit = roll.fit(profile, density_bulk_per_nm3=30.0, fixed={"phi": 0.40})
    curved_shapes = [name for name in pore.shape_names() if name != "layer"]
    ranked = compare_shapes(pore, profile, spec, shape_names=curved_shapes)
    # The layer has no free parameters once phi is fixed.
    layer_spec = spec.model_copy(update={"optimize": ()})
    layer = compare_shapes(pore, profile, layer_spec, shape_names=("layer",))
    print(f"Roll angle: {fit.values['theta']:.2f} deg")
    print(f"Roll loss: {fit.loss:.6f}")
    print("Within the loss threshold:", ranked.indistinguishable)

    replicates = fit_blocks(roll, profiles, spec)
    print(f"Mean: {replicates.mean('theta'):.2f} deg")
    print(f"SD: {replicates.std('theta'):.2f} deg")
    print(f"Layer loss: {layer.best.loss:.6f}")


if __name__ == "__main__":
    main()
