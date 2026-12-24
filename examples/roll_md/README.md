# Water roll in a graphite slit

This example reproduces the mean-profile and block fits in the PANDA CPC article. The saved profiles contain water
oxygen number densities for ten 1 ns blocks from 10 to 20 ns, with 120 bins across the slit. The metadata records the
measured pore dimensions and the three bulk-density estimates, 33.01, 33.10 and 33.11 nm⁻³. The fits below use
33.10 nm⁻³. Python 3.10 or later and the two files `roll_md_profiles.npz` and `roll_md_metadata.json` are sufficient
for the Python fit.

Run from the repository root. The article results were checked with `panda-md` 0.1.3.

```sh
python -m pip install panda-md
python examples/roll_md/fit.py
```

Listing 7 fits the same profiles from the command line.

```sh
panda fit examples/roll_md/roll_md_profiles.npz -g width_nm=8.269 -g length_nm=17.271 -g base_aspect_ratio=0.2969 --shape roll --rho-bulk 33.10 --blocks
```

Listing 8 uses the equivalent settings in `roll.toml` and writes `examples/roll_md/result.json`.

```sh
panda run examples/roll_md/roll.toml
```

The Python example reads the measured dimensions from the JSON. The CLI and TOML use the rounded dimensions printed
in the article. All three give a mean-profile angle of 115.2°, δ = 0.029 and an L₁ loss of 0.032 at the article's
precision. The block angles have a mean of 115.5° and a sample standard deviation of 1.5°.
The CLI summary prints the standard error of the block mean (about 0.49°). The Python example prints the
sample standard deviation reported in the article.
