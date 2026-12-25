# lamtwist

Thermal twist of composite laminates when ply angles are slightly wrong.

A symmetric laminate should stay flat when its temperature changes uniformly. Small ply-angle
errors from manufacturing break that symmetry, and the laminate twists. `lamtwist` estimates how
large that twist is, and how it depends on the correlation between the errors of different plies.

**Status:** early-stage research code (v0.1.0).

## Features

- Classical lamination theory: A, B, D matrices and free thermal response
- Sensitivity of thermal twist to each ply angle
- First-order standard deviation of twist for independent or correlated errors
- Monte Carlo check with the full laminate solution

## Install

From the repository folder:

```bash
pip install -e ".[test]"
pytest
```

## Example

```python
from lamtwist import Ply, twist_std

ply = Ply(E1=181e9, E2=10.3e9, G12=7.17e9, nu12=0.28,
          alpha1=0.02e-6, alpha2=22.5e-6, thickness=0.125e-3)

# Error of 0.5 degrees per ply, correlation 0.3 between neighbouring plies
print(twist_std(ply, [0, 45, -45, 90, 90, -45, 45, 0], sigma=0.5, rho=0.3))
```

The result is a curvature per kelvin, in 1/(m K). See `examples/basic.py`.

## Assumptions and limits

- Linear elastic, thin, perfectly bonded plies of one material and thickness
- Uniform temperature change, free edges, no moisture or cure shrinkage
- One angle error per ply; no waviness within a ply
- Correlation `rho**|i-j|` is a modelling assumption, not a measured property
- Checked by unit tests and Monte Carlo only; not validated against experiments

## Development

The initial version was written with the help of Claude (Anthropic).

## License

MIT
