"""How far away could WISE W3 (12 um) catch a J2133-like warm disk at 5 sigma?

Spring WISE search planning. Anchor: J2133+83's measured W3 excess, 381 uJy at 575 pc
(f = 0.53%, ~280 K dust), with 206 uJy predicted for the star alone (j2133_numbers.py).
At a fixed dust temperature the excess scales as f * L_star / d^2.
Noise: the per-source W3 error (122 uJy at J2133, deep coverage; ~200 uJy for the nominal
1 mJy 5-sigma depth in Wright et al. 2010) plus 5% calibration on the star's own flux.
Rough: W3 errors grow for bright stars, and this ignores where the dust would sit.
"""
import numpy as np
from scipy.optimize import brentq

EX0, STAR0, D0, F0, L0 = 381.0, 206.0, 575.0, 0.0053, 0.24
# name: (L_star in Lsun, star's 12 um flux vs J2133's at the same distance, ~R^2 T)
STARS = {'K dwarf like J2133 (L = 0.24 Lsun)': (0.24, 1.0),
         'Sun-like G dwarf (L = 1 Lsun)': (1.0, 2.39)}

for sig_phot, where in [(122, 'deep sky, like J2133'), (200, 'typical sky')]:
    print(f'\nW3 error {sig_phot} uJy ({where}):')
    for name, (L, phot_ratio) in STARS.items():
        for f in (0.005, 0.001):
            def snr_minus5(d):
                ex = EX0 * (f / F0) * (L / L0) * (D0 / d)**2
                star = STAR0 * phot_ratio * (D0 / d)**2
                return ex / np.hypot(sig_phot, 0.05 * star) - 5
            d = brentq(snr_minus5, 5, 5000)
            print(f'  {name:36s} f = {f:.1%}: out to {d:5.0f} pc')
