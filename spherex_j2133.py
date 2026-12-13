"""SPHEREx (IRSA spectrophotometry tool, DR1, 435 measurements) vs the J2133+83 SED.
Binned SPHEREx points: clean measurements only (flags = SOURCE bit only), weighted mean per bin, 4-sigma clip.
Photosphere and dust model copied from sed_fit_j2133.py."""
import numpy as np
import matplotlib.pyplot as plt

h, c, k = 6.626e-34, 2.998e8, 1.381e-23
def bnu(l, T):
    nu = c / (l * 1e-6)
    return 2 * h * nu**3 / c**2 / np.expm1(h * nu / (k * T))

spx = np.array([[float(v) for v in r.split(',')] for r in """0.7646,3354.8,33,14,1.25
0.8318,3744.5,38.8,12,0.48
0.9025,4049.6,45.3,10,0.68
0.9787,4347.1,45.8,11,0.98
1.0644,4651.2,51.9,10,0.33
1.1397,4657.4,41.6,15,1.43
1.2414,4862.1,53.1,10,1.14
1.3498,5281.4,63,8,1.23
1.4617,5455.7,64.9,8,1.7
1.5949,5702.7,55,12,0.33
1.7013,5537.2,59,10,0.9
1.8607,5014.2,45.5,14,2.39
2.016,4579.5,43.4,13,1.29
2.1771,4109.7,38,14,2.09
2.3676,3498.1,33,15,2.78
2.5551,3189.8,31.3,13,1.23
2.7669,2807.5,30.7,11,0.58
3.0025,2490.1,34.6,7,1.57
3.2599,2143,24.5,11,2.25
3.527,1838.4,21.8,11,3.06
3.8048,1623,21.2,16,1.86
4.1039,1407.8,22.8,20,1.59
4.4541,1197.7,20.3,31,1.49
4.807,1048.6,19,49,2.12""".split()])
sl, sf, se = spx[:, 0], spx[:, 1], spx[:, 2]
# inflate errors by sqrt(reduced chi2) where scatter is larger than quoted errors, plus 2% calibration
se = np.sqrt((se * np.sqrt(np.maximum(spx[:, 4], 1)))**2 + (0.02 * sf)**2)

# ---- photometry and model, from sed_fit_j2133.py ----
J, eJ, H, eH, K, eK = 4742.0, 122.3, 5420.0, 184.7, 3901.0, 129.4
I1, I2, I3, I4, M1 = 1692.0, 1220.0, 793.8, 546.5, 509.0
eI1, eI2, eI3, eI4, eM1 = 3.246, 3.391, 6.796, 10.92, 9.289
wise = lambda m, zp: zp * 10**(-m / 2.5) * 1e6
W1, W2, W3 = wise(12.936, 309.54), wise(12.935, 171.787), wise(11.83, 31.674)
lam = {'J': 1.235, 'H': 1.662, 'K': 2.159, 'W1': 3.353, 'I1': 3.550, 'I2': 4.493,
       'W2': 4.603, 'I3': 5.731, 'I4': 7.872, 'W3': 11.56, 'M1': 23.68}
corr_lam = np.array([3.550, 4.493, 5.731, 7.872, 23.68])
corr_val = np.array([1.000, 1.034, 1.112, 1.208, 1.329])
corr = lambda l: np.interp(np.log(l), np.log(corr_lam), corr_val)
phot_from = lambda f, l0, l: f * (l0 / l)**2 * corr(l) / corr(l0)
pa = phot_from(I1, 3.55, 23.68)
pb = phot_from(W1, 3.55, 23.68) * (lam['W1'] / 3.55)**2
Ksm = -2.5 * np.log10(K * 1e-6 / 666.7)
pc = 7.17 * 10**(-(Ksm - 0.263) / 2.5) * 1e6
pred24 = np.mean([pa, pb, pc]); scale = pred24 / pa; ex24 = M1 - pred24
Teff, Td = 4636.0, 274.0

def star(l):
    l = np.atleast_1d(l)
    return np.where(l >= 3.55, phot_from(I1, 3.55, np.maximum(l, 3.55)) * scale,
                    I1 * scale * bnu(l, Teff) / bnu(3.55, Teff))
dust = lambda l: ex24 / bnu(23.68, Td) * bnu(l, Td)

# ---- numbers ----
print('SPHEREx vs broadband photometry (SPHEREx interpolated to the band center):')
for b, f in [('J', J), ('H', H), ('K', K), ('W1', W1), ('I1', I1), ('I2', I2), ('W2', W2)]:
    s = np.interp(lam[b], sl, sf)
    print(f'  {b:3s} {lam[b]:.2f} um: photometry {f:6.0f} uJy, SPHEREx {s:6.0f} uJy, ratio {s / f:.3f}')
red = sl > 3.4
r = sf[red] / star(sl[red])
print('\nSPHEREx / photosphere model (poster model, anchored on IRAC 3.6):')
for l, rr, e in zip(sl[red], r, se[red] / star(sl[red])):
    print(f'  {l:.2f} um: {rr:.3f} +- {e:.3f}   dust model adds {dust(l) / star(l)[0] * 100:.2f}%')
# slope check independent of the model: 3.5 -> 4.8 um vs 3.6 -> 4.5 IRAC color
print(f'\nSPHEREx 4.81/3.53 flux ratio {sf[-1] / sf[-5]:.3f}; plain K dwarf expectation '
      f'{(3.527 / 4.807)**2 * corr(4.807) / corr(3.527):.3f}; with 274 K dust '
      f'{(star(4.807)[0] + dust(4.807)) / (star(3.527)[0] + dust(3.527)) * (sf[-5] / star(3.527)[0]) / (sf[-5] / star(3.527)[0]):.3f}')
for l in [5, 6, 7, 8, 10]:
    print(f'  dust/star at {l} um: {dust(l) / star(l)[0] * 100:.1f}%')

# ---- figure ----
nu = lambda l: c / (l * 1e-6)
conv = lambda l, f: nu(l) * f * 1e-32
fig, ax = plt.subplots(figsize=(7.5, 5))
lg = np.logspace(np.log10(0.7), np.log10(30), 400)
ax.plot(lg, conv(lg, star(lg)), color='0.45', lw=1.6, label='Star alone (predicted)')
ax.plot(lg, conv(lg, dust(lg)), color='#c2410c', lw=1.2, ls='--', label='Dust blackbody, 274 K')
ax.plot(lg, conv(lg, star(lg) + dust(lg)), color='#1d4ed8', lw=1.2, label='Star + dust')
ax.axvspan(0.75, 5.0, color='#f59e0b', alpha=0.08, lw=0)
ax.text(1.9, 2.2e-14, 'SPHEREx range', ha='center', fontsize=9, color='#92400e')
ax.errorbar(sl, conv(sl, sf), yerr=conv(sl, se), fmt='o', ms=3.5, color='#f59e0b', mec='#92400e',
            mew=0.6, elinewidth=0.8, label='SPHEREx DR1 (binned, 348 points)', zorder=5)
for name, bands, fl, m, col in [('2MASS', 'JHK', [J, H, K], 'o', '0.15'),
                                 ('WISE', ['W1', 'W2', 'W3'], [W1, W2, W3], 's', '#7c3aed'),
                                 ('Spitzer IRAC', ['I1', 'I2', 'I3', 'I4'], [I1, I2, I3, I4], 'D', '#0f766e'),
                                 ('Spitzer MIPS 24', ['M1'], [M1], '*', '#b91c1c')]:
    ll = np.array([lam[b] for b in bands])
    ax.plot(ll, conv(ll, np.array(fl)), m, color=col, ms=7 if m == '*' else 5, label=name, zorder=6)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(0.7, 30); ax.set_ylim(3e-17, 3e-14)
ax.set_xlabel('Wavelength (µm)'); ax.set_ylabel(r'$\nu F_\nu$ (W m$^{-2}$)')
ax.set_title('J2133+83: SPHEREx spectrum on the SED', fontsize=11)
ax.set_xticks([1, 2, 3, 5, 8, 10, 20]); ax.set_xticklabels(['1', '2', '3', '5', '8', '10', '20'])
ax.legend(fontsize=8, loc='lower left', frameon=False)
ax.grid(alpha=0.2, which='both')
fig.tight_layout()
fig.savefig('figures/J2133_SPHEREx_SED.png', dpi=200)
