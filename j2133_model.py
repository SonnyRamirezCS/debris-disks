"""J2133+83 photometry and the poster's star + dust model (copied from spherex_j2133.py / sed_fit_j2133.py)."""
import numpy as np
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
se = np.sqrt((se * np.sqrt(np.maximum(spx[:, 4], 1)))**2 + (0.02 * sf)**2)
J, eJ, H, eH, K, eK = 4742.0, 122.3, 5420.0, 184.7, 3901.0, 129.4
I1, I2, I3, I4, M1 = 1692.0, 1220.0, 793.8, 546.5, 509.0
eI1, eI2, eI3, eI4, eM1 = 3.246, 3.391, 6.796, 10.92, 9.289
wise = lambda m, zp: zp * 10**(-m / 2.5) * 1e6
W1, W2, W3 = wise(12.936, 309.54), wise(12.935, 171.787), wise(11.83, 31.674)
W4_ul = wise(9.4, 8.363)
lam = {'J': 1.235, 'H': 1.662, 'K': 2.159, 'W1': 3.353, 'I1': 3.550, 'I2': 4.493,
       'W2': 4.603, 'I3': 5.731, 'I4': 7.872, 'W3': 11.56, 'W4': 22.08, 'M1': 23.68}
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
    l = np.atleast_1d(np.asarray(l, float))
    return np.where(l >= 3.55, phot_from(I1, 3.55, np.maximum(l, 3.55)) * scale,
                    I1 * scale * bnu(l, Teff) / bnu(3.55, Teff))
def dust(l, T=Td):
    return ex24 / bnu(23.68, Td) * bnu(np.asarray(l, float), Td) if T == Td else None
