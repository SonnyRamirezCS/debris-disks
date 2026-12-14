"""
SEDs of our two best candidates side by side for the poster (Skorpen, Dec 14 comment:
"Add the SED of the second candidate here. If you set the y-axis to the same bounds,
they can share the same axes labels. Please also add their abbreviated names as titles").

Same method as j2133_numbers.py, run for both stars:
  star alone = Rayleigh-Jeans from IRAC 3.6, corrected with the plain K dwarf calibration
               (clean stars, S/N >= 5, clipped), averaged over the IRAC 3.6 / WISE W1 / Ks
               predictions at 24 um
  dust       = single blackbody fit to the 8, 12 and 24 um excess
  f          = L_dust / L_star from the blackbody scaled to the 24 um excess, integrated
               over all wavelengths, over the star's bolometric flux from Gaia G
J2133+83 keeps j2133_numbers.py's BC_G = -0.16. J0845-78 (5,200 K) uses the Andrae et al.
(2018) Gaia DR2 polynomial, which gives about -0.01 at that temperature.

Run from the debris-disks folder:  python two_candidate_sed.py
Makes figures/poster/two_candidates_sed.png
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data' / 'kdwarf_sfr.csv'
OUT = HERE / 'figures' / 'poster' / 'two_candidates_sed.png'

KS_ZP, M24_ZP = 666.7, 7.17     # Jy
CAL_SN = 5
h, c, k_B = 6.626e-34, 2.998e8, 1.381e-23
LAM = {'J': 1.235, 'H': 1.662, 'K': 2.159, 'W1': 3.353, 'I1': 3.550, 'I2': 4.493, 'W2': 4.603,
       'I3': 5.731, 'I4': 7.872, 'W3': 11.56, 'W4': 22.08, 'M1': 23.68}
BANDS = {'I2': 'i2_f_ap2', 'I3': 'i3_f_ap2', 'I4': 'i4_f_ap2', 'M1': 'm1_f_psf'}
WISE_ZP = {'W1': 309.54, 'W2': 171.787, 'W3': 31.674, 'W4': 8.363}

# AllWISE profile-fit magnitudes (mag, error). W4 has no error in both rows -> upper limit.
# J2133+83: CDS portal row at 0.3" (same values as j2133_numbers.py)
# J0845-78: IRSA allwise_p3as_psd row at 0.3", queried Dec 14 2026 (cc_flags dd00, W3 S/N 3.2)
CANDIDATES = [
    ('J2133+83', 'SSTSL2 J213307.73+830501.2', -0.16,
     {'W1': (12.936, 0.023), 'W2': (12.935, 0.024), 'W3': (11.83, 0.225), 'W4': (9.4, None)}),
    ('J0845-78', 'SSTSL2 J084517.41-785937.1', None,
     {'W1': (12.528, 0.032), 'W2': (12.567, 0.031), 'W3': (12.442, 0.338), 'W4': (8.922, None)}),
]


def bnu(lam_um, T):
    nu = c / (lam_um * 1e-6)
    return 2 * h * nu**3 / c**2 / np.expm1(h * nu / (k_B * T))


def mag(f_ujy, zp):
    return -2.5 * np.log10(f_ujy * 1e-6 / zp)


def wise(m, zp):
    return zp * 10**(-m / 2.5) * 1e6


def bc_g_andrae(teff):
    d = teff - 5772.0
    return 6.000e-02 + 6.731e-05 * d - 6.647e-08 * d**2 + 2.859e-11 * d**3 - 7.197e-15 * d**4


def as_bool(s):
    return s.astype(str).str.lower().isin(['true', '1', '1.0'])


df = pd.read_csv(DATA).copy()
df['clean'] = as_bool(df['clean'])
for b, col in BANDS.items():
    df['r_' + b] = df[col] / (df['i1_f_ap2'] * (LAM['I1'] / LAM[b])**2)
df['rj24'] = df['i1_f_ap2'] * (LAM['I1'] / LAM['M1'])**2
df['Ks24'] = mag(df['k'], KS_ZP) - mag(df['m1_f_psf'], M24_ZP)
clean = df[df.clean]


def calibrate(exclude):
    """Plain-star measured/RJ ratios (clipped, S/N >= 5), as ADOPTED in j2133_numbers.py."""
    s = clean[~clean.objid.isin(exclude)]
    c24 = 1.329
    for _ in range(30):
        seen = s[s.rj24 * c24 / s.m1_df_psf >= CAL_SN]
        plain = seen
        for _ in range(30):
            med = plain.r_M1.median()
            sig = 1.4826 * (plain.r_M1 - med).abs().median()
            keep = seen[(seen.r_M1 - med).abs() < 3 * sig]
            if len(keep) == len(plain):
                break
            plain = keep
        new_c24 = plain.r_M1.median()
        if abs(new_c24 - c24) < 1e-4:
            break
        c24 = new_c24
    out = {'n': len(plain), 'Ks24': plain.Ks24.median()}
    for b in BANDS:
        v = plain['r_' + b]
        out[b] = v.median()
        out['sd_' + b] = 1.4826 * (v - v.median()).abs().median()
    return out


# j2133_numbers.py leaves only J2133+83 out of the calibration; leave out both candidates here
cal = calibrate([objid for _, objid, _, _ in CANDIDATES])
lam_c = np.array([LAM['I1'], LAM['I2'], LAM['I3'], LAM['I4'], LAM['M1']])
corr = lambda l: np.interp(np.log(l), np.log(lam_c), [1.0, cal['I2'], cal['I3'], cal['I4'], cal['M1']])
frac = lambda l: np.interp(np.log(l), np.log(lam_c),
                           [0.0] + [cal['sd_' + b] / cal[b] for b in ['I2', 'I3', 'I4', 'M1']])
print(f"Calibration: {cal['n']} plain stars, 24 um ratio {cal['M1']:.3f}, Ks-[24] {cal['Ks24']:.3f}")


def fit(objid, bc, wmags):
    r = df[df.objid == objid].iloc[0]
    p = {'J': (r.j, r.dj), 'H': (r.h, r.dh), 'K': (r.k, r.dk),
         'I1': (r.i1_f_ap2, r.i1_df_ap2), 'I2': (r.i2_f_ap2, r.i2_df_ap2),
         'I3': (r.i3_f_ap2, r.i3_df_ap2), 'I4': (r.i4_f_ap2, r.i4_df_ap2), 'M1': (r.m1_f_psf, r.m1_df_psf)}
    for b in ['W1', 'W2', 'W3']:
        m, e = wmags[b]
        f = wise(m, WISE_ZP[b])
        p[b] = (f, (wise(m - e, WISE_ZP[b]) - wise(m + e, WISE_ZP[b])) / 2)
    w4_ul = wise(wmags['W4'][0], WISE_ZP['W4'])
    I1, W1, K, M1, eM1 = p['I1'][0], p['W1'][0], p['K'][0], p['M1'][0], p['M1'][1]
    preds = np.array([
        I1 * (LAM['I1'] / LAM['M1'])**2 * cal['M1'],
        W1 * (LAM['W1'] / LAM['I1'])**2 * (LAM['I1'] / LAM['M1'])**2 * cal['M1'],
        M24_ZP * 10**(-(mag(K, KS_ZP) - cal['Ks24']) / 2.5) * 1e6])
    pred24 = preds.mean()
    ex24 = M1 - pred24
    e_ex24 = np.sqrt(eM1**2 + (0.04 * M1)**2 + (frac(LAM['M1']) * pred24)**2)
    scale = pred24 / preds[0]
    ex = {}
    for b, calib in [('I4', 0.03), ('W3', 0.024)]:
        f, e = p[b]
        pr = I1 * (LAM['I1'] / LAM[b])**2 * corr(LAM[b]) * scale
        ex[b] = (f - pr, np.sqrt(e**2 + (calib * f)**2 + (max(frac(LAM[b]), 0.05) * pr)**2))
    pts = [(LAM['I4'], *ex['I4']), (LAM['W3'], *ex['W3']), (LAM['M1'], ex24, e_ex24)]
    y = np.array([q[1] for q in pts])
    s = np.array([q[2] for q in pts])
    Ts = np.arange(40, 800, 1.0)
    chi2 = []
    for T in Ts:
        model = np.array([bnu(q[0], T) for q in pts])
        amp = np.sum(model * y / s**2) / np.sum(model**2 / s**2)
        chi2.append(np.sum(((y - amp * model) / s)**2))
    chi2 = np.array(chi2)
    Tbest = Ts[np.argmin(chi2)]
    ok = Ts[chi2 < chi2.min() + 1]
    bc = bc_g_andrae(r.Teff) if bc is None else bc
    F_star = 2.518e-8 * 10**(-0.4 * (r.Gmag - r.AG + bc))
    flum = lambda T: ex24 * 1e-32 / bnu(LAM['M1'], T) * 5.670e-8 * T**4 / np.pi / F_star
    return dict(p=p, w4_ul=w4_ul, I1=I1, Teff=r.Teff, scale=scale, ratio=M1 / pred24,
                ratio_rng=(M1 / preds.max(), M1 / preds.min()), ex24=ex24, sig24=ex24 / e_ex24,
                ex=ex, T=Tbest, Tlo=ok.min(), Thi=ok.max(), chi2=chi2.min(), bc=bc,
                f=flum(Tbest), f_lo=min(flum(ok.min()), flum(ok.max())),
                f_hi=max(flum(ok.min()), flum(ok.max())))


res = {}
for short, objid, bc, wmags in CANDIDATES:
    q = fit(objid, bc, wmags)
    res[short] = q
    print(f"\n{short}: Teff {q['Teff']:.0f} K, BC_G {q['bc']:.2f}")
    print(f"  24 um: {q['ratio']:.1f}x the star alone ({q['ratio_rng'][0]:.1f}-{q['ratio_rng'][1]:.1f}x), "
          f"excess {q['ex24']:.0f} uJy = {q['sig24']:.0f} sigma")
    for b, (v, e) in q['ex'].items():
        print(f'  {b} excess {v:6.0f} +- {e:4.0f} uJy ({v / e:4.1f} sigma)')
    print(f"  dust T = {q['T']:.0f} K (1-sigma {q['Tlo']:.0f}-{q['Thi']:.0f} K), chi2 {q['chi2']:.2f}")
    print(f"  f = Ldust/Lstar = {100 * q['f']:.2f}% (1-sigma T range: {100 * q['f_lo']:.2f}-{100 * q['f_hi']:.2f}%)")

# ---------------------------------------------------------------- figure (poster size)
plt.rcParams.update({'font.family': 'sans-serif',
                     'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                     'mathtext.fontset': 'dejavusans'})
fig, axes = plt.subplots(1, 2, figsize=(9.3, 4.5), sharey=True)
lg = np.logspace(0, np.log10(40), 300)
nufnu = lambda l, f: c / (l * 1e-6) * f * 1e-32
DATA_STYLE = [('2MASS', ['J', 'H', 'K'], 'o', '0.2'),
              ('WISE', ['W1', 'W2', 'W3'], 's', '#7c3aed'),
              ('Spitzer IRAC', ['I1', 'I2', 'I3', 'I4'], 'D', '#0f766e'),
              ('Spitzer MIPS 24', ['M1'], '*', '#b91c1c')]
for ax, (short, *_rest) in zip(axes, CANDIDATES):
    q = res[short]
    I1, Teff, scale = q['I1'], q['Teff'], q['scale']
    ph = np.where(lg >= 3.55, I1 * (3.55 / np.maximum(lg, 3.55))**2 * corr(np.maximum(lg, 3.55)) * scale,
                  I1 * scale * bnu(lg, Teff) / bnu(3.55, Teff))
    dust = q['ex24'] / bnu(LAM['M1'], q['T']) * bnu(lg, q['T'])
    ax.plot(lg, nufnu(lg, ph), color='0.45', lw=2.4, label='Star alone (predicted)')
    ax.plot(lg, nufnu(lg, dust), color='#c2410c', lw=2.0, ls='--', label='Dust blackbody')
    ax.plot(lg, nufnu(lg, ph + dust), color='#1d4ed8', lw=2.0, label='Star + dust')
    for lab, bands, mk, col in DATA_STYLE:
        L = np.array([LAM[b] for b in bands])
        fl = np.array([q['p'][b][0] for b in bands])
        er = np.array([q['p'][b][1] for b in bands])
        ax.errorbar(L, nufnu(L, fl), yerr=nufnu(L, er), fmt=mk, color=col,
                    ms=15 if mk == '*' else 8, label=lab, capsize=3, lw=1.5)
    ax.errorbar([LAM['W4']], [nufnu(LAM['W4'], q['w4_ul'])], yerr=[nufnu(LAM['W4'], q['w4_ul']) * 0.35],
                uplims=[True], fmt='v', color='#7c3aed', ms=8, label='WISE 22 µm (upper limit)', lw=1.5)
    # J0845-78 only has a 24 um excess, so its temperature is only an upper limit (1-sigma < ~200 K)
    tlabel = f"dust ≈ {q['T']:.0f} K" if q['Tlo'] > 100 else f"dust < {10 * round(q['Thi'] / 10):.0f} K"
    ax.text(0.97, 0.95, tlabel, transform=ax.transAxes, ha='right', va='top',
            fontsize=16, color='#c2410c')
    ax.set_title(short, fontsize=21, fontweight='bold', pad=6)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(1, 40)
    ax.set_xticks([1, 2, 5, 10, 20])
    ax.set_xticklabels(['1', '2', '5', '10', '20'])
    ax.tick_params(labelsize=16)
    ax.grid(alpha=0.2, which='both')
axes[0].set_ylim(1e-17, 4e-14)
fig.supxlabel('Wavelength (µm)', fontsize=18)
axes[0].set_ylabel(r'$\nu F_\nu$ (W m$^{-2}$)', fontsize=18)
handles, labels = axes[0].get_legend_handles_labels()
axes[0].legend(handles[:3], labels[:3], fontsize=14, loc='lower left', frameon=False, handlelength=1.6)
axes[1].legend(handles[3:], labels[3:], fontsize=14, loc='lower left', frameon=False, handlelength=1.2)
fig.tight_layout(w_pad=0.6)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=300, facecolor='white')
print(f'\nSaved {OUT.relative_to(HERE).as_posix()}')
