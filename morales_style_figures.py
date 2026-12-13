"""
morales_style_figures.py: poster figures redrawn in the style of Farisa Morales' debris disk figures
(Morales et al. 2016, ApJ 831, 97; JPL RPC 2020 poster): F_nu in mJy vs wavelength in um on log axes,
a gray photosphere line, black data symbols with down arrows for upper limits, a blue composite or
spectrum, red model curves, and gray "fans" of individual stars behind a blue median.

  fig_sed.png       J2133+83: (a) measured SED with SPHEREx, star, warm dust, and where a cold outer
                    belt would show up; (b) measured / star alone
  fig_shapes.png    Tyler's median SED shapes as a gray fan + blue median, J2133+83 in red
  fig_compare.png   warm dust temperature vs L_dust/L_star: Morales et al. 2016 warm belts, our
                    K-dwarf excess stars, and J2133+83
Run from the debris-disks folder (needs SEIP_data.csv, pipeline_all_out/, data/morales2016_stars.csv):
  python morales_style_figures.py figures/poster_v3
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import j2133_model as m

HERE = Path.cwd()
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'figures' / 'poster_v3'
OUT.mkdir(parents=True, exist_ok=True)

# Morales palette: matplotlib blue for spectra and composites, red for models, grays for the rest
BLUE, RED, GRAY, DARK, INK = '#1f77b4', '#d62728', '#9a9a9a', '#4d4d4d', '#1a1a1a'
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 17, 'axes.labelsize': 19, 'xtick.labelsize': 16, 'ytick.labelsize': 16,
    'legend.fontsize': 15, 'mathtext.default': 'regular', 'axes.linewidth': 1.2,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.major.size': 7, 'ytick.major.size': 7, 'xtick.minor.size': 4, 'ytick.minor.size': 4,
    'savefig.dpi': 300, 'axes.edgecolor': INK, 'text.color': INK, 'axes.labelcolor': INK})
J2133 = 'SSTSL2 J213307.73+830501.2'


def plain_ticks(ax, ticks):
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f'{v:g}'))
    ax.xaxis.set_minor_formatter(mt.NullFormatter())


def panel_letter(ax, s):
    ax.text(0.015, 0.97, s, transform=ax.transAxes, fontsize=19, fontweight='bold', va='top')


# ------------------------------------------------------------------------------------------- SED
def fig_sed():
    mjy = 1e-3                                   # model and photometry are in uJy
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.0, 7.0), gridspec_kw={'height_ratios': [2.1, 1], 'hspace': 0.08},
                               sharex=True)
    lg = np.logspace(np.log10(0.7), np.log10(220), 600)
    lstar = lg[lg >= 2.0]
    # where a cold outer belt would be: Herschel/PACS 70-160 um, no data for J2133+83
    a.axvspan(60, 200, color='#ececec', zorder=0, lw=0)
    a.text(110, 26, 'Herschel\n70 to 160 µm\n(no data)', ha='center', va='top',
           fontsize=14.5, color=DARK, linespacing=1.05)
    # 60 K outer belt with the same luminosity as the warm belt (illustration, from j2133_model)
    from scipy.integrate import quad
    c = m.c
    Lw = quad(lambda nu: m.dust(c / nu * 1e6), c / 1e-3, c / 0.5e-6, limit=500)[0]
    A = Lw / quad(lambda nu: m.bnu(c / nu * 1e6, 60.0), c / 3e-3, c / 1e-6, limit=500)[0]
    cold = A * m.bnu(lg, 60.0)
    a.plot(lg, cold * mjy, color=GRAY, lw=2, ls=(0, (1.5, 1.8)), zorder=2)
    a.text(112, 0.52, '60 K outer\nbelt, same\nbrightness', fontsize=14.5,
           color=DARK, ha='center', va='center', linespacing=1.05)
    a.plot(lstar, m.star(lstar) * mjy, color=GRAY, lw=2.2, zorder=3)
    a.plot(lg, m.dust(lg) * mjy, color=RED, lw=2, ls='--', zorder=3)
    a.plot(lstar, (m.star(lstar) + m.dust(lstar)) * mjy, color=RED, lw=2.2, zorder=4)
    a.text(42, 0.027, 'star alone', color='#6e6e6e', fontsize=15.5, rotation=-35, ha='center', va='center')
    a.text(6.1, 0.016, 'warm dust\n(~275 K)', color=RED, fontsize=15.5, ha='left', va='center', linespacing=1.0)
    a.text(11.5, 0.8, 'star + dust', color=RED, fontsize=15.5, ha='center', va='bottom')
    # SPHEREx spectrum drawn the way Morales draws the IRS spectrum: a line with its error band
    a.fill_between(m.sl, (m.sf - m.se) * mjy, (m.sf + m.se) * mjy, color=BLUE, alpha=0.25, lw=0, zorder=4)
    a.plot(m.sl, m.sf * mjy, color=BLUE, lw=2.4, zorder=5, label='SPHEREx')
    pts = [('2MASS', ['J', 'H', 'K'], [m.J, m.H, m.K], dict(marker=(6, 2, 0), ms=13, mew=2)),
           ('WISE', ['W1', 'W2', 'W3'], [m.W1, m.W2, m.W3], dict(marker='s', ms=10, mfc='white', mew=2)),
           ('Spitzer IRAC', ['I1', 'I2', 'I3', 'I4'], [m.I1, m.I2, m.I3, m.I4], dict(marker='D', ms=9, mfc=INK)),
           ('Spitzer MIPS', ['M1'], [m.M1], dict(marker='o', ms=12, mfc=INK))]
    for name, bands, fl, kw in pts:
        ll = np.array([m.lam[x] for x in bands])
        a.plot(ll, np.array(fl) * mjy, ls='none', color=INK, zorder=6, label=name, **kw)
    a.errorbar([m.lam['W4']], [m.W4_ul * mjy], yerr=[[m.W4_ul * mjy * 0.45], [0]], uplims=[True], fmt='v',
               ms=10, color=INK, mfc='white', mew=2, capsize=0, lw=2, zorder=6, label='WISE limit')
    a.set_xscale('log'); a.set_yscale('log')
    a.set_xlim(0.7, 220); a.set_ylim(0.006, 30)
    a.set_ylabel(r'$F_\nu$ (mJy)')
    a.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f'{v:g}'))
    a.legend(loc='lower left', frameon=False, fontsize=15, handlelength=1.3, labelspacing=0.22,
             borderaxespad=0.3)
    a.text(0.015, 0.97, '(a)  J2133+83', transform=a.transAxes, fontsize=19, fontweight='bold', va='top')

    # (b) measured / star alone: the Morales "subtract the star" step, as a ratio people can read
    ll = lg[(lg >= 3.0) & (lg <= 30)]
    b.axhline(1, color=GRAY, lw=2)
    b.plot(ll, (m.star(ll) + m.dust(ll)) / m.star(ll), color=RED, lw=2.2)
    red = m.sl > 3.0
    rs = m.sf[red] / m.star(m.sl[red]); re = m.se[red] / m.star(m.sl[red])
    b.fill_between(m.sl[red], rs - re, rs + re, color=BLUE, alpha=0.25, lw=0)
    b.plot(m.sl[red], rs, color=BLUE, lw=2.4)
    for name, bands, fl, kw in pts[1:]:
        lb = np.array([m.lam[x] for x in bands])
        r = np.array(fl) / m.star(lb)
        b.plot(lb, r, ls='none', color=INK, zorder=6, **kw)
    b.errorbar([m.lam['M1']], [m.M1 / m.star(m.lam['M1'])[0]], yerr=[m.eM1 / m.star(m.lam['M1'])[0] * 3],
               fmt='none', ecolor=INK, lw=1.5, capsize=3)
    for lab, x, y, dx, dy in [('1.25x', m.lam['I4'], m.I4 / m.star(m.lam['I4'])[0], 0.0, 1.45),
                              ('2.8x', m.lam['W3'], m.W3 / m.star(m.lam['W3'])[0], 0.0, 1.5),
                              (f"{m.M1 / m.star(m.lam['M1'])[0]:.1f}x", m.lam['M1'], m.M1 / m.star(m.lam['M1'])[0], 0.0, 1.4)]:
        b.text(x, y * dy, lab, ha='center', va='bottom', fontsize=15, fontweight='bold')
    b.set_yscale('log'); b.set_ylim(0.7, 40)
    b.set_yticks([1, 3, 10, 30]); b.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f'{v:g}'))
    b.yaxis.set_minor_formatter(mt.NullFormatter())
    b.set_ylabel('Measured ÷\nstar alone', fontsize=17)
    b.set_xlabel(r'Wavelength, $\lambda$ (µm)')
    plain_ticks(b, [1, 2, 3, 5, 10, 20, 50, 100, 200])
    panel_letter(b, '(b)')
    fig.savefig(OUT / 'fig_sed.png', bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)
    print('cold belt check: 60 K belt at 24 um', float(A * m.bnu(23.68, 60.0)), 'uJy vs excess', m.ex24,
          '; at 70/100 um', float(A * m.bnu(70, 60.0)), float(A * m.bnu(100, 60.0)), 'uJy')


# ---------------------------------------------------------------------------------- SED shapes
def fig_shapes():
    """Same math as tyler_average_sed_shape_v2.py / poster_figures.sed_shapes (F_nu / F_3.6, warm vs cool
    K stars, median and 16-84%), drawn as a gray fan of individual stars behind a blue median."""
    df = pd.read_csv(HERE / 'SEIP_data.csv')
    zp = {'BPmag': ('bp', 3552.0), 'Gmag': ('g', 3229.0), 'RPmag': ('rp', 2555.0)}
    for mc, (fc, f0) in zp.items():
        df[fc] = f0 * 1e6 * 10 ** (-0.4 * df[mc])
    bands = {'bp': 0.511, 'g': 0.622, 'rp': 0.777, 'i1_f_ap2': 3.6, 'i2_f_ap2': 4.5, 'i3_f_ap2': 5.8,
             'i4_f_ap2': 8.0, 'm1_f_psf': 24.0}
    cols, lam = list(bands), np.array(list(bands.values()))
    v = df[df['i1_f_ap2'] > 0].copy()
    for cc in cols:
        v[cc] = v[cc].where(v[cc] > 0)
    nf = v[cols].div(v['i1_f_ap2'], axis=0)
    nf['Teff'] = v['Teff']; nf['objid'] = v['objid']
    groups = [('Warm K: 4500 to 5200 K', nf[(nf['Teff'] >= 4500) & (nf['Teff'] <= 5200)]),
              ('Cool K: 3700 to 4500 K', nf[(nf['Teff'] >= 3700) & (nf['Teff'] < 4500)])]
    j = nf[nf['objid'] == J2133]
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.2), sharey=True, gridspec_kw={'wspace': 0.06})
    for ax, (title, s), letter in zip(axes, groups, ['(a)', '(b)']):
        pick = s.iloc[rng.choice(len(s), size=min(250, len(s)), replace=False)]
        for _, row in pick.iterrows():
            y = row[cols].to_numpy(float)
            ok = np.isfinite(y)
            ax.plot(lam[ok], y[ok], color=GRAY, lw=0.6, alpha=0.35, zorder=1)
        med = s[cols].median().to_numpy(float)
        p16, p84 = s[cols].quantile(0.16).to_numpy(float), s[cols].quantile(0.84).to_numpy(float)
        ax.fill_between(lam, p16, p84, color='#7f7f7f', alpha=0.35, lw=0, zorder=2)
        ax.plot(lam, med, color=BLUE, lw=3, marker='o', ms=6, zorder=3, label=f'Median (n = {len(s):,})')
        if False:
            y = j.iloc[0][cols].to_numpy(float)
            ax.plot(lam, y, color=RED, lw=2.5, marker='*', ms=15, zorder=4, label='J2133+83')
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlim(0.45, 30); ax.set_ylim(3e-4, 30)
        plain_ticks(ax, [0.5, 1, 3.6, 8, 24])
        ax.set_title(title, fontsize=16, pad=6)
        ax.legend(loc='lower center', frameon=False, fontsize=15, handlelength=1.3)
        panel_letter(ax, letter)
        ax.set_xlabel(r'$\lambda$ (µm)')
    axes[0].set_ylabel(r'$F_\nu$ / $F_\nu$(3.6 µm)')
    axes[0].yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f'{v:g}'))
    fig.savefig(OUT / 'fig_shapes.png', bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)
    if not j.empty:
        print('J2133+83 normalized 8 and 24 um:', j.iloc[0]['i4_f_ap2'], j.iloc[0]['m1_f_psf'],
              '| warm median:', groups[0][1]['i4_f_ap2'].median(), groups[0][1]['m1_f_psf'].median())


# ----------------------------------------------------------------------- compare with Morales 2016
def fig_compare():
    mo = pd.read_csv(HERE / 'data' / 'morales2016_stars.csv')
    w = mo.dropna(subset=['T_warm_K', 'L_warm_over_Lstar']).copy()
    two = w['architecture'].str.startswith('Two')
    d = pd.read_csv(HERE / 'pipeline_all_out' / 'all_clean_stars.csv',
                    usecols=['objid', 'comparable', 'excess', 'f_dust', 'T_dust'])
    ours = d[d['comparable'].astype(bool) & d['excess'].astype(bool)].dropna(subset=['f_dust', 'T_dust'])
    others = ours[ours['objid'] != J2133]
    j = ours[ours['objid'] == J2133]
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.axhspan(1, 30, color='#f0f0f0', zorder=0, lw=0)
    ax.text(95, 13, 'extreme debris disks (1% and up)', fontsize=15.5, color=DARK, va='center')
    ax.scatter(w.loc[~two, 'T_warm_K'], 100 * w.loc[~two, 'L_warm_over_Lstar'], s=70, facecolor='white',
               edgecolor=DARK, lw=1.5, zorder=3, label='Morales+16, single belt')
    ax.scatter(w.loc[two, 'T_warm_K'], 100 * w.loc[two, 'L_warm_over_Lstar'], s=70, color=DARK,
               edgecolor='white', lw=0.8, zorder=3, label='Morales+16, two-belt')
    ax.scatter(others['T_dust'], 100 * others['f_dust'], s=90, marker='s', color=BLUE, edgecolor='white',
               lw=0.8, zorder=4, label='Our pipeline, others')
    tags = {'SSTSL2 J210145.40+680420.9': ('young star\n(NGC 7023)', (0, -12), 'center'),
            'SSTSL2 J215532.31+645019.9': ('blend', (0, 12), 'center'),
            'SSTSL2 J171633.55-265825.2': ('A star', (0, 12), 'center')}
    for _, r in others.iterrows():
        if r['objid'] in tags:
            t, off, ha = tags[r['objid']]
            ax.annotate(t, (r['T_dust'], 100 * r['f_dust']), xytext=off, textcoords='offset points', ha=ha,
                        va='bottom' if off[1] > 0 else 'top', fontsize=15, color=BLUE, linespacing=1.0)
    if not j.empty:
        ax.scatter(j['T_dust'], 100 * j['f_dust'], s=520, marker='*', color=RED, edgecolor='white', lw=1.2,
                   zorder=5, label='J2133+83')
        ax.annotate('J2133+83', (float(j['T_dust'].iloc[0]), 100 * float(j['f_dust'].iloc[0])),
                    xytext=(-16, 8), textcoords='offset points', ha='right', fontsize=17, fontweight='bold', color=RED)
    ax.set_yscale('log')
    ax.set_xlim(80, 490); ax.set_ylim(1e-4, 30)
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
    ax.set_yticklabels(['0.0001%', '0.001%', '0.01%', '0.1%', '1%', '10%'])
    ax.yaxis.set_minor_formatter(mt.NullFormatter())
    ax.set_xlabel('Warm dust temperature (K)')
    ax.set_ylabel(r'$L_{\rm dust}/L_\star$')
    ax.legend(loc='lower right', bbox_to_anchor=(1.01, -0.01), frameon=False, fontsize=14.5,
              handletextpad=0.3, borderpad=0.3, labelspacing=0.3)
    fig.savefig(OUT / 'fig_compare.png', bbox_inches='tight', pad_inches=0.08)
    plt.close(fig)
    print(f'compare: {len(w)} Morales warm belts (max L/L* {w["L_warm_over_Lstar"].max():.1e}, '
          f'{(w["T_warm_K"] > 274).sum()} warmer than 274 K); {len(others)} other K-star warm excesses; '
          f'J2133+83 f={float(j["f_dust"].iloc[0]) if not j.empty else None}, T={float(j["T_dust"].iloc[0]) if not j.empty else None}')


if __name__ == '__main__':
    jobs = {'sed': fig_sed, 'shapes': fig_shapes, 'compare': fig_compare}
    for k in (sys.argv[2:] or jobs):
        jobs[k]()
