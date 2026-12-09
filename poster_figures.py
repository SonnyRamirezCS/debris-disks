"""
poster_figures.py: poster-size figures for the Dec 18 poster (Skorpen's template is 36 x 21 in).

Each figure is drawn at about the size it will print (9 to 10 in wide) with 16 to 20 pt text at
300 dpi, so it reads from a few feet away. Everything goes in figures/poster/ and nothing in
figures/ is touched.

  funnel.png             17,464 Spitzer sources down to J2133+83            (pipeline_all.py)
  image_check.png        J2133+83 and J0845-78 vs stars in their own image  (psf_subtract.py)
  fake_disk_limit.png    faintest fake disk each version finds              (fake_disks.py)
  dust_brightness.png    J2133+83's dust vs every other star with an excess (pipeline_all.py)
  dust_location.png      where the dust sits vs the habitable zone
  J2133_SED_rerun_poster.png   j2133_numbers.py's SED plot, rerun with poster-size text
  J2133_cutouts.png      J2133+83 at 3.6, 8.0 and 24 um, north up             (data/*_seip_*.fits)
  Average_Sed_Shapes_poster.png  Tyler's median SED shapes at poster size     (SEIP_data.csv)

Dec 7 revision (Skorpen's comments): funnel, fake_disk_limit, dust_brightness, cutouts and
sed_shapes are drawn at the size they print on the poster, so the point sizes in the code are
the real sizes (16 to 19 pt, close to the SED). The percentages are fractional luminosity,
f = L_dust / L_star.

Run from the debris-disks folder after these have been run at least once:
  python pipeline_all.py SEIP_data.csv pipeline_all_out
  set CROWD=1000000 && python pipeline_all.py SEIP_data.csv pipeline_all_nocrowd   (Windows cmd)
  python vetting/psf_subtract.py
  python fake_disks.py
Then:
  python poster_figures.py            (all of them)
  python poster_figures.py funnel sed (just some)
  python poster_figures.py note       (Research Note Figure 1, in figures/note/)
"""
import runpy
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text

HERE = Path(__file__).resolve().parent
OUT = HERE / 'figures' / 'poster'

J2133 = 'SSTSL2 J213307.73+830501.2'
ID8 = 'SSTSL2 J080902.47-485817.2'      # NGC 2547-ID8, the known giant-impact disk (Meng et al. 2014)
YOUNG = 'SSTSL2 J210145.40+680420.9'    # young star next to NGC 7023 (Iris Nebula)
WEAK = 'SSTSL2 J215532.31+645019.9'     # G star, 2.5x at 24 um; a blend with a neighbor 5.6" SW (fetch_seip.py --vet)

# colors: the first three slots of a colorblind-checked palette, plus gray for everything else
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
INK, INK2, MUTED, GRID = '#191919', '#555555', '#a3a3a3', '#e8e8e8'
RAMP = ['#84b9f3', '#6aabf1', '#519ced', '#338ced', '#257de0', '#2370cd', '#1757ac']

STYLE = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
         'font.size': 17, 'axes.labelsize': 18, 'xtick.labelsize': 17, 'ytick.labelsize': 17,
         'legend.fontsize': 16, 'mathtext.default': 'regular', 'axes.edgecolor': '#b5b5b5', 'axes.labelcolor': INK,
         'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK, 'axes.linewidth': 1.2,
         'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white',
         'axes.facecolor': 'white', 'savefig.dpi': 300}

# star numbers used below (from j2133_numbers.py and pipeline_all.py)
L_STAR = 0.24          # J2133+83 luminosity in Suns (Gaia M_G 6.45, BC_G -0.16)


def save(fig, name, out=None):
    d = out or OUT
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / name, dpi=300, bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)
    print(f'  saved {(d / name).relative_to(HERE).as_posix()}')


# ----------------------------------------------------------------------------------------------
def funnel(k=1.0, name='funnel.png', out=None, width=8.0):
    """17,464 SEIP sources down to one debris disk candidate, drawn at print size (Dec 7 revision).
    Layout is in inches so one-line and two-line rows each get the room they need."""
    f = pd.read_csv(HERE / 'pipeline_all_out' / 'funnel.csv')
    n = dict(zip(f['step'], f['n']))
    rows = [(n['SEIP sources'], 'Spitzer sources in the SEIP catalog'),
            (n['main sequence, good parallax'], 'main-sequence stars, good Gaia distance'),
            (n['clean'], 'not in crowded fields, young regions\nor the Milky Way disk'),
            (n['star seen at 24 um'], "Spitzer sees the star's own 24 µm light"),
            (n['real 24 um excess'], 'real excess at 24 µm'),
            (n['warm dust, f >= 0.1%'], 'warm dust (8 µm excess too) and\n' + r'$L_{\rm dust}/L_\star \geq 0.1\%$'),
            (1, 'J2133+83')]
    one, two, bar_h = 0.44 * k, 0.66 * k, 0.32 * k
    heights = [two if '\n' in lab else one for _, lab in rows]
    note_h = 0.0
    H = sum(heights) + note_h + 0.05 * k
    W = width * k
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')
    bar_max, num_x, lab_x = 1.85 * k, 2.72 * k, 2.88 * k
    wmax = np.log10(rows[0][0]) + 0.6
    y = H
    for i, ((num, lab), h) in enumerate(zip(rows, heights)):
        yc = y - h / 2
        last = i == len(rows) - 1
        w = bar_max * (np.log10(num) + 0.6) / wmax
        ax.add_patch(plt.Rectangle((0.02 * k, yc - bar_h / 2), w, bar_h, lw=0,
                                   color=ORANGE if last else RAMP[min(i, len(RAMP) - 1)]))
        ax.text(num_x, yc, f'{num:,}', ha='right', va='center', fontsize=20 * k, fontweight='bold')
        ax.text(lab_x, yc, lab, ha='left', va='center', fontsize=17 * k,
                fontweight='bold' if last else 'normal', linespacing=1.0)
        y -= h
    d = out or OUT
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / name, dpi=300)
    plt.close(fig)
    print(f'  saved {(d / name).relative_to(HERE).as_posix()} ({W:.2f} x {H:.2f} in)')


# ----------------------------------------------------------------------------------------------
def fake_disk_limit(size=(7.3, 2.95)):
    """Faintest fake disk each version finds in at least LEVEL% of the normal stars.
    The y axis is the fractional luminosity f = L_dust / L_star that fake_disks.py injects."""
    sys.path.insert(0, str(HERE))
    import fake_disks as fd
    summ = pd.read_csv(HERE / 'data' / 'fake_disks_summary.csv')
    res = pd.read_csv(HERE / 'data' / 'fake_disks.csv', usecols=lambda c: c in ('kind', 'T_in', 'f_in', 'host'))
    j = res[res['kind'] == 'J2133 copy'].iloc[0]
    j_T, j_f = float(j['T_in']), float(j['f_in'])
    n_hosts = res['host'].nunique()
    T = np.array(fd.T_GRID, float)

    def curve(col):
        ys = []
        for iT in range(len(fd.T_GRID)):
            c = summ[summ['iT'] == iT].sort_values('iF')
            i = fd.faintest(c[col].to_numpy(), fd.LEVEL)
            ys.append(np.nan if i is None else 100 * fd.F_GRID[i])
        return np.array(ys)

    v1, v2, cut = curve('pct_found_v1'), curve('pct_found_v2'), curve('pct_cut')
    print(f'  Fake disk test ({n_hosts} normal stars, found in >= {fd.LEVEL}% of them):')
    for t, a, b in zip(T, v1, v2):
        print(f'    {t:4.0f} K: version 1 down to f = {a:.2g}%, version 2 down to f = {b:.2g}%')
    print(f'    J2133+83 copy: {j_T:.0f} K, f = {100 * j_f:.2g}%')

    fig, ax = plt.subplots(figsize=size)
    ax.plot(T, cut, color=INK2, lw=2, ls=(0, (5, 3)), zorder=2)
    ax.plot(T, v1, color=MUTED, lw=3.5, marker='o', ms=11, mec='white', mew=2, zorder=3)
    ax.plot(T, v2, color=BLUE, lw=3.5, marker='o', ms=11, mec='white', mew=2, zorder=4)
    ax.plot(j_T, 100 * j_f, marker='*', ms=24, mfc=ORANGE, mec='white', mew=1.5, ls='', zorder=5)
    ax.annotate('J2133+83', (j_T, 100 * j_f), xytext=(12, 4), textcoords='offset points',
                fontsize=17, fontweight='bold', color=INK)
    k = 2                                   # label the lines at 200 K, where they are apart
    for y, lab, c, va in ((v1[k] * 1.12, 'Version 1', INK2, 'bottom'), (v2[k] / 1.12, 'Version 2', BLUE, 'top'),
                          (cut[k] / 1.12, 'excess cut alone', INK2, 'top')):
        if np.isfinite(y):
            ax.text(T[k], y, lab, fontsize=17, color=c, va=va, ha='center',
                    fontweight='bold' if c == BLUE else 'normal')
    ax.set_yscale('log')
    ax.set_xlim(80, 520)
    ax.set_ylim(0.022, 1.5)
    ax.set_xticks(T)
    ax.set_yticks([0.03, 0.1, 0.3, 1])
    ax.set_yticklabels(['0.03%', '0.1%', '0.3%', '1%'])
    ax.minorticks_off()
    ax.set_xlabel('Fake dust temperature (K)')
    ax.set_ylabel('Faintest disk found\n' + r'($L_{\rm dust}/L_\star$)')
    ax.grid(axis='y', color=GRID, lw=1)
    ax.set_axisbelow(True)
    save(fig, 'fake_disk_limit.png')


# ----------------------------------------------------------------------------------------------
def dust_brightness(size=(8.0, 3.7)):
    """Fractional luminosity f = L_dust / L_star for every comparable star with a 24 um excess,
    with J2133+83 and ID8 marked."""
    d = pd.read_csv(HERE / 'pipeline_all_out' / 'all_clean_stars.csv',
                    usecols=['objid', 'comparable', 'excess', 'f_dust', 'T_dust'])
    ex = d[d['comparable'].astype(bool) & d['excess'].astype(bool)].dropna(subset=['f_dust']).copy()
    nc = pd.read_csv(HERE / 'pipeline_all_nocrowd' / 'all_clean_stars.csv', usecols=['objid', 'f_dust', 'T_dust'])
    id8 = nc[nc['objid'] == ID8]
    fig, ax = plt.subplots(figsize=size)
    lo, hi = 0.005, 12
    ax.axvspan(1, hi, color='#f3f3f3', zorder=0)
    ax.text(1.12, 1.66, 'extreme debris\ndisks (1% and up)', fontsize=15, color=INK2, va='top', linespacing=1.05)
    ax.axvline(0.01, color=MUTED, lw=1.3, ls=(0, (4, 3)), zorder=1)
    ax.text(0.0112, 1.66, 'most an old Sun-like\nstar should have (~0.01%)', fontsize=15, color=INK2, va='top', linespacing=1.05)
    others = ex[~ex['objid'].isin([J2133, YOUNG])].sort_values('f_dust')
    x = 100 * others['f_dust'].to_numpy()
    # small deterministic up/down offsets so dots that sit close together don't hide each other
    yo = np.zeros(len(x))
    for i in range(1, len(x)):
        if np.log10(x[i]) - np.log10(x[i - 1]) < 0.05:
            yo[i] = -yo[i - 1] if yo[i - 1] != 0 else 0.13
    ax.scatter(x, yo, s=150, color=MUTED, edgecolor='white', linewidth=1.5, zorder=2)
    ax.text(0.013, -0.42, f'other stars with a 24 µm excess ({len(x)})', fontsize=15, color=INK2, va='top')
    for name, lab, c, mk, ms, dy in ((YOUNG, 'young star\n(NGC 7023)', MUTED, 'o', 150, 0.3),
                                     (J2133, 'J2133+83', BLUE, 'o', 420, 0.36)):
        row = ex[ex['objid'] == name]
        if row.empty:
            continue
        v = 100 * float(row.iloc[0]['f_dust'])
        ax.scatter([v], [0], s=ms, color=c, edgecolor='white', linewidth=2, zorder=4, marker=mk)
        ax.text(v, dy, lab, ha='center', va='bottom', fontsize=17 if name == J2133 else 15,
                fontweight='bold' if name == J2133 else 'normal', color=INK if name == J2133 else INK2,
                linespacing=1.05)
    if not id8.empty:
        v = 100 * float(id8.iloc[0]['f_dust'])
        ax.scatter([v], [-0.95], s=260, marker='D', color=ORANGE, edgecolor='white', linewidth=2, zorder=4)
        ax.text(v / 1.2, -0.95, 'NGC 2547-ID8\n(known collision)', fontsize=15, color=INK2, va='center',
                ha='right', linespacing=1.05)
    ax.set_xscale('log')
    ax.set_xlim(lo, hi)
    ax.set_ylim(-1.35, 1.75)
    ax.set_xticks([0.01, 0.1, 1, 10])
    ax.set_xticklabels(['0.01%', '0.1%', '1%', '10%'])
    ax.minorticks_off()
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel(r'Fractional luminosity, $L_{\rm dust}/L_\star$')
    save(fig, 'dust_brightness.png')


# ----------------------------------------------------------------------------------------------
def cutouts(size=(8.0, 3.05), box=36.0):
    """J2133+83 in the three Spitzer bands, north up and east left (the SEIP mosaics are already
    north-up), with a scale bar, a compass and tick marks at the star's position."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.nddata import Cutout2D
    from astropy.coordinates import SkyCoord
    from astropy.visualization import AsinhStretch, ImageNormalize
    import astropy.units as u
    star = SkyCoord('21h33m07.73s +83d05m01.2s')          # from SSTSL2 J213307.73+830501.2
    bands = [('I1', '3.6 µm (IRAC)'), ('I4', '8.0 µm (IRAC)'), ('M1', '24 µm (MIPS)')]
    fig, axes = plt.subplots(1, 3, figsize=size)
    for ax, (b, title) in zip(axes, bands):
        with fits.open(HERE / 'data' / f'J213307.73+830501.2_seip_{b}.fits') as h:
            data, wcs = h[0].data.astype(float), WCS(h[0].header).celestial
        cut = Cutout2D(data, star, (box * u.arcsec, box * u.arcsec), wcs=wcs, mode='partial', fill_value=np.nan)
        img = cut.data
        sx, sy = cut.wcs.world_to_pixel(star)
        scale = cut.wcs.proj_plane_pixel_scales()[0].to(u.arcsec).value
        finite = img[np.isfinite(img)]
        bg = np.median(finite)
        sig = 1.4826 * np.median(np.abs(finite - bg))
        peak = np.nanmax(img[max(int(sy) - 3, 0):int(sy) + 4, max(int(sx) - 3, 0):int(sx) + 4])
        norm = ImageNormalize(vmin=bg - 1.5 * sig, vmax=peak, stretch=AsinhStretch(0.04))
        ny, nx = img.shape
        ext = [-0.5 * nx * scale, 0.5 * nx * scale, -0.5 * ny * scale, 0.5 * ny * scale]
        ax.imshow(np.nan_to_num(img, nan=bg), origin='lower', cmap='inferno', norm=norm, extent=ext,
                  interpolation='nearest')
        # star position in arcsec from the cutout center (x grows to the west on screen = right)
        px = (sx - (nx - 1) / 2) * scale
        py = (sy - (ny - 1) / 2) * scale
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ax.plot([px + dx * 5.5, px + dx * 9.5], [py + dy * 5.5, py + dy * 9.5], color='#5ee7ff', lw=2.2)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color('#b5b5b5')
        ax.set_title(title, fontsize=17, fontweight='bold', pad=6)
    # compass on the first panel (north up, east left), scale bar on the last
    ax0, half = axes[0], 0.5 * box
    x0, y0, L = half - 4.0, -half + 4.0, 8.0
    ax0.annotate('', xy=(x0, y0 + L), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color='white', lw=2))
    ax0.annotate('', xy=(x0 - L, y0), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color='white', lw=2))
    ax0.text(x0, y0 + L + 0.6, 'N', color='white', ha='center', va='bottom', fontsize=15, fontweight='bold')
    ax0.text(x0 - L - 0.6, y0, 'E', color='white', ha='right', va='center', fontsize=15, fontweight='bold')
    ax2 = axes[2]
    ax2.plot([half - 3 - 10, half - 3], [-half + 3.5] * 2, color='white', lw=3)
    ax2.text(half - 8, -half + 4.6, '10"', color='white', ha='center', va='bottom', fontsize=15, fontweight='bold')
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.88, wspace=0.05)
    save(fig, 'J2133_cutouts.png')


# ----------------------------------------------------------------------------------------------
def sed_shapes(size=(7.6, 3.85)):
    """Tyler's median SED shapes figure (tyler_average_sed_shape_v2.py), same math, drawn at print size."""
    import matplotlib.ticker as ticker
    df = pd.read_csv(HERE / 'SEIP_data.csv')
    gaia_zp = {'BPmag': ('bp_f_ujy', 3552.0), 'Gmag': ('g_f_ujy', 3229.0), 'RPmag': ('rp_f_ujy', 2555.0)}
    for mag_col, (flux_col, f0_jy) in gaia_zp.items():
        df[flux_col] = f0_jy * 1e6 * (10 ** (-0.4 * df[mag_col]))
    bands = {'bp_f_ujy': 0.511, 'g_f_ujy': 0.622, 'rp_f_ujy': 0.777, 'i1_f_ap2': 3.6, 'i2_f_ap2': 4.5,
             'i3_f_ap2': 5.8, 'i4_f_ap2': 8.0, 'm1_f_psf': 24.0}
    cols, lam = list(bands), np.array(list(bands.values()))
    v = df[df['i1_f_ap2'] > 0].copy()
    for c in cols:
        v[c] = v[c].where(v[c] > 0)
    nf = v[cols].div(v['i1_f_ap2'], axis=0)
    nf['Teff'] = v['Teff']
    warm = nf[(nf['Teff'] >= 4500) & (nf['Teff'] <= 5200)]
    cool = nf[(nf['Teff'] >= 3700) & (nf['Teff'] < 4500)]

    def stats(s):
        return s[cols].median(skipna=True).values, s[cols].quantile(0.16).values, s[cols].quantile(0.84).values

    fig, ax = plt.subplots(figsize=size)
    for s, c, mk, lab in ((warm, '#d95f02', 'o', f'Warm K stars (4500-5200 K, n={len(warm):,})'),
                          (cool, '#1b9e77', 's', f'Cool K stars (3700-4500 K, n={len(cool):,})')):
        med, p16, p84 = stats(s)
        ax.plot(lam, med, marker=mk, ms=8, color=c, lw=2.5, label=lab)
        ax.fill_between(lam, p16, p84, color=c, alpha=0.2)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('Wavelength (µm)')
    ax.set_ylabel(r'Normalized flux ($F_\nu / F_{3.6\,\mu m}$)')
    ax.set_title('Gaia + Spitzer median SED shapes: warm vs. cool K dwarfs', fontsize=17, fontweight='bold')
    ax.set_xticks([0.51, 0.78, 1.5, 3.6, 5.8, 8.0, 24.0])
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.grid(True, which='both', linestyle='--', alpha=0.4)
    ax.spines['top'].set_visible(True); ax.spines['right'].set_visible(True)
    ax.legend(fontsize=15, loc='lower center', frameon=True)
    save(fig, 'Average_Sed_Shapes_poster.png')


# ----------------------------------------------------------------------------------------------
def image_check():
    """How unusual each star's leftover light is, compared with stars in its own IRAC 3.6 um image."""
    r = pd.read_csv(HERE / 'vetting' / 'results' / 'psf_subtract.csv')
    r = r[(r['band'] == 'I1') & r['psf_from'].astype(str).str.startswith('same-image')]
    tests = [('ring3.5_pct', 'Lopsided light 3.5" out'),
             ('ring2.5_pct', 'Lopsided light 2.5" out'),
             ('left_pct', 'Brightest leftover spot'),
             ('elong_pct', 'Stretched shape')]
    stars = [('J2133+83', BLUE, 'o', 'J2133+83'), ('J0845-78', ORANGE, 'D', 'J0845-78')]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.axvspan(95, 101.5, color='#f3f3f3', zorder=0)
    ax.text(98.2, len(tests) - 0.38, 'unusual\n(95+)', ha='center', va='bottom', fontsize=14, color=INK2)
    ax.axvline(50, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(50, len(tests) - 0.38, 'ordinary (50)', ha='center', va='bottom', fontsize=14, color=INK2)
    for k, (col, lab) in enumerate(tests):
        y = len(tests) - 1 - k
        ax.axhline(y, color=GRID, lw=1, zorder=0)
        for j, (name, c, mk, _) in enumerate(stars):
            row = r[r['star'] == name]
            if row.empty or pd.isna(row.iloc[0][col]):
                continue
            v = float(row.iloc[0][col])
            ax.plot(v, y + (0.13 if j == 0 else -0.13), marker=mk, ms=15, color=c, mec='white', mew=2,
                    ls='', zorder=3)
    for j, (name, c, mk, lab) in enumerate(stars):
        ax.plot([], [], marker=mk, ms=14, color=c, mec='white', mew=2, ls='', label=lab)
    ax.set_yticks(range(len(tests)))
    ax.set_yticklabels([t[1] for t in tests][::-1])
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, 101.5)
    ax.set_ylim(-0.6, len(tests) - 0.1)
    ax.set_xlabel('Percent of same-image stars it beats (3.6 µm)')
    ax.spines['left'].set_visible(False)
    ax.legend(loc='upper left', bbox_to_anchor=(0.0, -0.22), ncol=2, frameon=False, handletextpad=0.3,
              columnspacing=1.5)
    save(fig, 'image_check.png')


# ----------------------------------------------------------------------------------------------
def kopparapu_au(teff, lum):
    """Conservative habitable zone (runaway to maximum greenhouse), Kopparapu et al. 2014, 1 Earth mass."""
    ts = teff - 5780.0
    out = []
    for s0, a, b, c, d in ((1.107, 1.332e-4, 1.580e-8, -8.308e-12, -1.931e-15),
                           (0.356, 6.171e-5, 1.698e-9, -3.198e-12, -5.575e-16)):
        seff = s0 + a * ts + b * ts**2 + c * ts**3 + d * ts**4
        out.append(np.sqrt(lum / seff))
    return out


def dust_location():
    d = pd.read_csv(HERE / 'pipeline_all_out' / 'all_clean_stars.csv', usecols=['objid', 'Teff', 'T_dust'])
    j = d[d['objid'] == J2133].iloc[0]
    teff, t_dust = float(j['Teff']), float(j['T_dust'])
    r_bb = (278.3 / t_dust)**2 * np.sqrt(L_STAR)
    hz_j = kopparapu_au(teff, L_STAR)
    hz_sun = kopparapu_au(5780.0, 1.0)
    print(f'  J2133+83: Teff {teff:.0f} K, L {L_STAR} Lsun, dust {t_dust:.0f} K -> blackbody distance {r_bb:.2f} AU; '
          f'habitable zone {hz_j[0]:.2f} to {hz_j[1]:.2f} AU (Sun: {hz_sun[0]:.2f} to {hz_sun[1]:.2f} AU)')

    fig, ax = plt.subplots(figsize=(10, 4.2))
    rows = {'sun': 1.0, 'j': 0.0}
    for key, (a, b) in (('sun', hz_sun), ('j', hz_j)):
        ax.add_patch(plt.Rectangle((a, rows[key] - 0.22), b - a, 0.44, color=AQUA, alpha=0.25, lw=0, zorder=1))
    ax.text(np.mean(hz_sun), 1.3, 'habitable zone', ha='center', va='bottom', fontsize=14, color=INK2)
    for key in rows:
        ax.plot([0, 1.85], [rows[key]] * 2, color=GRID, lw=1.2, zorder=0)
        ax.plot(0, rows[key], marker='*', ms=30, color='#f2a600', mec='white', mew=1, zorder=3)
    for name, au in (('Mercury', 0.387), ('Venus', 0.723), ('Earth', 1.0), ('Mars', 1.524)):
        ax.plot(au, 1, 'o', ms=11, color=INK2, mec='white', mew=1.5, zorder=3)
        ax.text(au, 0.8, name, ha='center', va='top', fontsize=14, color=INK2)
    ax.plot(r_bb, 0, marker='o', ms=20, mfc='none', mec=ORANGE, mew=5, zorder=4)
    ax.text(r_bb, -0.25, f'dust ({t_dust:.0f} K)\n≈ {r_bb:.2f} AU', ha='center', va='top', fontsize=15,
            fontweight='bold', color=INK)
    ax.annotate('', xy=(r_bb + 0.3, 0.45), xytext=(r_bb + 0.02, 0.45),
                arrowprops=dict(arrowstyle='->', color=ORANGE, lw=2.5))
    ax.text(r_bb + 0.34, 0.45, 'small grains run hotter than a blackbody,\nso the dust is likely a bit farther out',
            fontsize=13, color=INK2, va='center')
    ax.text(-0.06, 1, 'Solar System', ha='right', va='center', fontsize=16)
    ax.text(-0.06, 0, f'J2133+83\n({L_STAR}x the Sun\'s light)', ha='right', va='center', fontsize=16)
    ax.set_xlim(-0.06, 1.85)
    ax.set_ylim(-0.75, 1.6)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xticks([0, 0.5, 1, 1.5])
    ax.set_xlabel('Distance from the star (AU)')
    save(fig, 'dust_location.png')


# ----------------------------------------------------------------------------------------------
def poster_rerun(script, argv=(), scale=2.0, size=None, no_titles=True, suffix='_poster', out=None, lw=1.5, font=None):
    """Run one of our plotting scripts, but save a poster-size copy of each figure it makes.

    Text is scaled by `scale`, lines and markers by 1.5, titles are dropped (the poster caption
    says it), and the copy goes to figures/poster/<name>_poster.png. The script's own figure files
    are not written. Anything else the script writes is written as usual.
    """
    orig = Figure.savefig

    def patched(fig, fname, *args, **kw):
        if no_titles:
            if fig._suptitle is not None:
                fig._suptitle.set_text('')
            for ax in fig.axes:
                for loc in ('center', 'left', 'right'):
                    ax.set_title('', loc=loc)
        if size:
            fig.set_size_inches(*size)
        fig.canvas.draw()
        tick_ids = set()
        for ax in fig.axes:
            for axis, nm in ((ax.xaxis, 'x'), (ax.yaxis, 'y')):
                labs = axis.get_ticklabels(which='both')
                tick_ids.update(id(t) for t in labs)
                if labs:
                    ax.tick_params(axis=nm, which='both', labelsize=labs[0].get_fontsize() * scale)
        for t in fig.findobj(Text):
            if id(t) not in tick_ids and t.get_text():
                t.set_fontsize(t.get_fontsize() * scale)
        if font:  # rcdefaults() below resets the font, so set it on each text object
            for t in fig.findobj(Text):
                t.set_fontfamily(font)
        for ln in fig.findobj(Line2D):
            ln.set_linewidth(ln.get_linewidth() * lw)
            ln.set_markersize(ln.get_markersize() * lw)
        fig.tight_layout()
        d = out or OUT
        d.mkdir(parents=True, exist_ok=True)
        name = Path(str(fname)).stem + suffix + '.png'
        orig(fig, d / name, dpi=300, facecolor='white')
        print(f'  saved {(d / name).relative_to(HERE).as_posix()}')

    old_argv, old_rc = sys.argv, plt.rcParams.copy()
    matplotlib.rcdefaults()
    matplotlib.use('Agg')
    Figure.savefig = patched
    sys.argv = [str(script), *argv]
    sys.path.insert(0, str(Path(script).parent))
    try:
        runpy.run_path(str(script), run_name='__main__')
    finally:
        Figure.savefig = orig
        sys.argv = old_argv
        plt.rcParams.update(old_rc)


def sed():
    poster_rerun(HERE / 'j2133_numbers.py', scale=2.0, size=(8.5, 5.8))


def note_figure():
    """Figure 1 for the Research Note: the SED (a) above the funnel (b), 7 in wide (AAS page width), 300 dpi."""
    from PIL import Image, ImageDraw, ImageFont
    note_dir = HERE / 'figures' / 'note'
    poster_rerun(HERE / 'j2133_numbers.py', scale=1.0, size=(7.0, 3.6), suffix='_note', out=note_dir, lw=1.0,
                 font=STYLE['font.sans-serif'])
    plt.rcParams.update(STYLE)
    funnel(k=0.8, name='funnel_note.png', out=note_dir)
    a = Image.open(note_dir / 'J2133_SED_rerun_note.png').convert('RGB')
    b = Image.open(note_dir / 'funnel_note.png').convert('RGB')
    band, gap = 70, 40                       # a strip above each panel for its letter
    W = max(a.width, b.width)
    canvas = Image.new('RGB', (W, band + a.height + gap + band + b.height), 'white')
    canvas.paste(a, ((W - a.width) // 2, band))
    canvas.paste(b, ((W - b.width) // 2, band + a.height + gap + band))
    font = None
    for fp in ('LiberationSans-Bold.ttf', 'arialbd.ttf', 'DejaVuSans-Bold.ttf'):
        try:
            font = ImageFont.truetype(fp, 50)
            break
        except OSError:
            pass
    draw = ImageDraw.Draw(canvas)
    draw.text((15, 8), '(a)', fill='black', font=font or ImageFont.load_default())
    draw.text((15, band + a.height + gap + 8), '(b)', fill='black', font=font or ImageFont.load_default())
    canvas.save(note_dir / 'figure1.png', dpi=(300, 300))
    canvas.save(note_dir / 'figure1.pdf', resolution=300)
    print(f'  saved figures/note/figure1.png and figure1.pdf ({W / 300:.1f} x {canvas.height / 300:.1f} in)')


JOBS = {'funnel': funnel, 'cutouts': cutouts, 'sed_shapes': sed_shapes, 'image_check': image_check, 'fake_disk_limit': fake_disk_limit,
        'dust_brightness': dust_brightness, 'dust_location': dust_location, 'sed': sed,
        'note': note_figure}

if __name__ == '__main__':
    want = sys.argv[1:] or list(JOBS)
    for name in want:
        plt.rcParams.update(STYLE)
        print(f'{name}:')
        try:
            JOBS[name]()
        except Exception as e:          # keep going so one missing input doesn't stop the rest
            print(f'  SKIPPED {name}: {type(e).__name__}: {e}')
