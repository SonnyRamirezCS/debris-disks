"""
poster_figures_dec14.py: figure changes for Professor Skorpen's Dec 13 comments on the poster.

  funnel.png                 the last row now says what the last cut removed
                             (the young star near NGC 7023 and the J2155+64 blend)
  Average_Sed_Shapes_poster.png   Tyler's median SED shapes, now starting at 3.6 um.
                             Dec 14: y label is just F_nu/F_3.6um and the title says warm vs cool stars.
                             Below 3.6 um the star's own light turns over, so the Gaia points
                             made it look like there was extra light at short wavelengths.
  two_candidates_cutouts.png J2133+83 and J0845-78 in the same three Spitzer bands, for the
                             two-candidate version of the poster

Uses the same style, colors and data files as poster_figures.py. Run from the debris-disks folder:
  python poster_figures_dec14.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

import poster_figures as pf

HERE, OUT = pf.HERE, pf.OUT


def funnel(k=1.0, name='funnel.png', width=8.0):
    """Same as poster_figures.funnel, but the last row says which cut takes 3 stars down to 1."""
    f = pd.read_csv(HERE / 'pipeline_all_out' / 'funnel.csv')
    n = dict(zip(f['step'], f['n']))
    rows = [(n['SEIP sources'], 'Spitzer sources in the SEIP catalog'),
            (n['main sequence, good parallax'], 'main-sequence stars, good Gaia distance'),
            (n['clean'], 'not in crowded fields, young regions\nor the Milky Way disk'),
            (n['star seen at 24 um'], "Spitzer sees the star's own 24 µm light"),
            (n['real 24 um excess'], 'real excess at 24 µm'),
            (n['warm dust, f >= 0.1%'], 'warm dust (8 µm excess too) and\n' + r'$L_{\rm dust}/L_\star \geq 0.1\%$'),
            (1, 'not a young star or a blend:\nJ2133+83')]
    one, two, bar_h = 0.44 * k, 0.66 * k, 0.32 * k
    heights = [two if '\n' in lab else one for _, lab in rows]
    H = sum(heights) + 0.05 * k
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
                                   color=pf.ORANGE if last else pf.RAMP[min(i, len(pf.RAMP) - 1)]))
        ax.text(num_x, yc, f'{num:,}', ha='right', va='center', fontsize=20 * k, fontweight='bold')
        if last:
            # the cut in plain text on top, the star's name in bold underneath
            crit, star = lab.split('\n')
            ax.text(lab_x, yc + 0.012 * k, crit, ha='left', va='bottom', fontsize=17 * k)
            ax.text(lab_x, yc - 0.012 * k, star, ha='left', va='top', fontsize=17 * k, fontweight='bold')
        else:
            ax.text(lab_x, yc, lab, ha='left', va='center', fontsize=17 * k, linespacing=1.0)
        y -= h
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=300)
    plt.close(fig)
    print(f'  saved figures/poster/{name} ({W:.2f} x {H:.2f} in)')


def sed_shapes(size=(7.6, 3.85)):
    """Tyler's median SED shapes (same math as poster_figures.sed_shapes), Spitzer bands only."""
    df = pd.read_csv(HERE / 'SEIP_data.csv')
    bands = {'i1_f_ap2': 3.6, 'i2_f_ap2': 4.5, 'i3_f_ap2': 5.8, 'i4_f_ap2': 8.0, 'm1_f_psf': 24.0}
    cols, lam = list(bands), np.array(list(bands.values()))
    v = df[df['i1_f_ap2'] > 0].copy()
    for c in cols:
        v[c] = v[c].where(v[c] > 0)
    nf = v[cols].div(v['i1_f_ap2'], axis=0)
    nf['Teff'] = v['Teff']
    warm = nf[(nf['Teff'] >= 4500) & (nf['Teff'] <= 5200)]
    cool = nf[(nf['Teff'] >= 3700) & (nf['Teff'] < 4500)]
    fig, ax = plt.subplots(figsize=size)
    for s, c, mk, lab in ((warm, '#d95f02', 'o', f'Warm K stars (4500-5200 K, n={len(warm):,})'),
                          (cool, '#1b9e77', 's', f'Cool K stars (3700-4500 K, n={len(cool):,})')):
        med = s[cols].median(skipna=True).values
        p16, p84 = s[cols].quantile(0.16).values, s[cols].quantile(0.84).values
        ax.plot(lam, med, marker=mk, ms=8, color=c, lw=2.5, label=lab)
        ax.fill_between(lam, p16, p84, color=c, alpha=0.2)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlim(3.3, 27)
    ax.set_xlabel('Wavelength (µm)')
    # Dec 14 (Skorpen): shorter y label. The split is by the star's temperature (Teff), not the
    # K-means warm/cool dust groups, so the temperature ranges stay in the legend.
    ax.set_ylabel(r'$F_\nu / F_{3.6\,\mu m}$')
    ax.set_title('Brightness relative to 3.6 µm: warm vs cool stars', fontsize=17, fontweight='bold')
    ax.set_xticks([3.6, 4.5, 5.8, 8.0, 24.0])
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.grid(True, which='both', linestyle='--', alpha=0.4)
    ax.spines['top'].set_visible(True); ax.spines['right'].set_visible(True)
    ax.legend(fontsize=15, loc='lower left', frameon=True)
    pf.save(fig, 'Average_Sed_Shapes_poster.png')
    print('  medians (warm):', np.round(warm[cols].median().values, 3), ' (cool):', np.round(cool[cols].median().values, 3))


def _panel(ax, fname, star, box, title=None):
    """One cutout panel, drawn the same way as poster_figures.cutouts."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.nddata import Cutout2D
    from astropy.visualization import AsinhStretch, ImageNormalize
    import astropy.units as u
    with fits.open(HERE / 'data' / fname) as h:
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
    px = (sx - (nx - 1) / 2) * scale
    py = (sy - (ny - 1) / 2) * scale
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ax.plot([px + dx * 5.5, px + dx * 9.5], [py + dy * 5.5, py + dy * 9.5], color='#5ee7ff', lw=2.2)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color('#b5b5b5')
    if title:
        ax.set_title(title, fontsize=17, fontweight='bold', pad=6)


def two_candidates(size=(8.0, 5.75), box=36.0):
    """J2133+83 (top) and J0845-78 (bottom) at 3.6, 8.0 and 24 um, north up and east left."""
    from astropy.coordinates import SkyCoord
    stars = [('J2133+83', 'J213307.73+830501.2', SkyCoord('21h33m07.73s +83d05m01.2s')),
             ('J0845-78', 'J084517.41-785937.1', SkyCoord('08h45m17.41s -78d59m37.1s'))]
    bands = [('I1', '3.6 µm (IRAC)'), ('I4', '8.0 µm (IRAC)'), ('M1', '24 µm (MIPS)')]
    fig, axes = plt.subplots(2, 3, figsize=size)
    for r, (label, fid, star) in enumerate(stars):
        for c, (b, title) in enumerate(bands):
            _panel(axes[r, c], f'{fid}_seip_{b}.fits', star, box, title if r == 0 else None)
        axes[r, 0].set_ylabel(label, fontsize=18, fontweight='bold', labelpad=8)
    half = 0.5 * box
    for r in range(2):
        ax0 = axes[r, 0]
        x0, y0, L = half - 4.0, -half + 4.0, 8.0
        ax0.annotate('', xy=(x0, y0 + L), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color='white', lw=2))
        ax0.annotate('', xy=(x0 - L, y0), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color='white', lw=2))
        ax0.text(x0, y0 + L + 0.6, 'N', color='white', ha='center', va='bottom', fontsize=15, fontweight='bold')
        ax0.text(x0 - L - 0.6, y0, 'E', color='white', ha='right', va='center', fontsize=15, fontweight='bold')
        ax2 = axes[r, 2]
        ax2.plot([half - 3 - 10, half - 3], [-half + 3.5] * 2, color='white', lw=3)
        ax2.text(half - 8, -half + 4.6, '10"', color='white', ha='center', va='bottom', fontsize=15, fontweight='bold')
    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.01, top=0.94, wspace=0.05, hspace=0.05)
    pf.save(fig, 'two_candidates_cutouts.png')


if __name__ == '__main__':
    plt.rcParams.update(pf.STYLE)
    for job in (funnel, sed_shapes, two_candidates):
        print(f'{job.__name__}:')
        job()
