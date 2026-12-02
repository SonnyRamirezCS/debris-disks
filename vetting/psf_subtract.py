"""
psf_subtract.py: PSF subtraction check for our debris disk candidates.

Professor Skorpen's suggestion (Nov 20 roundtable): the oblong IRAC 8.0 shape of
J2133+83 could mean something else is blended in with the star. This tests it.

What it does, in IRAC 3.6 (I1), IRAC 8.0 (I4) and MIPS 24 (M1):
  1. Builds a PSF (the blur shape one single star makes in the camera) by
     median-stacking the control stars from batch_vet.py --control. Those are
     plain stars with no 24 um excess, so their light really is one point.
  2. Fits that PSF to each target (brightness and a small shift; the sky level
     comes from a ring around the star) and subtracts it. If only one point
     source is there, what's left is noise. A neighbor, a galaxy or extended
     light shows up as a leftover blob.
  3. Runs the exact same fit on every control star (each one left out of its own
     PSF), after dimming it and adding noise so it is exactly as bright, compared
     to the noise, as the target. No PSF fit is perfect, so these matched
     controls show how much leftover a plain star of the same brightness
     normally has. That's the fair comparison, not zero.
  4. Ring test (IRAC): adds up the leftover light in small apertures every
     15 deg around rings 2.5" and 3.5" from the star, and asks if any one
     direction stands out. A neighbor sits on one side; PSF mismatch mostly
     goes all the way around.
  5. Plants fake neighbors 3.5" south of those matched controls at a few
     brightness levels, to show how faint a neighbor the ring test catches.
  6. Measures how oblong each star is (weighted second moments) and compares it
     to the matched controls, and at IRAC 3.6 also to bright single sources in
     the target's own image (same telescope orientation, so the same blur).

The leftover search skips the star's core (inside about 1.25 FWHM), because
PSF fits never match perfectly there, even for plain stars. So this can't see
anything closer than about 2" (IRAC) or 7" (MIPS).

MIPS 24: the control stars are too faint at 24 um (S/N under 10) to build a
PSF, so the 24 um PSF and comparison stars come from the other 24 um stars
with peak S/N of 10 or more in batch_vet.csv (debris disks this far away are much smaller than the
6" MIPS blur, so they look like points too). A few of those are probably
background galaxy blends, which makes the 24 um comparison a bit forgiving.

Run from the debris-disks folder, in the disks environment:
    python vetting/psf_subtract.py --test        # quick, 15 control stars
    python vetting/psf_subtract.py               # all control stars
    python vetting/psf_subtract.py J064134.51-510259.0    # add stars by name

Reads:  vetting/results/batch_vet.csv (positions, control list)
        data/<name>_seip_{I1,I4,M1}.fits (cutouts from fetch_seip / batch_vet)
Writes: figures/psf_subtract_<star>.png, figures/psf_elongation.png,
        vetting/results/psf_subtract_report.txt, vetting/results/psf_subtract.csv
"""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from astropy.wcs.utils import proj_plane_pixel_scales
import astropy.units as u
from scipy import ndimage, optimize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.simplefilter("ignore", FITSFixedWarning)
warnings.simplefilter("ignore", RuntimeWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(HERE, "results")

# half = stamp half-size, fwhm = Spitzer PSF width, fit_r = radius used in the
# fit, search = radius where we look for a leftover blob (all in arcsec)
BANDS = {
    "I1": dict(label="IRAC 3.6 um", half=9.0, fwhm=1.66, fit_r=2.5, search=6.0, pool="control", min_snr=15),
    "I4": dict(label="IRAC 8.0 um", half=9.0, fwhm=1.98, fit_r=3.0, search=6.0, pool="control",
               min_snr=15),
    "M1": dict(label="MIPS 24 um", half=30.0, fwhm=5.9, fit_r=7.5, search=15.0, pool="all",
               min_snr=10),
}
CORE = 1.25             # leftover search starts at CORE x FWHM from the star
N_REPEAT = 2            # noise draws per matched control star
DEFAULT_TARGETS = ["J2133+83", "J0845-78"]
INJECT_SEP = 3.5        # arcsec, the distance of J2133+83's IRAC neighbor
RING_R = [2.5, 3.5]     # arcsec, ring test radii (IRAC only)
RING_AP = 1.0           # arcsec, aperture radius for the ring test
INJECT_FRACS = [0.03, 0.05, 0.10, 0.20, 0.40]


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

def load_table():
    p = os.path.join(RES, "batch_vet.csv")
    if not os.path.exists(p):
        sys.exit(f"Can't find {p}. Run batch_vet.py (and batch_vet.py --control) first.")
    t = pd.read_csv(p)
    t["fname"] = t["objid"].str.replace("SSTSL2 ", "", regex=False)
    return t


def find_row(t, name):
    hit = t[(t["name"] == name) | (t["fname"] == name) | (t["objid"] == name)]
    if hit.empty:
        sys.exit(f"{name} isn't in batch_vet.csv. Run batch_vet.py on it first.")
    return hit.iloc[0]


def fits_path(row, band):
    """Cutout made by batch_vet / fetch_seip for this star."""
    for nm in (row["fname"], row["name"]):
        p = os.path.join(DATA, f"{nm}_seip_{band}.fits")
        if os.path.exists(p):
            return p
    return None


class Stamp:
    """A small background-subtracted cutout around one star."""

    def __init__(self, path, ra, dec, band):
        b = BANDS[band]
        hdu = fits.open(path)[0]
        self.wcs = WCS(hdu.header).celestial
        self.scale = float(np.mean(proj_plane_pixel_scales(self.wcs)) * 3600)  # "/px
        self.band = band
        self.coord = SkyCoord(ra * u.deg, dec * u.deg)
        img = np.asarray(hdu.data, dtype=float).squeeze()
        x, y = self.wcs.world_to_pixel(self.coord)
        self.H = int(round(b["half"] / self.scale))
        xi, yi = int(round(float(x))), int(round(float(y)))
        H = self.H
        self.ok = (H <= xi < img.shape[1] - H) and (H <= yi < img.shape[0] - H)
        if not self.ok:
            return
        self.x0, self.y0 = xi - H, yi - H          # stamp corner in the big image
        s = img[yi - H:yi + H + 1, xi - H:xi + H + 1].copy()
        yy, xx = np.mgrid[-H:H + 1, -H:H + 1]
        self.r = np.hypot(xx, yy) * self.scale       # arcsec from stamp center
        self.xx, self.yy = xx, yy
        core = self.r < 2 * b["fwhm"]
        if np.isnan(s[core]).any() or np.isnan(s).mean() > 0.2:
            self.ok = False
            return
        ring = (self.r > 0.65 * b["half"]) & np.isfinite(s)
        sky = sigma_clip_median(s[ring])
        s = s - sky
        s[np.isnan(s)] = 0.0
        self.data = s
        self.noise = robust_std(s[ring])
        self.peak = float(np.max(s[core]))
        self.snr = self.peak / self.noise if self.noise > 0 else 0.0
        # where the catalog says the star is, relative to the stamp center (px)
        self.cx, self.cy = float(x) - xi, float(y) - yi
        # refine the center with a few rounds of a centroid on the core
        for _ in range(3):
            m = (np.hypot(xx - self.cx, yy - self.cy) * self.scale < b["fwhm"])
            w = np.clip(s * m, 0, None)
            if w.sum() <= 0:
                break
            self.cx, self.cy = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()

    def pix_to_offset(self, px, py):
        """Stamp pixel (relative to center) -> arcsec east and north of the star."""
        c = self.wcs.pixel_to_world(self.x0 + self.H + px, self.y0 + self.H + py)
        dra, ddec = self.coord.spherical_offsets_to(c)
        return dra.to(u.arcsec).value, ddec.to(u.arcsec).value

    def offset_to_pix(self, east, north):
        c = self.coord.spherical_offsets_by(east * u.arcsec, north * u.arcsec)
        x, y = self.wcs.world_to_pixel(c)
        return float(x) - (self.x0 + self.H), float(y) - (self.y0 + self.H)

    def north_east_vectors(self):
        """Unit vectors (in stamp pixels) pointing north and east, for the compass."""
        x0, y0 = self.offset_to_pix(0, 0)
        xn, yn = self.offset_to_pix(0, 3)
        xe, ye = self.offset_to_pix(3, 0)
        n = np.array([xn - x0, yn - y0])
        e = np.array([xe - x0, ye - y0])
        return n / np.linalg.norm(n), e / np.linalg.norm(e)


def sigma_clip_median(v, n=3, iters=5):
    v = v[np.isfinite(v)]
    for _ in range(iters):
        med, sd = np.median(v), robust_std(v)
        keep = np.abs(v - med) < n * sd
        if keep.all():
            break
        v = v[keep]
    return float(np.median(v))


def robust_std(v):
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


# ----------------------------------------------------------------------------
# PSF building and fitting
# ----------------------------------------------------------------------------

def centered(st):
    """Stamp shifted so the star sits exactly at the center, scaled to flux 1."""
    sh = ndimage.shift(st.data, (-st.cy, -st.cx), order=3, mode="constant", cval=0.0)
    ap = st.r < 2 * BANDS[st.band]["fwhm"]
    return sh / sh[ap].sum()


def build_psf(stamps):
    cube = np.array([centered(s) for s in stamps])
    psf = np.median(cube, axis=0)
    ap = stamps[0].r < 2 * BANDS[stamps[0].band]["fwhm"]
    return psf / psf[ap].sum()


def fit_psf(st, psf, data=None):
    """Fit amplitude + sub-pixel shift. Returns model image and fit values."""
    d = st.data if data is None else data
    b = BANDS[st.band]
    m = np.hypot(st.xx - st.cx, st.yy - st.cy) * st.scale < b["fit_r"]

    def model(p):
        a, dx, dy = p
        return a * ndimage.shift(psf, (dy, dx), order=3, mode="constant", cval=0.0)

    a0 = d[m].sum() / max(psf[m].sum(), 1e-12)
    res = optimize.least_squares(lambda p: (model(p) - d)[m], [a0, st.cx, st.cy],
                                 bounds=([0, st.cx - 1.5, st.cy - 1.5],
                                         [np.inf, st.cx + 1.5, st.cy + 1.5]))
    a, dx, dy = res.x
    return model(res.x), dict(amp=a, dx=dx, dy=dy)


def leftover(st, resid, fit):
    """Brightest leftover blob between the core and the search radius."""
    b = BANDS[st.band]
    rr = np.hypot(st.xx - fit["dx"], st.yy - fit["dy"]) * st.scale
    zone = (rr > CORE * b["fwhm"]) & (rr < b["search"])
    sm = ndimage.gaussian_filter(resid, sigma=0.5 * b["fwhm"] / 2.355 / st.scale)
    # noise of the smoothed residual, measured away from the star
    ring = rr > 0.65 * b["half"]
    noise_sm = robust_std(sm[ring])
    snr_map = np.where(zone, sm / noise_sm, -np.inf)
    iy, ix = np.unravel_index(np.argmax(snr_map), snr_map.shape)
    px, py = st.xx[iy, ix], st.yy[iy, ix]
    east, north = st.pix_to_offset(px, py)
    return dict(
        left_sigma=float(snr_map[iy, ix]),
        left_east=east, left_north=north,
        left_sep=float(np.hypot(east, north)),
    )


def elongation(st, fit):
    """1 - b/a from Gaussian-weighted second moments, and the long-axis PA (deg E of N)."""
    b = BANDS[st.band]
    sig = 1.5 * b["fwhm"] / 2.355 / st.scale
    x = st.xx - fit["dx"]
    y = st.yy - fit["dy"]
    w = np.exp(-(x ** 2 + y ** 2) / (2 * sig ** 2)) * st.data
    w[np.hypot(x, y) * st.scale > 2 * b["fwhm"]] = 0
    W = w.sum()
    if W <= 0:
        return np.nan, np.nan
    ixx, iyy, ixy = (w * x * x).sum() / W, (w * y * y).sum() / W, (w * x * y).sum() / W
    vals, vecs = np.linalg.eigh(np.array([[ixx, ixy], [ixy, iyy]]))
    if vals[0] <= 0:
        return np.nan, np.nan
    e = 1 - np.sqrt(vals[0] / vals[1])
    vx, vy = vecs[:, 1]
    n, eh = st.north_east_vectors()
    pa = np.degrees(np.arctan2(vx * eh[0] + vy * eh[1], vx * n[0] + vy * n[1])) % 180
    return float(e), float(pa)


def ring_test(st, resid, fit, R):
    """Leftover light in small apertures every 15 deg around a ring of radius R.

    Returns z-scores (how much each direction stands out from the others), so
    something that only sits on one side of the star shows up as a high z,
    while PSF mismatch that goes all the way around mostly cancels out.
    """
    n, e = st.north_east_vectors()
    vals = []
    for pa in range(0, 360, 15):
        de, dn = R * np.sin(np.radians(pa)), R * np.cos(np.radians(pa))
        x = fit["dx"] + (de * e[0] + dn * n[0]) / st.scale
        y = fit["dy"] + (de * e[1] + dn * n[1]) / st.scale
        vals.append(resid[np.hypot(st.xx - x, st.yy - y) * st.scale < RING_AP].sum())
    vals = np.array(vals)
    sd = robust_std(vals)
    return (vals - np.median(vals)) / sd if sd > 0 else vals * 0


def field_stars(path, ra, dec, band, max_n=40):
    """Bright, isolated point-like sources in the target's own cutout.

    They were imaged with the same telescope orientation as the target, so their
    blur pattern is the fairest comparison for how oblong the target looks. At
    8 um most field sources are galaxies, so this is only used for IRAC 3.6.
    """
    b = BANDS[band]
    hdu = fits.open(path)[0]
    wcs = WCS(hdu.header).celestial
    img = np.asarray(hdu.data, dtype=float).squeeze()
    scale = float(np.mean(proj_plane_pixel_scales(wcs)) * 3600)
    good = img[np.isfinite(img)]
    bg, sd = np.median(good), robust_std(good)
    f = np.where(np.isfinite(img), img, bg)
    mx = ndimage.maximum_filter(f, size=2 * int(6 / scale) + 1)
    peaks = np.argwhere((f == mx) & (f - bg > 25 * sd))
    tx, ty = wcs.world_to_pixel(SkyCoord(ra * u.deg, dec * u.deg))
    out = []
    for y, x in peaks[np.argsort(-f[tuple(peaks.T)])]:
        if np.hypot(x - tx, y - ty) * scale < 15:
            continue
        c = wcs.pixel_to_world(x, y)
        st = Stamp(path, c.ra.deg, c.dec.deg, band)
        if not st.ok or st.snr < 50:
            continue
        rr = np.hypot(st.xx - st.cx, st.yy - st.cy) * st.scale
        if st.data[(rr > 2 * b["fwhm"]) & (rr < 0.9 * b["half"])].max() > 0.05 * st.peak:
            continue                       # something else nearby
        st.name = f"field({int(x)},{int(y)})"
        out.append(st)
        if len(out) >= max_n:
            break
    return out


# ----------------------------------------------------------------------------
# Matched controls
# ----------------------------------------------------------------------------

def dimmed(st, target_snr, rng):
    """Copy of a control stamp, dimmed with extra noise so its S/N matches the target."""
    k = min(1.0, target_snr / st.snr)
    c = object.__new__(Stamp)
    c.__dict__.update(st.__dict__)
    extra = st.noise * np.sqrt(max(0.0, 1 - k ** 2))
    c.data = st.data * k + rng.normal(0.0, extra, st.data.shape)
    c.peak, c.snr = st.peak * k, st.snr * k
    return c


def percentile_of(v, arr):
    arr = np.asarray([a for a in arr if np.isfinite(a)])
    if len(arr) == 0 or not np.isfinite(v):
        return np.nan
    return 100.0 * np.mean(arr < v)


def load_pool(t, band, targets, n_max, seed):
    """Stars used to build the PSF and as comparison stars in this band."""
    if BANDS[band]["pool"] == "control":
        pool = t[t["group_name"] == "control"]
    else:
        pool = t[~t["name"].isin(targets) & ~t["fname"].isin(targets)]
    if n_max:
        pool = pool.sample(n=min(n_max, len(pool)), random_state=seed)
    out = []
    for _, c in pool.iterrows():
        p = fits_path(c, band)
        if p is None:
            continue
        st = Stamp(p, c["ra"], c["dec"], band)
        if st.ok and st.snr >= BANDS[band]["min_snr"]:
            st.name = c["name"]
            out.append(st)
    return out


def compare(st, psf, comps, comps_loo, rng, irac, inject=False):
    """Fit the target with `psf`, then run the same steps on comparison stars
    dimmed to the target's S/N (each fit with a PSF that leaves it out).
    Returns the target's numbers and where they fall among the comparisons."""
    mod, fit = fit_psf(st, psf)
    lo = leftover(st, st.data - mod, fit)
    e, pa = elongation(st, fit)
    out = dict(**lo, elong=e, pa=pa)
    rings = {R: ring_test(st, st.data - mod, fit, R) for R in RING_R} if irac else {}

    sig, el, ringmax, inj_rows = [], [], {R: [] for R in RING_R}, []
    for i, cs in enumerate(comps):
        for _ in range(N_REPEAT):
            c = dimmed(cs, st.snr, rng)
            m2, f2 = fit_psf(c, comps_loo[i], data=c.data)
            sig.append(leftover(c, c.data - m2, f2)["left_sigma"])
            el.append(elongation(c, f2)[0])
            if not irac:
                continue
            for R in RING_R:
                ringmax[R].append(ring_test(c, c.data - m2, f2, R).max())
            if not inject:
                continue
            # fake neighbor INJECT_SEP" south, at a few brightness levels
            px, py = c.offset_to_pix(0.0, -INJECT_SEP)
            px0, py0 = c.offset_to_pix(0.0, 0.0)
            px, py = px - px0 + f2["dx"], py - py0 + f2["dy"]
            for frac in INJECT_FRACS:
                fake = f2["amp"] * frac * ndimage.shift(
                    comps_loo[i], (py, px), order=3, mode="constant", cval=0.0)
                d3 = c.data + fake
                m3, f3 = fit_psf(c, comps_loo[i], data=d3)
                z = ring_test(c, d3 - m3, f3, INJECT_SEP)
                inj_rows.append((frac, z.max(), abs(int(np.argmax(z)) * 15 - 180) <= 30))

    out.update(n_compare=len(sig), cut95=max(5.0, float(np.percentile(sig, 95))),
               left_pct=percentile_of(lo["left_sigma"], sig),
               elong_pct=percentile_of(e, el), elong_ctrl_median=float(np.nanmedian(el)))
    for R in rings:
        z, k = rings[R], f"ring{R:g}"
        rcut = float(np.percentile(ringmax[R], 95))
        out.update({f"{k}_max_z": float(z.max()), f"{k}_max_pa": int(np.argmax(z)) * 15,
                    f"{k}_south_z": float(z[12]), f"{k}_cut95": rcut,
                    f"{k}_pct": percentile_of(z.max(), ringmax[R])})
        if inject and R == INJECT_SEP:
            for f in INJECT_FRACS:
                out[f"caught_{int(f * 100)}pct"] = 100 * np.mean(
                    [zm > rcut and ok for fr, zm, ok in inj_rows if fr == f])
    return out, (st, mod, fit, lo), el


def run(targets, n_max, seed=1):
    t = load_table()
    rows = [find_row(t, n) for n in targets]
    names = [r["name"] for r in rows] + [r["fname"] for r in rows]
    rng = np.random.default_rng(seed)

    results, matched = [], []
    fig_data = {r["name"]: {} for r in rows}

    for band, b in BANDS.items():
        pool = load_pool(t, band, names, n_max, seed)
        if len(pool) < 8:
            print(f"{b['label']}: only {len(pool)} usable comparison stars, skipping")
            continue
        psf_all = build_psf(pool)
        loo = [build_psf(pool[:i] + pool[i + 1:]) for i in range(len(pool))]
        src = "control stars" if b["pool"] == "control" else "other bright 24 um stars"
        print(f"{b['label']}: PSF built from {len(pool)} {src}")
        irac = band != "M1"

        for r in rows:
            p = fits_path(r, band)
            if p is None:
                print(f"  {r['name']}: no {band} cutout in data/, skipping")
                continue
            st = Stamp(p, r["ra"], r["dec"], band)
            if not st.ok:
                print(f"  {r['name']}: {band} cutout is too close to the edge or has gaps")
                continue
            base = dict(star=r["name"], band=band, file=os.path.basename(p), snr=st.snr)

            # 1) PSF and comparisons from plain stars in other fields
            out, fd, el = compare(st, psf_all, pool, loo, rng, irac, inject=irac)
            results.append(dict(base, psf_from="plain stars, other fields", **out))
            matched.append(dict(star=r["name"], band=band, elong=el))
            fig_data[r["name"]][band] = fd + ("plain stars, other fields",)

            # 2) IRAC 3.6: PSF and comparisons from stars in the target's own image
            if band == "I1":
                fs = field_stars(p, r["ra"], r["dec"], band)
                if len(fs) >= 8:
                    floo = [build_psf(fs[:i] + fs[i + 1:]) for i in range(len(fs))]
                    lpsf = build_psf(fs)
                    # compare against field stars at least half as bright as the
                    # target, since fainter ones can't be dimmed to match it
                    keep = [i for i, f in enumerate(fs) if f.snr >= 0.5 * st.snr]
                    if len(keep) < 8:
                        keep = list(range(len(fs)))
                    out2, fd2, _ = compare(st, lpsf, [fs[i] for i in keep],
                                           [floo[i] for i in keep], rng, irac)
                    results.append(dict(base, psf_from=f"same-image stars ({len(fs)})",
                                        **out2))
                    fig_data[r["name"]][band] = fd2 + (f"{len(fs)} stars in this image",)
            print(f"  {r['name']}: done")

    return results, matched, fig_data


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------

def ew(v, pos, neg):
    return f"{abs(v):.1f}\" {pos if v >= 0 else neg}"


def report(res, path):
    res = pd.DataFrame(res)
    L = ["PSF subtraction check (psf_subtract.py)", "=" * 60, "",
         "How to read this:",
         "  Every number is compared to single stars that were dimmed with extra",
         "  noise to the same S/N as the target and run through the exact same",
         "  steps. 'pct' = what percent of those comparison stars the target",
         "  beats. Around 50 is ordinary; 95+ is unusual.",
         "",
         "  leftover blob: brightest leftover after subtracting the PSF (noise",
         f"    units), searched from {CORE} x FWHM out (the very core never",
         "    subtracts perfectly, even for plain stars).",
         f"  ring test: leftover light in {RING_AP:g}\" apertures every 15 deg around a",
         "    ring at that distance. A z-score says how much one direction stands",
         "    out from the rest. A real neighbor on one side gives a high z there.",
         "  elongation: 1 - (short axis / long axis), 0 = round. PA = direction",
         "    of the long axis, degrees east of north.",
         "  same-image stars (IRAC 3.6 only): bright single sources in the target's",
         "    own cutout. The IRAC blur pattern turns with the telescope, so these",
         "    share the target's exact blur. This is the fairest test. (At 8 um",
         "    most field sources are galaxies, so it isn't done there.)",
         f"  fake neighbor: share of neighbors planted {INJECT_SEP:g}\" south of the dimmed",
         "    plain stars that the ring test catches, by brightness (% of star).",
         ""]
    for band, bd in BANDS.items():
        sub = res[res.band == band] if len(res) else res
        if sub.empty:
            continue
        L.append(f"{bd['label']}")
        if band == "M1":
            L.append(f"  (the 6\" MIPS blur means anything inside about "
                     f"{CORE * bd['fwhm']:.0f}\" blends with the star; no ring test)")
        for star in dict.fromkeys(sub.star):
            ss = sub[sub.star == star]
            L.append(f"  {star}  (S/N {ss.snr.iloc[0]:.0f}, file {ss.file.iloc[0]})")
            for _, r in ss.iterrows():
                L.append(f"    PSF and comparisons from {r.psf_from} "
                         f"({r.n_compare} comparisons):")
                L.append(f"      leftover blob: {r.left_sigma:.1f} sigma at "
                         f"{ew(r.left_east, 'E', 'W')}, {ew(r.left_north, 'N', 'S')} "
                         f"({r.left_sep:.1f}\" out); pct {r.left_pct:.0f}")
                for R in RING_R:
                    k = f"ring{R:g}"
                    if f"{k}_max_z" in r and np.isfinite(r[f"{k}_max_z"]):
                        L.append(f"      ring test at {R:g}\": strongest direction PA "
                                 f"{r[k + '_max_pa']:.0f} (z {r[k + '_max_z']:.1f}, "
                                 f"pct {r[k + '_pct']:.0f}); toward the south z "
                                 f"{r[k + '_south_z']:.1f}")
                L.append(f"      elongation {r.elong:.3f}, long axis PA {r.pa:.0f}: "
                         f"pct {r.elong_pct:.0f} (comparison median "
                         f"{r.elong_ctrl_median:.3f})")
                cols = [f"caught_{int(f * 100)}pct" for f in INJECT_FRACS]
                if all(c in r and np.isfinite(r[c]) for c in cols):
                    L.append(f"      fake neighbor {INJECT_SEP:g}\" south caught: " +
                             ", ".join(f"{int(f * 100)}%: {r[c]:.0f}%"
                                       for f, c in zip(INJECT_FRACS, cols)))
        L.append("")
    txt = "\n".join(L)
    with open(path, "w") as fh:
        fh.write(txt + "\n")
    print("\n" + txt)


def plot_star(name, bands, path):
    if not bands:
        return
    nb = len(bands)
    fig, axes = plt.subplots(nb, 3, figsize=(10, 3.4 * nb), squeeze=False)
    for i, (band, (st, mod, fit, lo, src)) in enumerate(bands.items()):
        b = BANDS[band]
        ext = [-(st.H + 0.5) * st.scale, (st.H + 0.5) * st.scale] * 2
        vmax = 0.3 * st.peak
        resid = st.data - mod
        lim = max(6 * st.noise, 0.03 * st.peak)
        cx, cy = fit["dx"] * st.scale, fit["dy"] * st.scale
        for j, (img, title, kw) in enumerate([
                (st.data, "data", dict(cmap="magma", vmin=-0.05 * vmax, vmax=vmax)),
                (mod, f"PSF from {src}", dict(cmap="magma", vmin=-0.05 * vmax, vmax=vmax)),
                (resid, "data minus PSF", dict(cmap="RdBu_r", vmin=-lim, vmax=lim))]):
            ax = axes[i][j]
            ax.imshow(img, origin="lower", extent=ext, **kw)
            ax.set_title(f"{b['label']}: {title}", fontsize=8)
            ax.tick_params(labelsize=7)
            if j == 0:
                ax.set_ylabel("arcsec", fontsize=8)
            ax.plot(cx, cy, "+", color="lime", ms=8)
            n, e = st.north_east_vectors()
            Lr = 0.25 * st.H * st.scale
            ox, oy = 0.6 * st.H * st.scale, -0.6 * st.H * st.scale
            col = "white" if j < 2 else "k"
            for vec, lab in ((n, "N"), (e, "E")):
                ax.annotate("", xy=(ox + Lr * vec[0], oy + Lr * vec[1]), xytext=(ox, oy),
                            arrowprops=dict(arrowstyle="->", color=col, lw=1.2))
                ax.text(ox + 1.35 * Lr * vec[0], oy + 1.35 * Lr * vec[1], lab, fontsize=8,
                        color=col, ha="center", va="center")
        ax = axes[i][2]
        for rad in (CORE * b["fwhm"], b["search"]):
            ax.add_patch(plt.Circle((cx, cy), rad, fill=False, ls="--", color="k", lw=0.8))
        px, py = st.offset_to_pix(lo["left_east"], lo["left_north"])
        ax.plot(px * st.scale, py * st.scale, "o", mfc="none", mec="green", ms=12, mew=1.5)
        ax.text(0.02, 0.98, f"colors +-{lim / st.noise:.0f} sigma\nbiggest leftover: "
                f"{lo['left_sigma']:.1f} sigma, {lo['left_sep']:.1f}\" out",
                transform=ax.transAxes, fontsize=8, va="top")
    fig.suptitle(f"{name}: PSF subtraction. Data and model stretched to 30% of the star's "
                 "peak; leftover searched between the dashed circles; green o = biggest "
                 "leftover", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_elongation(res, matched, path):
    res = pd.DataFrame(res)
    res = res[res.psf_from.str.startswith("plain")]
    stars = list(dict.fromkeys(res.star))
    bands = [b for b in BANDS if (res.band == b).any()]
    fig, axes = plt.subplots(len(stars), len(bands), figsize=(3.6 * len(bands),
                                                               2.8 * len(stars)), squeeze=False)
    for i, s in enumerate(stars):
        for j, band in enumerate(bands):
            ax = axes[i][j]
            m = [x for x in matched if x["star"] == s and x["band"] == band]
            r = res[(res.star == s) & (res.band == band)]
            if not m or r.empty:
                ax.axis("off")
                continue
            el = [e for e in m[0]["elong"] if np.isfinite(e)]
            ax.hist(el, bins=15, color="0.75", label="plain stars, same S/N")
            ax.axvline(r.elong.iloc[0], color="tab:red", lw=2,
                       label=f"{s} ({r.elong_pct.iloc[0]:.0f}th pct)")
            ax.set_title(f"{s}, {BANDS[band]['label']}", fontsize=9)
            ax.set_xlabel("elongation (0 = round)", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.legend(fontsize=7)
    fig.suptitle("How oblong is each star vs plain stars dimmed to the same S/N?", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stars", nargs="*", help="extra stars (name as in batch_vet.csv)")
    p.add_argument("--test", action="store_true", help="only 15 comparison stars per band")
    a = p.parse_args()
    targets = DEFAULT_TARGETS + [s for s in a.stars if s not in DEFAULT_TARGETS]
    os.makedirs(FIG, exist_ok=True)
    res, matched, fig_data = run(targets, 15 if a.test else 0)
    report(res, os.path.join(RES, "psf_subtract_report.txt"))
    pd.DataFrame(res).to_csv(os.path.join(RES, "psf_subtract.csv"), index=False)
    for name, bands in fig_data.items():
        plot_star(name, bands, os.path.join(FIG, f"psf_subtract_{name}.png"))
    plot_elongation(res, matched, os.path.join(FIG, "psf_elongation.png"))
    print("\nSaved figures/psf_subtract_<star>.png, figures/psf_elongation.png, "
          "vetting/results/psf_subtract_report.txt and psf_subtract.csv")


if __name__ == "__main__":
    main()
