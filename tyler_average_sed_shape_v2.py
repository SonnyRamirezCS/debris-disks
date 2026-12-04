import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

# 1. Load dataset
df = pd.read_csv(r"SEIP_data.csv")

# 2. Convert Gaia DR3 Vega magnitudes to microjanskys (uJy)
gaia_zp = {
    "BPmag": ("bp_f_ujy", 3552.0),  # 0.511 um
    "Gmag": ("g_f_ujy", 3229.0),  # 0.622 um
    "RPmag": ("rp_f_ujy", 2555.0),  # 0.777 um
}

for mag_col, (flux_col, f0_jy) in gaia_zp.items():
  df[flux_col] = f0_jy * 1e6 * (10 ** (-0.4 * df[mag_col]))

# 3. Configure full optical-to-mid-IR band dictionary (ordered by wavelength)
TEFF_COL = "Teff"
ANCHOR_BAND = "i1_f_ap2"  # Normalized to IRAC 3.6 um (or swap to "rp_f_ujy")

BANDS = {
    "bp_f_ujy": 0.511,
    "g_f_ujy": 0.622,
    "rp_f_ujy": 0.777,
    "i1_f_ap2": 3.6,
    "i2_f_ap2": 4.5,
    "i3_f_ap2": 5.8,
    "i4_f_ap2": 8.0,
    "m1_f_psf": 24.0,
}

flux_cols = list(BANDS.keys())
wavelengths = np.array(list(BANDS.values()))

# 4. Mask non-positive / sentinel values and normalize each star to anchor band
valid_df = df[df[ANCHOR_BAND] > 0].copy()
for col in flux_cols:
  valid_df[col] = valid_df[col].where(valid_df[col] > 0)

norm_fluxes = valid_df[flux_cols].div(valid_df[ANCHOR_BAND], axis=0)
norm_fluxes[TEFF_COL] = valid_df[TEFF_COL]

# 5. Split into Warm vs. Cool K-dwarf subsets
warm_k = norm_fluxes[
    (norm_fluxes[TEFF_COL] >= 4500) & (norm_fluxes[TEFF_COL] <= 5200)
]
cool_k = norm_fluxes[
    (norm_fluxes[TEFF_COL] >= 3700) & (norm_fluxes[TEFF_COL] < 4500)
]


# 6. Compute median and 16th-84th percentile spread per band
def get_sed_stats(subset):
  medians = subset[flux_cols].median(skipna=True).values
  p16 = subset[flux_cols].quantile(0.16).values
  p84 = subset[flux_cols].quantile(0.84).values
  return medians, p16, p84


warm_med, warm_p16, warm_p84 = get_sed_stats(warm_k)
cool_med, cool_p16, cool_p84 = get_sed_stats(cool_k)

# 7. Plot the Gaia + Spitzer SEDs
fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(
    wavelengths,
    warm_med,
    marker="o",
    color="#d95f02",
    linewidth=2,
    label=f"Warm K Stars (4500–5200 K, n={len(warm_k)})",
)
ax.fill_between(wavelengths, warm_p16, warm_p84, color="#d95f02", alpha=0.2)

ax.plot(
    wavelengths,
    cool_med,
    marker="s",
    color="#1b9e77",
    linewidth=2,
    label=f"Cool K Stars (3700–4500 K, n={len(cool_k)})",
)
ax.fill_between(wavelengths, cool_p16, cool_p84, color="#1b9e77", alpha=0.2)

# Formatting & clean log ticks
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Wavelength (µm)", fontsize=12)
ax.set_ylabel("Normalized Flux ($F_\\nu / F_{3.6\\,\\mu m}$)", fontsize=12)
ax.set_title(
    "Gaia + Spitzer Median SED Shapes: Warm vs. Cool K Dwarfs", fontsize=13
)

ax.set_xticks([0.51, 0.78, 1.5, 3.6, 5.8, 8.0, 24.0])
ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
ax.xaxis.set_minor_formatter(ticker.NullFormatter())

ax.grid(True, which="both", linestyle="--", alpha=0.4)
ax.legend(fontsize=11)
plt.tight_layout()
plt.show()