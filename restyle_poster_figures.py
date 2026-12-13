"""Rerun poster_figures.py's funnel, fake-disk and cutout figures in the Morales palette
(blue for our data, red for J2133+83, grays for the rest, ticks inside the axes)."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path.cwd()))
import poster_figures as pf
out = Path(sys.argv[1])
pf.OUT = (Path.cwd() / out).resolve()
pf.BLUE, pf.ORANGE = '#1f77b4', '#d62728'
pf.RAMP = ['#9ecae1', '#7fb4d9', '#5f9fd0', '#3f8ac6', '#1f77b4', '#1a65a0', '#14528a']
pf.STYLE.update({'xtick.direction': 'in', 'ytick.direction': 'in', 'axes.edgecolor': '#1a1a1a',
                 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans']})
for name in sys.argv[2:]:
    plt.rcParams.update(pf.STYLE)
    print(name)
    pf.JOBS[name]()
