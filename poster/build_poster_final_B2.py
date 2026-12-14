"""Build J2133_poster_final_B2.pptx: version B with Professor Skorpen's Dec 14 edits and comments.

Her edited file (J2133_poster_final_B_two_candidates_SydneyEditsComments-1.pptx, Canvas, Dec 14)
couldn't be copied into the build folder, so this script starts from our version B and sets
every box to her positions and her wording, then makes the changes her comments ask for:
  - two-candidate SED figure (two_candidate_sed.py) in place of the single J2133+83 SED
  - Tyler's figure relabelled (poster_figures_dec14.py)
  - fake disk bullet says why 300 K is singled out (closest test to J2133+83's dust)
  - candidates text: "our best candidates", J0845-78 paragraph folded in, no "second source
    behind it", the PSF sentence moved to the next steps
  - her Discussion box and plot are gone; the Conclusion gives the plot's message in a sentence,
    a short J0845-78 statement (her Dec 14 Canvas message), and bullet points of next steps
Run from the debris-disks folder after two_candidate_sed.py and poster_figures_dec14.py:
  python poster/build_poster_final_B2.py
"""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_poster_final import A, E, set_text, text_height, place, shapes, replace_picture  # noqa: E402
from lxml import etree  # noqa: E402
from pptx import Presentation  # noqa: E402

NB = ' '
LDUST = [('L', ''), ('dust', 'sub'), ('/L', ''), ('*', 'sub')]
SRC = 'poster/J2133_poster_final_B_two_candidates.pptx'
OUT = 'poster/J2133_poster_final_B2.pptx'
BOTTOM = 20.67                     # where the column lines end

# her box positions (left, top, width, height in inches), read from her file
HERS = {
    40002: (9.43, 5.01, 8.33, 3.95), 30000: (2.27, 4.17, 4.61, 0.62), 30001: (0.3, 4.94, 8.55, 2.69),
    30002: (1.89, 7.93, 5.37, 0.67), 30003: (0.3, 8.75, 8.55, 3.43), 30004: (2.95, 12.49, 3.25, 0.62),
    30005: (0.3, 13.23, 8.55, 1.58), 40000: (0.3, 14.84, 8.58, 6.02), 30006: (12.02, 4.17, 3.01, 0.62),
    30007: (9.25, 9.45, 8.58, 1.58), 30008: (9.25, 16.03, 8.58, 4.01), 30009: (19.98, 4.17, 5.55, 0.67),
    40001: (18.31, 14.87, 9.27, 3.06), 30012: (30.29, 4.17, 3.87, 0.67), 30016: (27.98, 5.14, 7.72, 3.43),
    30017: (28.75, 15.11, 6.51, 0.62), 30018: (27.98, 16.03, 7.72, 1.95), 30019: (33.28, 17.93, 2.28, 2.85),
    40003: (9.54, 11.24, 8.0, 4.65), 40004: (18.87, 9.37, 7.75, 5.41), 9: (18.0, 4.17, 0.0, 16.5),
    10: (27.74, 4.17, 0.0, 16.5),
}


def set_size(shape, sz):
    for r in shape._element.iter(A + 'rPr', A + 'endParaRPr'):
        r.set('sz', str(sz))


def space_before(p, pts):
    ppr = p.find(A + 'pPr')
    if ppr is None:
        ppr = etree.SubElement(p, A + 'pPr')
        p.insert(0, ppr)
    for old in ppr.findall(A + 'spcBef'):
        ppr.remove(old)
    sb = etree.Element(A + 'spcBef')
    etree.SubElement(sb, A + 'spcPts').set('val', str(int(pts * 100)))
    ppr.insert(0, sb)


def bulletize(p, template_ppr):
    old = p.find(A + 'pPr')
    if old is not None:
        p.remove(old)
    p.insert(0, copy.deepcopy(template_ppr))


def paras(shape):
    return shape.text_frame._txBody.findall(A + 'p')


def fix_empty(shape, sz=2200):
    """A bare <a:p/> takes the master's default size (huge on this poster), so give it a 22 pt end run."""
    for p in paras(shape):
        if p.find(A + 'r') is None and p.find(A + 'endParaRPr') is None:
            etree.SubElement(p, A + 'endParaRPr').attrib.update({'lang': 'en-US', 'sz': str(sz), 'dirty': '0'})


prs = Presentation(SRC)
slide = prs.slides[0]
S = shapes(slide)
BULLET_PPR = paras(S[30003])[1].find(A + 'pPr')          # "•" with marL/indent, as in her file

# ---- boxes she removed (Discussion text and plot, old Conclusion label) or that get merged
for sid in (30014, 30015, 30024, 30011):
    S[sid]._element.getparent().remove(S[sid]._element)

for sid, (l, t, w, h) in HERS.items():
    place(S[sid], l, t, w, h)

# ---- column 1: her Methods and ML details
set_text(S[30005], [(0, [('We engineered an automated ML pipeline to identify and quantify infrared excesses.', 'b'),
                         (' Rayleigh-Jeans (RJ) approximations for stellar flux, pinned at 3.6 µm, were used to '
                          f'quantify the excess emission at 4.5, 8.0 and 24{NB}µm.', '')])])
set_text(S[40000], [
    (0, [('Isolation forest', '')]),
    (1, [('Purpose: ', 'b'), ('Isolate K-type stars with large excesses', '')]),
    (1, [('Settings: ', 'b'), ('100 trees', '')]),
    (1, [('Training Sample:', 'b'), (f' 59 stars with photospheric (star-like) emission at 24{NB}µm', '')]),
    (1, [('Result:', 'b'), (f' Version{NB}1 flagged the most unusual 5%, and Version{NB}2 flags any star with an '
                            'anomaly score above 0.5.', '')]),
    (0, []),
    (4, [('K-means', '')]),
    (1, [('Purpose: ', 'b'), ('Sort stars with excesses into either a ', ''), ('warm group ', 'b'),
         (f'(bright at 8{NB}µm) or a ', ''), ('cool/flat group', 'b'), (f' (bright at 24{NB}µm).', '')]),
    (1, [('Settings: ', 'b'), (f'k{NB}={NB}2, selected for its best silhouette score', '')]),
    (1, [('Training Sample: ', 'b'), (f'116 stars with excesses at 24{NB}µm, using the 8{NB}µm/24{NB}µm excess ratio', '')]),
    (1, [('Result:', 'b'), (' 27 warm and 89 cool/flat stars.', '')]),
])

# ---- column 2: her Results sentence, Tyler's relabelled figure, fake disk text
set_text(S[30007], [(0, [('The ML pipeline yielded two candidates: SSTSL2 J213307.73+830501.2 (', ''), ('J2133+83', 'b'),
                         (') and SSTSL2 J084517.41-785937.1 ', ''), ('(J0845-78)', 'b'),
                         ('. It also identified known debris disk ', ''), (f'NGC{NB}2547-ID8', 'b'), ('.', '')])])
set_size(S[30007], 2200)
tyler = replace_picture(slide, S[40003], 'figures/poster/Average_Sed_Shapes_poster.png', *HERS[40003][:2], HERS[40003][2])
set_text(S[30008], [
    ('keep', 0),
    (0, []),
    (1, [(f"For 300{NB}K dust (the test closest to J2133+83's 275 to 290{NB}K) with a fractional luminosity (", ''),
         *LDUST, (f') of 0.18%, Version{NB}1 found ', ''), ('27/51', 'b'), (f' and Version{NB}2 found ', ''),
         ('48/51', 'b'), ('. Both found all ', ''), ('51/51', 'b'), (" copies of J2133+83's disk.", '')]),
    ('keep', 3),
])

# ---- column 3: candidates
set_text(S[30009], [(0, [('CANDIDATES', 'b')])])
sed = replace_picture(slide, S[30010], 'figures/poster/two_candidates_sed.png', 18.22, 4.95, 9.3)
if 4 in S:                                     # her placeholder copy of the SED (not in our file)
    S[4]._element.getparent().remove(S[4]._element)
cut = S[40004]
place(cut, top=sed.top / E + sed.height / E + 0.1)
set_text(S[40001], [
    (0, [('Our best candidates are ', ''), ('J2133+83', 'b'), (' and ', ''), ('J0845-78', 'b'),
         ('. In the Spitzer images, blue tick marks show each star, and the orientation and pixel scale are marked.', '')]),
    (0, [('J2133+83', 'b'), (f' is a K3-K4 dwarf about 575{NB}pc away. At 24{NB}µm it is ', ''),
         ('about 10 times brighter', 'b'), (' than the stellar model. Three separate fits put the dust at ', ''),
         (f'275 to 290{NB}K', 'b'), (', with a fractional luminosity (', ''), *LDUST, (') of ', ''),
         ('0.5 to 0.7%', 'b'), ('.', '')]),
    (0, [('J0845-78', 'b'), (' is ', ''), ('6 times brighter', 'b'),
         (f' than expected at 24{NB}µm but shows no excess at 8 or 12{NB}µm, so its dust would be cooler than '
          f'about 200{NB}K. Its extra light sits 1.5 to 3.5" north of the star, so a nearby source could be '
          'contributing the extra infrared emission we see in its flux measurement.', '')]),
])
for p in paras(S[40001])[1:]:
    space_before(p, 9)
place(S[40001], top=cut.top / E + cut.height / E + 0.08)

# ---- column 4: Conclusion with next steps, then Acknowledgements
set_text(S[30012], [(0, [('CONCLUSION', 'b')])])
STEPS = [
    "Closely examine J2133+83's PSF for signs of extension or contamination, using PSF fitting and "
    "subtraction to look behind the star for aligned infrared sources like a faint galaxy.",
    f"Test whether a nearby source is adding to J0845-78's 24{NB}µm flux.",
    f"J0845-78's dust only shows up at 24{NB}µm, so its temperature is not well known.",
    'Add the SPHEREx spectrum to the SED fitter.',
    'Prepare J2133+83 for publication.',
]
set_text(S[30016], [
    (0, [('We identify SSTSL2 J213307.73+830501.2 as a', 'b'), (' ', ''), ('candidate debris disk', 'b'),
         (f', worthy of follow-up with infrared spectroscopy (1 to 5{NB}µm and longer). ', ''),
         ('This target is not recognized in prior publications.', 'b'),
         (" Its dust gives off 0.5 to 0.7% of the star's light, just under the 1% where extreme debris disks "
          f'start. Most stars with a 24{NB}µm excess in our sample are at 0.01 to 0.1%.', '')]),
    (0, [('J0845-78', 'b'), (f' is a weaker candidate. If all of its 24{NB}µm excess comes from dust, that dust '
                             "gives off at least 0.15% of the star's light.", '')]),
    (0, [('Next steps and concerns', 'b')]),
    *[(0, [(s, '')]) for s in STEPS],
])
ps = paras(S[30016])
space_before(ps[1], 14)
space_before(ps[2], 14)
for p in ps[3:]:
    bulletize(p, BULLET_PPR)
    space_before(p, 8)

# Acknowledgements: her split into two boxes, both 22 pt italic; the second makes room for the QR code
nsf = copy.deepcopy(S[30018]._element)
S[30018]._element.addnext(nsf)
set_text(S[30018], [(0, [("We thank Professor Skorpen for her guidance and SED fitting code. We used data from NASA's "
                          "Spitzer Space Telescope, 2MASS, WISE, SPHEREx and ESA's Gaia mission, and Claude Code "
                          'helped write our analysis code.', '')])])
set_size(S[30018], 2200)
nsf.find('.//{*}cNvPr').set('id', '6')
nsf.find('.//{*}cNvPr').set('name', 'TextBox 5')
S = shapes(slide)
nsf_shape = S[6]
set_text(nsf_shape, [(1, [('NSF Inclusion across the Nation of Communities of Learners of Underrepresented Discoverers in '
                           'Engineering and Science INCLUDES ALRISE Alliance NSF#2120021', '')])])
set_size(nsf_shape, 2200)
space_before(paras(nsf_shape)[0], 6)

for sh in (S[40000], S[30008]):
    fix_empty(sh)

# stack column 4: Conclusion from her top; the Acknowledgements block sits at the bottom of the column
h16 = text_height(S[30016])
place(S[30016], height=h16)
end16 = S[30016].top / E + h16
SAFE = 0.37                       # one spare line: italic wraps a little wider than the measuring fonts
h18 = text_height(S[30018]) + SAFE
place(nsf_shape, left=27.98, width=5.55)
hn = text_height(nsf_shape) + SAFE
GAP = 0.12                        # between the thank-you text and the NSF line
block = S[30017].height / E + 0.1 + h18 + GAP + max(hn, S[30019].height / E)
lab_a = max(end16 + 0.3, BOTTOM - 0.05 - block)
place(S[30017], top=lab_a)
t18 = lab_a + S[30017].height / E + 0.1
place(S[30018], top=t18, height=h18)
place(nsf_shape, top=t18 + h18 + GAP, height=hn)
place(S[30019], top=t18 + h18 + GAP)

# every auto-fit text box gets its measured height so PowerPoint and LibreOffice agree
for sid in (30001, 30003, 30005, 40000, 30007, 30008, 40001):
    place(S[sid], height=text_height(S[sid]))

report = {
    'col1 end': S[40000].top / E + S[40000].height / E,
    'col2 end': S[30008].top / E + S[30008].height / E,
    'col3 end': S[40001].top / E + S[40001].height / E,
    'conclusion end': end16,
    'ack end': max(nsf_shape.top / E + hn, S[30019].top / E + S[30019].height / E),
}
prs.save(OUT)
print({k: round(v, 2) for k, v in report.items()}, f'(column lines end at {BOTTOM}, slide at 21.0)')
