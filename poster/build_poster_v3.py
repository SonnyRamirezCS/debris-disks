"""
build_poster_v3.py: J2133_poster_draft_v2.pptx -> J2133_poster_draft_v3_morales_style.pptx

Keeps Skorpen's template header (title band, logos, college line) and every text box the class already
approved, and restyles the body the way Farisa Morales lays out her debris disk posters:
  - white body, section titles in dark red sentence case with a thin red rule under them, no boxes
  - an Abstract up top, numbered figures with captions, a References list
  - figures redrawn in her style (morales_style_figures.py, restyle_poster_figures.py)
Text changes: Introduction -> Abstract (rewritten), "Fig. N." added to captions, "(plot at right)" -> "(Fig. 6)",
one new Discussion paragraph (Morales comparison, cold belt), one Conclusion sentence, References.
"""
import copy
import math
import sys
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from PIL import Image

SRC, OUT, FIG = sys.argv[1], sys.argv[2], sys.argv[3]
RED = RGBColor(0x9E, 0x1B, 0x32)
INK = RGBColor(0x1A, 0x1A, 0x1A)
GRAY = RGBColor(0x40, 0x40, 0x40)
EMU = 914400
COLX = [0.30, 9.25, 18.20, 27.15]
COLW = 8.55
TOP, BOTTOM = 4.50, 20.80

prs = Presentation(SRC)
slide = prs.slides[0]
shapes = list(slide.shapes)
inch = lambda e: e / EMU


def find(name=None, top=None):
    for sh in slide.shapes:
        if (name is None or sh.name == name) and (top is None or abs(inch(sh.top) - top) < 0.06):
            return sh
    raise KeyError((name, top))


# ---------------------------------------------------------------- what stays from v2
txt = {
    'abstract': find('Text', 5.19), 'data': find('Text', 8.47), 'methods': find('Text', 12.85),
    'ml': find('ML details'), 'funnel': find('Text', 8.81), 'fake': find('Text', 14.78),
    'j2133': find('Text', 10.22), 'cutouts': find('Text', 16.70), 'discussion': find('Text', 9.39),
    'conclusion': find('Text', 14.38), 'ack': find('Acknowledgements')}
labels = {sh.name: sh for sh in slide.shapes if sh.name.startswith('Label')}
old_pics = ['J2133_SED_rerun_poster', 'repo_qr', 'funnel', 'Average_Sed_Shapes_poster', 'fake_disk_limit',
            'J2133_cutouts', 'dust_brightness']
for n in old_pics:
    sh = find(n)
    sh._element.getparent().remove(sh._element)


def plain(sh):
    """No outline, no fill, top-anchored, small insets."""
    sh.line.fill.background()
    sh.fill.background()
    tf = sh.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)


def set_runs(para, parts, size, color=INK):
    """parts: list of (text, bold). Clears the paragraph's runs first."""
    for r in list(para.runs):
        r._r.getparent().remove(r._r)
    for t, b in parts:
        r = para.add_run()
        r.text = t
        r.font.size = Pt(size)
        r.font.bold = b
        r.font.name = 'Arial'
        r.font.color.rgb = color


def prefix(sh, label):
    """Put a bold 'Fig. N.' in front of the first paragraph, same size as its text."""
    para = sh.text_frame.paragraphs[0]
    first = para.runs[0]
    r = copy.deepcopy(first._r)
    para._p.insert(list(para._p).index(first._r), r)
    from pptx.text.text import _Run
    run = _Run(r, para)
    run.text = label + ' '
    run.font.bold = True


def add_par(sh, parts, size, space_before=8):
    p = sh.text_frame.add_paragraph()
    set_runs(p, parts, size)
    p.space_before = Pt(space_before)
    return p


def replace_text(sh, old, new):
    for para in sh.text_frame.paragraphs:
        for r in para.runs:
            if old in r.text:
                r.text = r.text.replace(old, new)
                return
    raise ValueError(old)


def est_height(sh):
    """Rough height of a text box in inches from its characters (Arial, 0.5 em average width)."""
    w = inch(sh.width) - 0.1
    h = 0.08
    for para in sh.text_frame.paragraphs:
        size = max([r.font.size.pt for r in para.runs if r.font.size] or [20])
        text = ''.join(r.text for r in para.runs)
        cpl = w * 72 / (size * 0.50)
        lines = max(1, math.ceil(len(text) / cpl))
        h += lines * size * 1.2 / 72 + (para.space_before.pt / 72 if para.space_before else 0)
    return h


# ---------------------------------------------------------------- text edits
ab = txt['abstract'].text_frame
for p in list(ab.paragraphs)[1:]:
    p._p.getparent().remove(p._p)
set_runs(ab.paragraphs[0], [
    ('A ', False), ('debris disk', True), (' is a belt of dust around a star, made when asteroids collide or comets '
     'sublimate. The star heats the dust, which glows in the infrared, so the star looks brighter at long wavelengths '
     'than the star alone should be. We used machine learning on Spitzer data (3.6 to 24 µm) to look for K dwarf '
     'stars with that extra infrared light. Our best candidate, ', False), ('J2133+83', True),
    (', is about 10 times brighter than its star at 24 µm, and for its star its dust is at least 20 times brighter '
     'than any warm belt in the Herschel sample of Morales et al. (2016).', False)], 22)

prefix(txt['funnel'], 'Fig. 1.')
prefix(txt['fake'], 'Fig. 3.')
prefix(txt['cutouts'], 'Fig. 5.')
replace_text(txt['j2133'], '(plot at right)', '(Fig. 6)')

dis = txt['discussion'].text_frame
for p in list(dis.paragraphs)[1:]:
    p._p.getparent().remove(p._p)
set_runs(dis.paragraphs[0], [
    ('J2133+83 ', False), ('met all of our requirements', True), ('. Its 8 µm image looks slightly extended, but '
     'nearby stars in the same image look the same way, so it may be the instrument. A ', False),
    ('faint background galaxy', True), (' lined up with the star is still possible, since Spitzer can\'t separate '
     'sources closer than about 2 arcsec (odds of about ', False), ('1 in 3,000', True), (' within 1 arcsec). ', False),
    ('PSF subtraction', True), (' can test this by removing the star\'s light from the image.', False)], 20)
add_par(txt['discussion'], [
    ('Its dust is far brighter for its star than any of the 57 warm belts that Morales et al. (2016) found around '
     'nearby A and Sun-like stars (Fig. 6), partly because at 575 pc Spitzer could only see a disk this bright. A cold '
     'outer belt like theirs would peak near 100 µm (Fig. 4a), where we have no data yet.', False)], 20)
for para in txt['ack'].text_frame.paragraphs:
    for r in para.runs:
        r.font.size = Pt(14)
add_par(txt['ack'], [('References', True)], 14, 6)
for ref in ['Meng, H. Y. A., et al. 2014, Science, 345, 1032',
            'Morales, F. Y., Bryden, G., Werner, M. W., & Stapelfeldt, K. R. 2016, ApJ, 831, 97',
            'Papovich, C., et al. 2004, ApJS, 154, 70']:
    add_par(txt['ack'], [(ref, False)], 13, 1)

for k, sh in txt.items():
    if k != 'ack':
        for para in sh.text_frame.paragraphs:
            for r in para.runs:
                r.font.size = Pt(20)
for sh in txt.values():
    plain(sh)
    sh.width = Inches(COLW)
txt['ack'].width = Inches(COLW - 1.55)

# ---------------------------------------------------------------- section titles: dark red, sentence case, red rule
rename = {'Label INTRODUCTION': 'Abstract', 'Label DATASET': 'Data', 'Label METHODS': 'Methods',
          'Label RESULTS': 'Results', 'Label RESULTS: J2133+83': 'Results: J2133+83', 'Label DISCUSSION': 'Discussion',
          'Label CONCLUSION': 'Conclusion', 'Label ACKNOWLEDGEMENTS': 'Acknowledgements'}
rules = []
for name, new in rename.items():
    sh = labels[name]
    sh.fill.background()
    sh.line.fill.background()
    tf = sh.text_frame
    tf.margin_left = Inches(0.0)
    tf.vertical_anchor = MSO_ANCHOR.BOTTOM
    para = tf.paragraphs[0]
    para.alignment = PP_ALIGN.LEFT
    set_runs(para, [(new, True)], 32, RED)
    sh.width, sh.height = Inches(COLW), Inches(0.56)
    rule = slide.shapes.add_shape(1, 0, 0, Inches(COLW), Inches(0.035))
    rule.fill.solid(); rule.fill.fore_color.rgb = RED; rule.line.fill.background(); rule.shadow.inherit = False
    rule.name = 'rule ' + new
    rules.append((sh, rule))
rule_of = {sh.name: r for sh, r in rules}


def caption(text_parts, size=17):
    tb = slide.shapes.add_textbox(0, 0, Inches(COLW), Inches(1))
    plain(tb)
    set_runs(tb.text_frame.paragraphs[0], text_parts, size, GRAY)
    return tb


def picture(path, width):
    im = Image.open(path)
    h = width * im.height / im.width
    return slide.shapes.add_picture(path, 0, 0, Inches(width), Inches(h))


fig = lambda n: f'{FIG}/{n}'
objective = slide.shapes.add_textbox(0, 0, Inches(COLW), Inches(1))
plain(objective)
set_runs(objective.text_frame.paragraphs[0], [
    ('Use machine learning on Spitzer survey data to find debris disk candidates around K dwarf stars, then test the '
     'best one with its images, SPHEREx and known disks.', False)], 20)
txt['objective'] = objective
obj_label = copy.deepcopy(labels['Label DATASET']._element)
labels['Label DATASET']._element.addnext(obj_label)
obj_label = [sh for sh in slide.shapes if sh._element is obj_label][0]
obj_label.name = 'Label OBJECTIVE'
set_runs(obj_label.text_frame.paragraphs[0], [('Objective', True)], 32, RED)
rule = slide.shapes.add_shape(1, 0, 0, Inches(COLW), Inches(0.035))
rule.fill.solid(); rule.fill.fore_color.rgb = RED; rule.line.fill.background(); rule.shadow.inherit = False
rule_of['Label OBJECTIVE'] = rule
labels['Label OBJECTIVE'] = obj_label

caps = {
    'shapes': caption([('Fig. 2. ', True), ('Median SED shapes of warm and cool K stars in the SEIP catalog (blue), '
                       'drawn over 250 stars from each group (gray). Shading is the 16th to 84th percentile. Each '
                       'star\'s fluxes are divided by its own 3.6 µm flux.', False)]),
    'sed': caption([('Fig. 4. ', True), ('(a) J2133+83 with the star model (gray) and dust at about 275 K (red). The dotted curve '
                    'shows where a cold outer belt would peak. (b) Measured flux divided by the star model.', False)]),
    'compare': caption([('Fig. 6. ', True), ('Warm dust temperature vs. brightness for J2133+83, other warm excesses in '
                        'our pipeline, and the 57 warm belts in Morales et al. (2016).', False)]),
}



def measure(shapes_by_key):
    """Real text heights: copy each text box onto its own slide, render with LibreOffice, read the text bottoms."""
    import subprocess, tempfile, os, fitz
    from pptx import Presentation as P
    m = P(); m.slide_width, m.slide_height = prs.slide_width, prs.slide_height
    keys = list(shapes_by_key)
    for k in keys:
        sl = m.slides.add_slide(m.slide_layouts[6])
        el = copy.deepcopy(shapes_by_key[k]._element)
        sl.shapes._spTree.append(el)
        sh = sl.shapes[-1]
        sh.left, sh.top, sh.height = Inches(0.5), Inches(0.5), Inches(12)
    d = tempfile.mkdtemp()
    m.save(f'{d}/m.pptx')
    subprocess.run(['soffice', '--headless', '--convert-to', 'pdf', '--outdir', d, f'{d}/m.pptx'],
                   capture_output=True, timeout=180)
    doc = fitz.open(f'{d}/m.pdf')
    out = {}
    for k, page in zip(keys, doc):
        ys = [b[3] for b in page.get_text('blocks') if b[4].strip()]
        out[k] = (max(ys) / 72 - 0.5 + 0.06) if ys else 0.3
    return out

# ---------------------------------------------------------------- layout, column by column
GAP = 0.08


def stack(col, items, gap=GAP):
    """items: (shape, kind) placed top to bottom; kind 'label' places its rule too; 'pic' is centered."""
    x0, y = COLX[col], TOP
    for sh, kind in items:
        if kind == 'label':
            sh.left, sh.top = Inches(x0), Inches(y)
            r = rule_of[sh.name]
            r.left, r.top = Inches(x0), Inches(y + 0.57)
            y += 0.57 + 0.035 + 0.08
            continue
        if kind == 'pic':
            sh.left = Inches(x0 + (COLW - inch(sh.width)) / 2)
            sh.top = Inches(y)
            y += inch(sh.height) + 0.06
            continue
        h = HEIGHTS[id(sh)]
        sh.left, sh.top, sh.height = Inches(x0), Inches(y), Inches(h)
        y += h + (0.16 if kind == 'text' else gap)
    return y


_all = dict(txt); _all.update({'cap_' + k: v for k, v in caps.items()})
_h = measure(_all)
HEIGHTS = {id(_all[k]): v for k, v in _h.items()}
for k, v in _h.items():
    print(f'  {k:12s} {v:.2f} in')
p_funnel = picture(fig('funnel.png'), 6.2)
p_shapes = picture(fig('fig_shapes.png'), 7.2)
p_fake = picture(fig('fake_disk_limit.png'), 6.2)
p_sed = picture(fig('fig_sed.png'), 6.1)
p_cut = picture(fig('J2133_cutouts.png'), 7.2)
p_cmp = picture(fig('fig_compare.png'), 6.3)
p_qr = slide.shapes.add_picture(fig('repo_qr.png'), 0, 0, Inches(1.45))

ends = [
    stack(0, [(labels['Label INTRODUCTION'], 'label'), (txt['abstract'], 'text'),
              (labels['Label OBJECTIVE'], 'label'), (txt['objective'], 'text'),
              (labels['Label DATASET'], 'label'), (txt['data'], 'text'),
              (labels['Label METHODS'], 'label'), (txt['methods'], 'cap'), (txt['ml'], 'text')]),
    stack(1, [(labels['Label RESULTS'], 'label'), (p_funnel, 'pic'), (txt['funnel'], 'text'),
              (p_shapes, 'pic'), (caps['shapes'], 'text'), (p_fake, 'pic'), (txt['fake'], 'text')]),
    stack(2, [(labels['Label RESULTS: J2133+83'], 'label'), (p_sed, 'pic'), (caps['sed'], 'text'),
              (txt['j2133'], 'text'), (p_cut, 'pic'), (txt['cutouts'], 'text')]),
    stack(3, [(labels['Label DISCUSSION'], 'label'), (p_cmp, 'pic'), (caps['compare'], 'text'),
              (txt['discussion'], 'text'), (labels['Label CONCLUSION'], 'label'), (txt['conclusion'], 'text'),
              (labels['Label ACKNOWLEDGEMENTS'], 'label'), (txt['ack'], 'text')]),
]
p_qr.left = Inches(COLX[3] + COLW - inch(p_qr.width))
p_qr.top = txt['ack'].top
for i, e in enumerate(ends):
    print(f'column {i + 1} ends at {e:.2f} in (poster bottom {BOTTOM})')
prs.save(OUT)
print('saved', OUT)
