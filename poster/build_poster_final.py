"""Build the final poster versions from Professor Skorpen's edited file (Dec 13 comments).

Version A: her layout with every comment addressed.
Run from the debris-disks folder after poster_figures_dec14.py.
Version B: same, plus J0845-78's Spitzer images under J2133+83's (two candidates).
"""
import copy
import sys

from lxml import etree
from PIL import ImageFont
from pptx import Presentation
from pptx.util import Emu, Inches

E = 914400
A = '{http://schemas.openxmlformats.org/drawingml/2006/main}'
FONTS = {False: ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf', 1000),
         True: ImageFont.truetype('/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf', 1000)}
LINE = 1.2   # single line spacing in PowerPoint for Arial, as a multiple of the font size


def shapes(slide):
    return {sh.shape_id: sh for sh in slide.shapes}


def set_text(shape, paras):
    """paras: list of ('keep', i) to keep the old paragraph i as is, or (i, runs) to build a new
    paragraph from old paragraph i's formatting, runs = [(text, style)], style in '', 'b', 'sub'."""
    tb = shape.text_frame._txBody
    old = tb.findall(A + 'p')
    new = []
    for kind, val in paras:
        if kind == 'keep':
            new.append(copy.deepcopy(old[val]))
            continue
        tpl = old[kind]
        p = copy.deepcopy(tpl)
        tr = None
        for r in list(p):
            if r.tag in (A + 'r', A + 'br', A + 'fld'):
                if tr is None and r.tag == A + 'r':
                    tr = r
                p.remove(r)
        end = p.find(A + 'endParaRPr')
        for text, style in val:
            r = copy.deepcopy(tr)
            rpr = r.find(A + 'rPr')
            if rpr is None:
                rpr = etree.SubElement(r, A + 'rPr')
                r.insert(0, rpr)
            for k in ('b', 'baseline', 'strike'):
                if k in rpr.attrib:
                    del rpr.attrib[k]
            if style in ('b', 'b+sub'):
                rpr.set('b', '1')
            if style.endswith('sub'):
                rpr.set('baseline', '-25000')
            r.find(A + 't').text = text
            if end is not None:
                end.addprevious(r)
            else:
                p.append(r)
        new.append(p)
    for p in old:
        tb.remove(p)
    for p in new:
        tb.append(p)


def text_height(shape):
    """Height in inches the text needs at the shape's width (word wrap with Arial-metric fonts)."""
    tf = shape.text_frame
    bp = tf._txBody.find(A + 'bodyPr')
    lins = int(bp.get('lIns', 91440)) / E
    rins = int(bp.get('rIns', 91440)) / E
    tins = int(bp.get('tIns', 45720)) / E
    bins = int(bp.get('bIns', 45720)) / E
    total = tins + bins
    for p in tf.paragraphs:
        ppr = p._p.pPr
        marl = int(ppr.get('marL', 0)) / E if ppr is not None else 0
        avail = shape.width / E - lins - rins - marl
        before = after = 0.0
        if ppr is not None:
            sb = ppr.find(A + 'spcBef/' + A + 'spcPts')
            sa = ppr.find(A + 'spcAft/' + A + 'spcPts')
            before = int(sb.get('val')) / 100 / 72 if sb is not None else 0
            after = int(sa.get('val')) / 100 / 72 if sa is not None else 0
        size = None
        words = []                      # (text, bold, size_pt) pieces split on spaces
        for r in p.runs:
            sz = r.font.size.pt if r.font.size else 18
            size = size or sz
            scale = 0.66 if r._r.rPr is not None and r._r.rPr.get('baseline') else 1.0
            for piece in r.text.replace(' ', '\u0001').split(' '):
                words.append((piece.replace('\u0001', ' '), bool(r.font.bold), sz * scale))
                words.append((' ', bool(r.font.bold), sz * scale))
        if size is None:                # empty paragraph: one line at the end-run size
            end = p._p.find(A + 'endParaRPr')
            size = int(end.get('sz')) / 100 if end is not None and end.get('sz') else 22
            total += before + after + size * LINE / 72
            continue
        lines, x = 1, 0.0
        # glue pieces back into words (a word can span runs, e.g. L + dust)
        tokens, cur = [], []
        for t, b, sz in words:
            if t == ' ':
                if cur:
                    tokens.append(cur)
                    cur = []
                tokens.append([(' ', b, sz)])
            elif t:
                cur.append((t, b, sz))
        if cur:
            tokens.append(cur)
        for tok in tokens:
            w = sum(FONTS[b].getlength(t) / 1000 * sz / 72 for t, b, sz in tok)
            if tok[0][0] == ' ':
                x += w
                continue
            if x + w > avail and x > 0:
                lines += 1
                x = w
            else:
                x += w
        total += before + after + lines * size * LINE / 72
    return total


def place(shape, left=None, top=None, width=None, height=None):
    if left is not None:
        shape.left = Emu(int(left * E))
    if top is not None:
        shape.top = Emu(int(top * E))
    if width is not None:
        shape.width = Emu(int(width * E))
    if height is not None:
        shape.height = Emu(int(height * E))


def replace_picture(slide, old, path, left, top, width):
    """New picture in the same z-order spot as the old one, at the given width (height from the image)."""
    pic = slide.shapes.add_picture(path, Inches(left), Inches(top), width=Inches(width))
    pic.name = old.name
    old._element.addprevious(pic._element)
    old._element.getparent().remove(old._element)
    return pic


def drop_comments(slide):
    """Remove the comments part and the slide's pointer to it (a leftover pointer makes PowerPoint
    offer to repair the file)."""
    P = '{http://schemas.openxmlformats.org/presentationml/2006/main}'
    for ext in slide._element.iter(P + 'ext'):
        if any(etree.QName(c).localname == 'commentRel' for c in ext):
            ext.getparent().remove(ext)
    for rid, rel in list(slide.part.rels.items()):
        if rel.reltype.endswith('/comments'):
            slide.part.drop_rel(rid)


# small typo fixes in the edited text: (old text inside one run, new text)
FIXES = [('Observed by Gaia. ', 'Observed by Gaia'),
         ('Galactic (Within the Milky Way Galaxy)', 'Galactic (within the Milky Way Galaxy)'),
         ('Main-sequence (Surface gravities log(g) > 3.8).', 'Main-sequence (surface gravity log(g) > 3.8)'),
         ('Not found within star forming or', 'Not found within star-forming or'),
         (' (star-like) emission at 24\u00a0µm. ', ' (star-like) emission at 24\u00a0µm'),
         ('116 stars excesses at 24\u00a0µm, and by comparing to the 8\u00a0µm/24\u00a0µm excess ratio',
          '116 stars with excesses at 24\u00a0µm, using the 8\u00a0µm/24\u00a0µm excess ratio'),
         ('and the orientation and pixel scale is also indicated with markers. The images look ideal besides a '
          'slight extension to the south east of the 8.0 exposures. ',
          'and the orientation and pixel scale are also indicated with markers. The images look ideal besides a '
          'slight extension to the southeast in the 8.0\u00a0µm image.')]


def apply_fixes(slide):
    done = set()
    for sh in slide.shapes:
        if not sh.has_text_frame:
            continue
        for p in sh.text_frame.paragraphs:
            for r in p.runs:
                for old, new in FIXES:
                    if old in r.text:
                        r.text = r.text.replace(old, new)
                        done.add(old)
    return len(done)


NB = ' '
LDUST = [('L', ''), ('dust', 'sub'), ('/L', ''), ('*', 'sub')]


def build(version, out):
    prs = Presentation('poster/SydneyEdits_SonnyTylerPoster-2.pptx')
    slide = prs.slides[0]
    drop_comments(slide)
    S = shapes(slide)

    # ---- column 2: Results ----------------------------------------------------------------
    funnel = replace_picture(slide, S[30020], 'figures/poster/funnel.png', 9.62, 4.91, 7.49)
    set_text(S[30007], [(0, [('The ML pipeline isolated debris disk candidate SSTSL2 J213307.73+830501.2 (', ''),
                             ('J2133+83', 'b'),
                             ('). The other two stars with warm dust are a young star and a blend of two '
                              'sources. With the crowding cut off, the pipeline also finds ', ''),
                             (f'NGC{NB}2547-ID8', 'b'), (', a known collision disk.', '')])])
    t7 = funnel.top / E + funnel.height / E + 0.06
    place(S[30007], top=t7)
    h7 = text_height(S[30007])
    sed_top = t7 + h7 + 0.12
    shapes_pic = replace_picture(slide, S[30021], 'figures/poster/Average_Sed_Shapes_poster.png', 9.54, sed_top, 8.0)
    set_text(S[30008], [
        (0, [('To verify the identification of faint disks, ', ''),
             ('we added fake disk emission to 51 stars without excesses. ', 'b'),
             (f'We applied disk temperatures ranging from 100 to 500{NB}K and fractional luminosities (', ''),
             *LDUST, (') from 0.001% to 1%.', '')]),
        ('keep', 1), ('keep', 2),
        (1, [(f'From 150 to 400{NB}K, ', ''), (f'Version{NB}2', 'b'),
             (' finds at least 90% of disks as faint as ', ''), ('0.18%', 'b'),
             (f" of the star's light. Version{NB}1 needs disks about 2 to 3 times brighter.", '')])])
    t8 = shapes_pic.top / E + shapes_pic.height / E + 0.06
    place(S[30008], top=t8)
    S[30022]._element.getparent().remove(S[30022]._element)       # fake disk plot, now key values

    # ---- column 3: J2133+83 -----------------------------------------------------------------
    p0 = [('Our best candidate, ', ''), ('J2133+83', 'b'),
          (f', is a K3-K4 dwarf about 575{NB}pc away. At 24{NB}µm it is ', ''), ('about 10 times brighter', 'b'),
          (' than the stellar model. Three separate fits put the dust at ', ''), (f'275 to 290{NB}K', 'b'),
          (', with a fractional luminosity (', ''), *LDUST, (') of ', ''), ('0.5 to 0.7%', 'b'), ('.', '')]
    if version == 'A':
        set_text(S[40001], [(0, p0), ('keep', 1), ('keep', 2)])
        place(S[40001], top=13.18)
    else:
        sed = S[30010]
        place(sed, left=22.47 - 6.39 / 2, top=4.93, width=6.39, height=6.39 * 4.91 / 7.20)
        cut = replace_picture(slide, S[30023], 'figures/poster/two_candidates_cutouts.png', 18.45, 0, 7.75)
        place(cut, left=22.47 - cut.width / E / 2, top=sed.top / E + sed.height / E + 0.08)
        set_text(S[40001], [(0, p0), ('keep', 1),
                            (2, [("In the Spitzer images, blue tick marks show each star, and the orientation and "
                                  "pixel scale are marked. J2133+83's images look ideal besides a slight extension "
                                  f"to the southeast at 8.0{NB}µm.", '')])])
        place(S[40001], top=cut.top / E + cut.height / E + 0.08)
        set_text(S[30011], [(0, [('SSTSL2 J084517.41-785937.1 (J0845-78) ', 'b'), ('is our ', ''),
                                 ('next best candidate', 'b'),
                                 (f'. It is 6 times brighter than expected at 24{NB}µm, but its extra light sits '
                                  '1.5 to 3.5" north of the star. That points to a second source behind it.', '')])])
    h40 = text_height(S[40001])
    place(S[30011], top=S[40001].top / E + h40 + 0.12)

    # ---- column 4: Discussion, Conclusion, Acknowledgements ----------------------------------
    dust = S[30024]
    dw = 7.9
    place(dust, left=31.39 - dw / 2, top=5.05, width=dw, height=dw * 5.03 / 8.88)
    set_text(S[30014], [(0, [(f'Each dot in the plot above is a star with a 24{NB}µm excess, placed by how much of '
                              "the star's light its dust gives off (", ''), *LDUST,
                             ('). Most sit at 0.01 to 0.1%, while ', ''), ('J2133+83 is at 0.5 to 0.7%', 'b'),
                             (', just under the 1% line where extreme debris disks start. ', ''),
                             ('J2133+83 meets all requirements', 'b'),
                             ('. The slight extension in its images may be physical or an artifact of the '
                              'instrument, since nearby objects share similar characteristics.', '')])])
    t14 = dust.top / E + dust.height / E + 0.06
    place(S[30014], top=t14)
    h14 = text_height(S[30014])
    set_text(S[30016], [(0, [('We identify SSTSL2 J213307.73+830501.2 as a', 'b'), (' ', ''),
                             ('candidate debris disk', 'b'),
                             (f', worthy of follow-up with infrared spectroscopy (1 to 5{NB}µm and longer). ', ''),
                             ('This target is not recognized in prior publications.', 'b'),
                             (' In our next steps, we will use point-spread function (PSF) subtraction to look '
                              'behind the star for aligned sources of infrared emission, like a faint galaxy, and '
                              'add the SPHEREx spectrum to the SED fitter in preparation for publication.', '')])])
    lab_c = t14 + h14 + 0.15
    place(S[30015], top=lab_c)
    t16 = lab_c + S[30015].height / E + 0.1
    place(S[30016], top=t16)
    h16 = text_height(S[30016])
    lab_a = t16 + h16 + 0.15
    place(S[30017], top=lab_a)
    t18 = lab_a + S[30017].height / E + 0.1
    place(S[30018], top=t18)
    place(S[30019], top=t18)
    h18 = text_height(S[30018])

    # every spAutoFit box gets its measured height so PowerPoint and LibreOffice agree
    for sid, h in ((30007, h7), (40001, h40), (30014, h14), (30016, h16), (30018, h18)):
        place(S[sid], height=h)
    place(S[30008], height=text_height(S[30008]))
    place(S[30011], height=text_height(S[30011]))

    report = {
        'results end': S[30008].top / E + S[30008].height / E,
        'J2133 col end': S[30011].top / E + S[30011].height / E,
        'ack end': t18 + h18, 'qr end': t18 + S[30019].height / E,
    }
    print('  typo fixes applied:', apply_fixes(slide))
    prs.save(out)
    print(version, {k: round(v, 2) for k, v in report.items()}, '(bottom line ends at 20.67)')


if __name__ == '__main__':
    build('A', 'poster/J2133_poster_final_A.pptx')
    build('B', 'poster/J2133_poster_final_B_two_candidates.pptx')
