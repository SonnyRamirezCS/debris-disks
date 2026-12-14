"""Version A plus one Conclusion sentence about J0845-78 (Skorpen, Dec 14: use a brief
conclusion statement instead of adding the second candidate to the Discussion figure).

Run from the debris-disks folder:
  python poster/add_conclusion_line.py poster/J2133_poster_final_A.pptx poster/J2133_poster_final_A2.pptx
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_poster_final import E, set_text, text_height, place, shapes
from pptx import Presentation

NB = ' '
src, out = sys.argv[1], sys.argv[2]
prs = Presentation(src)
S = shapes(prs.slides[0])

set_text(S[30016], [(0, [('We identify SSTSL2 J213307.73+830501.2 as a', 'b'), (' ', ''),
                         ('candidate debris disk', 'b'),
                         (f', worthy of follow-up with infrared spectroscopy (1 to 5{NB}µm and longer). ', ''),
                         ('This target is not recognized in prior publications.', 'b'),
                         (' In our next steps, we will use point-spread function (PSF) subtraction to look '
                          'behind the star for aligned sources of infrared emission, like a faint galaxy, and '
                          'add the SPHEREx spectrum to the SED fitter in preparation for publication. ', ''),
                         ('J0845-78', 'b'),
                         (' is a weaker second candidate, since a source likely sits behind it.', '')])])

# re-stack column 4 below the Conclusion text with the same gaps as the build script
gap_lab, gap_txt = 0.12, 0.08   # 0.03 in tighter than the build script, for headroom
t16 = S[30016].top / E
h16 = text_height(S[30016])
place(S[30016], height=h16)
lab_a = t16 + h16 + gap_lab
place(S[30017], top=lab_a)
t18 = lab_a + S[30017].height / E + gap_txt
place(S[30018], top=t18)
place(S[30019], top=t18)
h18 = text_height(S[30018])
end = max(t18 + h18, t18 + S[30019].height / E)
print({'conclusion h': round(h16, 2), 'ack label': round(lab_a, 2), 'col 4 end': round(end, 2), 'limit': 20.67})
prs.save(out)
