"""Dump paragraphs and table rows of a .docx to text (for checking)."""
import sys
from docx import Document
d = Document(sys.argv[1]); out = []
for p in d.paragraphs: out.append(p.text)
for t in d.tables:
    for r in t.rows: out.append(' | '.join(c.text for c in r.cells))
txt = '\n'.join(out)
print('words', len(txt.split()), 'placeholders', txt.count('@@'), 'tables', len(d.tables), 'images', len(d.inline_shapes))
if len(sys.argv) > 2: print(txt[:int(sys.argv[2])])
