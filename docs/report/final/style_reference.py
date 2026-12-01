"""Build reference.docx: the Word styles pandoc uses, set to the look of the team's draft.

Times New Roman 11 pt, justified body with 6 pt after, centered title block, 9 pt centered
captions, bordered tables with a shaded header row, Courier New for code.
Usage: python style_reference.py <base.docx> reference.docx
"""
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

base, out = sys.argv[1], sys.argv[2]
TNR = '<w:rFonts w:ascii="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman" w:hAnsi="Times New Roman"/>'
BORDER = 'w:val="single" w:color="BFBFBF" w:sz="4" w:space="0"'


def para(style_id, name, ppr, rpr="", based="Normal"):
    return (f'<w:style w:type="paragraph" w:customStyle="1" w:styleId="{style_id}"><w:name w:val="{name}"/>'
            f'<w:basedOn w:val="{based}"/><w:qFormat/><w:pPr>{ppr}</w:pPr><w:rPr>{TNR}{rpr}</w:rPr></w:style>')


SMALL = '<w:sz w:val="18"/><w:szCs w:val="18"/>'
STYLES = [
    para("BodyText", "Body Text", '<w:spacing w:after="120" w:before="0"/><w:jc w:val="both"/>'),
    para("FirstParagraph", "First Paragraph", '<w:spacing w:after="120" w:before="0"/><w:jc w:val="both"/>', based="BodyText"),
    para("Compact", "Compact", '<w:spacing w:after="0" w:before="0"/><w:jc w:val="left"/>', SMALL),
    para("Author", "Author", '<w:spacing w:after="80" w:before="0"/><w:jc w:val="center"/>'),
    para("Abstract", "Abstract", '<w:spacing w:after="120" w:before="240"/><w:jc w:val="both"/>', '<w:b/><w:bCs/>'),
    para("IndexTerms", "Index Terms", '<w:spacing w:after="200" w:before="0"/><w:jc w:val="left"/>'),
    para("Figure", "Figure", '<w:keepNext/><w:spacing w:after="80" w:before="200"/><w:jc w:val="center"/>'),
    para("FigureCaption", "Figure Caption", '<w:spacing w:after="220" w:before="0"/><w:jc w:val="center"/>', SMALL),
    para("TableTitle", "Table Title", '<w:keepNext/><w:spacing w:after="80" w:before="200"/><w:jc w:val="center"/>', '<w:b/><w:bCs/>' + SMALL),
    para("BlockText", "Block Text", '<w:spacing w:after="60" w:before="0"/><w:ind w:left="360"/><w:jc w:val="both"/>'),
    para("Reference", "Reference", '<w:spacing w:after="60" w:before="0"/><w:ind w:left="420" w:hanging="420"/><w:jc w:val="left"/>', '<w:sz w:val="20"/><w:szCs w:val="20"/>'),
    ('<w:style w:type="character" w:customStyle="1" w:styleId="VerbatimChar"><w:name w:val="Verbatim Char"/>'
     '<w:rPr><w:rFonts w:ascii="Courier New" w:cs="Courier New" w:eastAsia="Courier New" w:hAnsi="Courier New"/>'
     '<w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr></w:style>'),
    ('<w:style w:type="table" w:customStyle="1" w:styleId="Table"><w:name w:val="Table"/><w:basedOn w:val="TableNormal"/><w:qFormat/>'
     f'<w:tblPr><w:tblBorders><w:top {BORDER}/><w:left {BORDER}/><w:bottom {BORDER}/><w:right {BORDER}/>'
     f'<w:insideH {BORDER}/><w:insideV {BORDER}/></w:tblBorders>'
     '<w:tblCellMar><w:top w:type="dxa" w:w="50"/><w:left w:type="dxa" w:w="80"/><w:bottom w:type="dxa" w:w="50"/>'
     '<w:right w:type="dxa" w:w="80"/></w:tblCellMar></w:tblPr>'
     '<w:tblStylePr w:type="firstRow"><w:rPr><w:b/><w:bCs/></w:rPr><w:trPr><w:tblHeader/></w:trPr>'
     '<w:tcPr><w:shd w:val="clear" w:color="auto" w:fill="EFEEEA"/></w:tcPr></w:tblStylePr></w:style>'),
]

tmp = Path(tempfile.mkdtemp())
with zipfile.ZipFile(base) as z:
    z.extractall(tmp)
p = tmp / "word" / "styles.xml"
s = p.read_text(encoding="utf-8")
for sid in ("BlockText", "BodyText", "FirstParagraph", "Compact", "Author", "Abstract", "IndexTerms", "Figure", "FigureCaption",
            "TableTitle", "Reference", "VerbatimChar", "Table"):
    s = re.sub(r'<w:style [^>]*w:styleId="%s"[^>]*>.*?</w:style>' % sid, "", s, flags=re.S)
# centered title, as in the draft
s = s.replace('<w:pPr><w:keepNext/><w:spacing w:after="240" w:before="0"/></w:pPr>',
              '<w:pPr><w:keepNext/><w:spacing w:after="240" w:before="0"/><w:jc w:val="center"/></w:pPr>', 1)
# unstyled paragraphs (list items) get a little space after, as in the draft
s = s.replace("<w:pPrDefault/>", '<w:pPrDefault><w:pPr><w:spacing w:after="60" w:before="0"/></w:pPr></w:pPrDefault>', 1)
s = s.replace("</w:styles>", "".join(STYLES) + "</w:styles>")
p.write_text(s, encoding="utf-8")
for h in (tmp / "word").glob("header*.xml"):
    x = h.read_text(encoding="utf-8")
    h.write_text(x.replace("DRAFT · ", ""), encoding="utf-8")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(tmp.rglob("*")):
        if f.is_file():
            z.write(f, f.relative_to(tmp).as_posix())
shutil.rmtree(tmp)
print("wrote", out)
