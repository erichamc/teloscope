# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""The manuscript as a Word file on the HHMI preprint template.

manuscript.py calls write() with the text it has just set in manuscript.pdf, so the two files cannot differ in
wording. The text goes into the preprint template (template/preprint_template.docx), so the styles, the
running header, the page numbers and the band of the first page are the template's own.

Word cannot hold a vector PDF. Figures 1-5 are therefore images of their pages at 600 dpi, placed at full size and
centered, so their type is the size it has in manuscript.pdf. The display equations are Word equations: KaTeX
writes MathML for each (it is in the page that Chrome laid out), and the stylesheet that ships with Word turns
MathML into Word's own mathematics.
"""
from datetime import datetime, timezone
import html
import io
from pathlib import Path
import posixpath
import re
import subprocess
import xml.etree.ElementTree as ET
import zipfile

import pypdfium2 as pdfium

import manuscript as ms

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "template" / "preprint_template.docx"
MATHML_TO_WORD = Path("/Applications/Microsoft Word.app/Contents/Resources/mathml2omml.xsl")
DPI = 600
SERIF = "Book Antiqua"
TEAL, GREY, DARK = "038D96", "666666", "333333"
MATH = "http://schemas.openxmlformats.org/officeDocument/2006/math"
LOCAL = re.compile(r"/Users/|/home/|Dropbox|\.invalid|MATHTOKEN")
TOKEN = re.compile(r"<(/?)(b|i|sub|sup|a)\b([^>]*)>")


def x(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ---------------------------------------------------------------------------------------------- runs and paragraphs

def look(font=None, bold=False, italic=False, caps=False, color=None, size=None, underline=False, shift=None):
    """Run properties, in the order the schema asks for."""
    parts = []
    if font:
        parts.append(f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}"/>')
    if bold:
        parts.append("<w:b/><w:bCs/>")
    if italic:
        parts.append("<w:i/><w:iCs/>")
    if caps:
        parts.append("<w:caps/>")
    if color:
        parts.append(f'<w:color w:val="{color}"/>')
    if size:
        parts.append(f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>')
    if underline:
        parts.append('<w:u w:val="single"/>')
    if shift:
        parts.append(f'<w:vertAlign w:val="{shift}"/>')
    return f"<w:rPr>{''.join(parts)}</w:rPr>" if parts else ""


def run(text, **style):
    return f'<w:r>{look(**style)}<w:t xml:space="preserve">{x(text)}</w:t></w:r>'


class Links:
    """Web addresses that the text links to, as relationships of the document."""

    def __init__(self):
        self.web = {}

    def wrap(self, target, runs):
        key = target.rsplit("/", 1)[1] if target.startswith("https://ref.invalid/") else None
        if key and re.fullmatch(r"fig\d|ref\d+", key):         # a figure or a reference of this file
            return f'<w:hyperlink w:anchor="{key}" w:history="1">{runs}</w:hyperlink>'
        if key:                                                 # Extended Data and Supplementary Information are other files
            return runs
        identifier = self.web.setdefault(html.unescape(target), f"rIdWeb{len(self.web) + 1}")
        return f'<w:hyperlink r:id="{identifier}" w:history="1">{runs}</w:hyperlink>'


def inline(text, links, raised=None, **style):
    """Text with the inline markup of the manuscript (bold, italic, sub- and superscript, links)."""
    assert "<" not in TOKEN.sub("", text), f"markup that the Word file does not know: {TOKEN.sub('', text)[:80]}"
    out, inside, target, named, at = [], None, None, False, 0
    on = {"b": 0, "i": 0, "sub": 0, "sup": 0}

    def emit(chunk):
        if not chunk:
            return
        now = dict(style)
        now["bold"] = now.get("bold", False) or bool(on["b"])
        now["italic"] = now.get("italic", False) or bool(on["i"])
        now["underline"] = named                             # a link on words, whose address the page does not show
        if on["sup"] or on["sub"]:
            now["shift"] = "superscript" if on["sup"] else "subscript"
            now.update(raised or {} if on["sup"] else {})
        (out if inside is None else inside).append(run(html.unescape(chunk), **now))

    for match in TOKEN.finditer(text):
        emit(text[at:match.start()])
        at = match.end()
        closing, tag, attributes = match.groups()
        if tag == "a" and not closing:
            target, inside, named = re.search(r'href="([^"]*)"', attributes).group(1), [], 'class="x web"' in attributes
        elif tag == "a":
            out.append(links.wrap(target, "".join(inside)))
            target, inside, named = None, None, False
        else:
            on[tag] += -1 if closing else 1
    emit(text[at:])
    assert inside is None and not any(on.values()), f"markup left open: {text[:80]}"
    return "".join(out)


def paragraph(content="", style=None, keep=False, whole=False, bullet=False, tab=None, before=None, after=None, left=None,
              right=None, hanging=None, align=None, font=None, color=None):
    """A paragraph, with its properties in the order the schema asks for."""
    parts = []
    if style:
        parts.append(f'<w:pStyle w:val="{style}"/>')
    if keep:
        parts.append("<w:keepNext/>")
    if whole:                                                # on one page
        parts.append("<w:keepLines/>")
    if bullet:
        parts.append('<w:numPr><w:ilvl w:val="0"/><w:numId w:val="2"/></w:numPr>')
    if tab:
        parts.append(f'<w:tabs><w:tab w:val="left" w:pos="{tab}"/></w:tabs>')
    spacing = "".join(f' w:{name}="{value}"' for name, value in (("before", before), ("after", after)) if value is not None)
    if spacing:
        parts.append(f"<w:spacing{spacing}/>")
    indent = "".join(f' w:{name}="{value}"' for name, value in (("left", left), ("right", right), ("hanging", hanging))
                     if value is not None)
    if indent:
        parts.append(f"<w:ind{indent}/>")
    if align:
        parts.append(f'<w:jc w:val="{align}"/>')
    mark = look(font=font, color=color)
    if mark:
        parts.append(mark)
    return f"<w:p><w:pPr>{''.join(parts)}</w:pPr>{content}</w:p>"


def body_text(text, links, **options):
    """A paragraph of the text, as the template sets it: Book Antiqua, justified, 6 pt after."""
    return paragraph(inline(text, links, font=SERIF), after=120, align="both", font=SERIF, **options)


# ---------------------------------------------------------------------------------------------- mathematics

def equations(dom):
    """The display equations of the laid-out page as Word mathematics, in the order of the text."""
    assert MATHML_TO_WORD.exists(), f"the stylesheet that turns MathML into Word mathematics is not at {MATHML_TO_WORD}"
    ET.register_namespace("m", MATH)
    name = lambda tag: f"{{{MATH}}}{tag}"  # noqa: E731
    out = []
    for math in re.findall(r'<div class="display" data-tex="[^"]*"[^>]*>.*?(<math .*?</math>)', dom, flags=re.S):
        math = re.sub(r"<annotation .*?</annotation>|</?semantics>", "", math, flags=re.S).replace("&nbsp;", "&#160;")
        done = subprocess.run(["/usr/bin/xsltproc", str(MATHML_TO_WORD), "-"], input=math, capture_output=True, text=True)
        assert done.returncode == 0 and not done.stderr, f"an equation was not converted: {done.stderr[:200]}"
        root = ET.fromstring(done.stdout)
        assert root.tag == name("oMathPara"), root.tag
        for holder in root.iter():
            for child in list(holder):
                # The stylesheet writes "function application" as a run of its own, which Word can show as a box.
                if child.tag == name("r") and "".join(child.itertext()) == "\u2061":
                    holder.remove(child)
                # It also writes a script level that the format has no element for (only m:argSz is allowed).
                if child.tag == name("argPr") and child.find(name("argSz")) is None:
                    holder.remove(child)
        for fence in root.iter(name("d")):
            # It also reads a + or a minus between brackets as a separator of the bracket. Set it as an operator.
            properties = fence.find(name("dPr"))
            separator = properties.find(name("sepChr")) if properties is not None else None
            cells = fence.findall(name("e"))
            if separator is not None and separator.get(name("val")) not in ("", ",", ";") and len(cells) > 1:
                for cell in cells[1:]:
                    sign = ET.SubElement(cells[0], name("r"))
                    ET.SubElement(sign, name("t")).text = separator.get(name("val"))
                    cells[0].extend(list(cell))
                    fence.remove(cell)
                properties.remove(separator)
            if properties is not None and properties.find(name("begChr")) is not None \
                    and properties.find(name("begChr")).get(name("val")) == "{":
                for column in fence.iter(name("mcJc")):                    # the rows of a case are set from the left
                    column.set(name("val"), "left")
        centered = ET.Element(name("oMathParaPr"))
        ET.SubElement(centered, name("jc")).set(name("val"), "center")
        root.insert(0, centered)
        text = ET.tostring(root, encoding="unicode")
        assert set(re.findall(r"<(\w+):", text)) == {"m"}, "an equation holds elements that are not mathematics"
        out.append(re.sub(r' xmlns:m="[^"]+"', "", text))                  # the document declares the prefix
    return out


# ---------------------------------------------------------------------------------------------- figures

def figure_image(path):
    """A main figure as a PNG of its whole page, with its size in points."""
    page = pdfium.PdfDocument(str(path))[0]
    width, height = page.get_size()
    image = page.render(scale=DPI / 72).to_pil().convert("RGB")
    data = io.BytesIO()
    image.save(data, "PNG", dpi=(DPI, DPI))
    return data.getvalue(), width, height


def picture(n, identifier, width, height):
    """An inline picture at the size of the figure page."""
    cx, cy = round(width * 12700), round(height * 12700)
    drawing = "http://schemas.openxmlformats.org/drawingml/2006/main"
    return (f'<w:r><w:rPr><w:noProof/></w:rPr><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
            f'<wp:docPr id="{100 + n}" name="Figure {n}" descr="Figure {n}"/>'
            f'<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="{drawing}" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            f'<a:graphic xmlns:a="{drawing}"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr>'
            f'<pic:cNvPr id="{100 + n}" name="figure{n}.png"/><pic:cNvPicPr><a:picLocks noChangeAspect="1"/></pic:cNvPicPr>'
            f'</pic:nvPicPr><pic:blipFill><a:blip r:embed="{identifier}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
            f'</wp:inline></w:drawing></w:r>')


def figure(n, legend, size, links):
    """A figure centered on the text column, which it may overhang, and its legend as the template sets one."""
    width, height = size
    overhang = round(min(0.0, (ms.COLUMN - width) / 2) * 20) or None
    tall = ms.legend_below(height, legend) is None           # the legend then starts the next page, as in the PDF
    full = height + 18 > ms.BODY_H                           # the figure fills its page
    title, text = legend
    size = round(2 * ms.LEGEND_SIZE)                         # in half points
    caption = (f'<w:bookmarkStart w:id="{n}" w:name="fig{n}"/><w:bookmarkEnd w:id="{n}"/>'
               + run(f"Figure {n}.", bold=True, color=TEAL, size=size) + run(" ", size=size)
               + inline(f"| {title}", links, bold=True, size=size) + run(" ", color=DARK, size=size)
               + inline(ms.prepare(text), links, color=DARK, size=size))
    return (paragraph(picture(n, f"rIdFigure{n}", width, height), keep=not tall, before=0 if full else 360, after=120,
                      left=overhang, right=overhang, align="center")
            + paragraph(caption, after=240, whole=True))


# ---------------------------------------------------------------------------------------------- the document

def body(main, flow, chosen, legends, sizes, formulas, links):
    """The paragraphs of the manuscript, in the order of manuscript.pdf."""
    after = {index: n for n, index in chosen.items()}
    small = {"size": 16}
    out = [paragraph(inline(main["title"], links), style="Title"),
           paragraph(inline(main["authors"], links, raised=small), after=120)]
    out += [paragraph(inline(text, links, raised={"size": 14}, color=GREY, size=16), before=80)
            for text in main["affiliations"] + main["notes"]]
    if main["correspondence"]:
        out.append(paragraph(inline(main["correspondence"], links, color=DARK, size=18), before=60, after=200))
    count = 0
    for index, (kind, text) in enumerate(flow):
        if index == 0:
            assert kind == "raw" and 'class="front"' in text, "the manuscript does not start with its front matter"
        elif kind == "h1":
            out.append(paragraph(run(text, caps=True, color=TEAL), style="Heading1", keep=True, color=TEAL))
        elif kind in ("h2", "h3"):
            spacing = {"before": 180, "after": 80} if kind == "h3" else {}
            out.append(paragraph(inline(text, links), style=f"Heading{kind[1]}", keep=True, **spacing))
        elif kind == "abstract":
            out += [paragraph(inline(text, links, color=DARK, size=18)), paragraph(before=200)]
        elif kind == "p":
            out.append(body_text(text, links, keep=ms.introduces(flow, index) and index not in after))
        elif kind == "ref":
            number, entry = re.fullmatch(r'<span class="k">(\d+\.)</span>(.*)', text, re.S).groups()
            place = f'<w:bookmarkStart w:id="{1000 + int(number[:-1])}" w:name="ref{number[:-1]}"/><w:bookmarkEnd w:id="{1000 + int(number[:-1])}"/>'
            out.append(paragraph(place + run(number, font=SERIF) + f"<w:r>{look(font=SERIF)}<w:tab/></w:r>" + inline(entry, links, font=SERIF),
                                 tab=420, after=60, left=420, hanging=420, font=SERIF, keep=number in ("1.", "2.")))
        elif text.startswith("<ul>"):
            items = re.findall(r"<li>(.*?)</li>", text, flags=re.S)
            assert "".join(f"<li>{item}</li>" for item in items) == text[4:-5], "a list was not understood"
            out += [paragraph(inline(item, links, font=SERIF), style="ListParagraph", bullet=True, after=60, align="both",
                              font=SERIF) for item in items]
        elif 'class="display"' in text:
            out.append(paragraph(formulas[count], before=60, after=180))
            count += 1
        else:
            raise AssertionError(f"a part of the manuscript that the Word file does not set: {text[:80]}")
        if index in after:
            n = after[index]
            out.append(figure(n, legends[n], sizes[n], links))
    assert count == len(formulas), f"{len(formulas)} equations were converted and {count} were placed"
    return "".join(out)


def shown(document, flow):
    """The Word file as the plain page that manuscript.transferred() reads, and its paragraphs as text."""
    content = document[document.index("<w:body>"):]
    sources = iter(text for kind, text in flow if kind == "raw" and 'class="display"' in text)
    page, texts = [], []
    for block in re.findall(r"<w:p>.*?</w:p>", content, flags=re.S):
        if "<m:oMathPara>" in block:
            page.append(next(sources))                        # an equation is checked by its count and its symbols
            continue
        pieces = re.findall(r"<w:t[^>]*>([^<]*)</w:t>|(<w:tab/>)", block)
        text = "".join(" " if tab else html.unescape(piece) for piece, tab in pieces)
        texts.append(text)
        page.append(f"<p>{html.escape(text)}</p>")
    return "</head>" + "".join(page), texts


def write(kit, main, meth, flow, chosen, legends, dom, sections, used):
    """Write manuscript.docx and return the entry of the build report."""
    with zipfile.ZipFile(TEMPLATE) as archive:
        parts = {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}
    document = parts["word/document.xml"].decode()
    start = document.index("<w:body>") + len("<w:body>")
    section = document[document.rindex("<w:sectPr"):document.rindex("</w:body>")]      # the manuscript's own section
    assert "<w:titlePg/>" in section and "headerReference" in section, "the template's last section is not the manuscript's"

    links = Links()
    images = {n: figure_image(path) for n, path in ms.MAIN_FIGURES.items()}
    sizes = {n: (width, height) for n, (data, width, height) in images.items()}
    assert max(width for width, height in sizes.values()) <= ms.FIGURE_WIDTH + 0.01, f"a main figure is too wide: {sizes}"
    formulas = equations(dom)
    text = body(main, flow, chosen, legends, sizes, formulas, links)
    document = document[:start] + text + section + "</w:body></w:document>"
    parts["word/document.xml"] = document.encode()

    path = "word/_rels/document.xml.rels"
    relations = parts[path].decode()
    added = [f'<Relationship Id="rIdFigure{n}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
             f'Target="media/figure{n}.png"/>' for n in images]
    added += [f'<Relationship Id="{identifier}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" '
              f'Target="{html.escape(address, quote=True)}" TargetMode="External"/>' for address, identifier in links.web.items()]
    parts[path] = relations.replace("</Relationships>", "".join(added) + "</Relationships>").encode()
    for n, (data, width, height) in images.items():
        parts[f"word/media/figure{n}.png"] = data

    # The running header, the document properties, and pictures that Word must not downsample when it saves.
    title = ms.squeeze(ms.plain(main["title"]))
    authors = ms.squeeze(ms.plain(re.sub(r"<sup>.*?</sup>", "", main["authors"])))
    header = parts["word/header1.xml"].decode()
    assert header.count('<w:t xml:space="preserve">Short </w:t>') == 1 and header.count("<w:t>Title</w:t>") == 1, \
        "the running header of the template is not as expected"
    header = header.replace('<w:t xml:space="preserve">Short </w:t>', f"<w:t>{x(html.unescape(title))}</w:t>").replace("<w:t>Title</w:t>", "<w:t></w:t>")
    parts["word/header1.xml"] = header.encode()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    core = parts["docProps/core.xml"].decode()
    for pattern, value in ((r"<dc:title>[^<]*</dc:title>", f"<dc:title>{x(html.unescape(title))}</dc:title>"),
                           (r"<dc:creator>[^<]*</dc:creator>", f"<dc:creator>{x(html.unescape(authors))}</dc:creator>"),
                           (r"<cp:lastModifiedBy>[^<]*</cp:lastModifiedBy>", "<cp:lastModifiedBy></cp:lastModifiedBy>"),
                           (r"(<dcterms:created[^>]*>)[^<]*", rf"\g<1>{stamp}"), (r"(<dcterms:modified[^>]*>)[^<]*", rf"\g<1>{stamp}")):
        core, found = re.subn(pattern, value, core)
        assert found == 1, f"the document properties of the template are not as expected: {pattern}"
    parts["docProps/core.xml"] = core.encode()
    settings = parts["word/settings.xml"].decode()
    assert settings.count("<w:shapeDefaults>") == 1 and "doNotAutoCompressPictures" not in settings
    parts["word/settings.xml"] = settings.replace("<w:shapeDefaults>", "<w:doNotAutoCompressPictures/><w:shapeDefaults>").encode()

    target = kit.OUT / "manuscript.docx"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(parts, key=lambda name: (name != "[Content_Types].xml", name)):
            archive.writestr(name, parts[name])

    # Checks, on the file as written.
    problems = []
    with zipfile.ZipFile(target) as archive:
        written = {name: archive.read(name) for name in archive.namelist()}
    for name, data in written.items():
        if name.endswith((".xml", ".rels")):
            try:
                ET.fromstring(data)
            except ET.ParseError as error:
                problems.append(f"{name} is not well-formed XML: {error}")
    built = written["word/document.xml"].decode()
    relations = written[path].decode()
    for identifier in set(re.findall(r'r:(?:id|embed)="([^"]+)"', built)):
        if f'Id="{identifier}"' not in relations:
            problems.append(f"the document names a relationship that the file does not hold: {identifier}")
    for relation in re.findall(r"<Relationship [^>]*/>", relations):
        name = re.search(r'Target="([^"]+)"', relation).group(1)
        if "TargetMode" not in relation and posixpath.normpath(f"word/{name}") not in written:
            problems.append(f"a relationship points at a part that the file does not hold: {name}")
    for name in sorted(set(re.findall(r'w:anchor="([^"]+)"', built))):
        if built.count(f'w:name="{name}"') != 1:
            problems.append(f"a link points at a bookmark that the file does not hold once: {name}")
    page, texts = shown(built, flow)
    problems += ms.transferred(sections, used, page, main["empty"], meth["table_parts"])
    wanted = [ms.squeeze(ms.plain(text)) for kind, text in flow if kind in ("p", "abstract")]
    held = {ms.squeeze(text) for text in texts}
    problems += [f"a paragraph is not in the Word file as it is in the PDF: {text[:70]}" for text in wanted if text not in held]
    for n in images:
        if built.count(f'r:embed="rIdFigure{n}"') != 1 or built.count(f'w:name="fig{n}"') != 1:
            problems.append(f"Figure {n} is not placed once with its legend")
    if built.count("<m:oMathPara>") != len(formulas) or any("<m:t>" not in formula for formula in formulas):
        problems.append("an equation is missing or empty")
    everything = " ".join(data.decode(errors="ignore") for name, data in written.items() if name.endswith((".xml", ".rels")))
    if found := sorted(set(LOCAL.findall(everything))):
        problems.append(f"local paths or build marks: {found[:6]}")
    megabytes = round(target.stat().st_size / 1e6, 2)
    return {"file": target.name, "megabytes": megabytes, "paragraphs": len(texts), "equations": len(formulas),
            "figures": len(images), "figure_dpi": DPI, "figure_points": {n: [round(v, 1) for v in size] for n, size in sizes.items()},
            "web_links": len(links.web), "figure_links": built.count('w:anchor="fig'), "reference_links": built.count('w:anchor="ref'), "template": TEMPLATE.name,
            "problems": problems,
            "notes": [f"Figures 1–{max(images)} are {DPI} dpi images at full size, because Word cannot hold vector PDF",
                      f"{len(formulas)} display equations are Word equations and can be edited in Word"]}
