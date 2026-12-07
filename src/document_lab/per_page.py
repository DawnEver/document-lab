"""A PDF as one markdown file and one image per page: the layout for standards, manuals and data sheets.

A paper reads as sections (`document_lab.paper`); a standard is cited by clause on its page, its tables and figures
in place, so each page is kept whole. ``page-NNN.md`` is the page's text in markdown (`document_lab.markdown`, read
from the PDF's text layer -- a page of a capture needs `document_lab.ocr` first) under a link to ``page-NNN.png``,
the page as it is seen (`document_lab.pdf.read_raster`): a page one image covers is read at that image's own
resolution -- its own samples where the reader holds them as the page shows them -- and any other page is rendered
at :data:`RENDER_DPI`. Every PNG is written by `document_lab.png`.

Each figure, table and equation the page's text and drawn ink locate (`document_lab.regions`, told the picture's
drawings by `document_lab.ink`, less those half the pages repeat: a logo, a running frame) is cut out of that
picture as ``page-NNN-<kind>-<label>.png`` and linked in the markdown after the paragraph holding its caption or
number -- where OCR'd text cannot be trusted (a formula, a table's numbers), the picture beside it can. A table is
written where it stands as a markdown table, its link above it when a region holds it: a ruled one
(`document_lab.tables`) from its rules and the text in its cells -- a scan's rules found in its pixels
(`document_lab.ink.rulings`) and its cells' text from its text layer (its own invisible OCR text, or ours), one set
sideways read in its text's frame -- else one whose text makes rows and columns (:attr:`Region.table`), which stands
for its ruled ones only where it reads more rows and no fewer columns (:func:`_written`). Rows a ruled table holds
that no region holds (a continued table's header bands, told as an untitled table) are its own: it is written for
them, and no region of them is cut (:func:`_unruled`). An untitled drawing's link stands where the drawing does, the
text drawn in it after the link, not in the body (:func:`_placed`).
Asked for ``formulas='latex'``, each equation's LaTeX, read from its crop by `document_lab.formula` (the ``formula``
extra), follows its link as a display block. A region reaching the page's foot is marked as continuing on the next
page. ``INDEX.md`` lists the pages with the clause headings each opens and the regions it holds. A page without text
is written all the same and named in :attr:`Paged.textless` -- never silently dropped; a scan without a text layer
says so in its markdown, and that `document-lab ocr` lays one (:attr:`Paged.unread`).

A document's running heads and feet (`document_lab.layout.running`: a title, a part number, a page number repeated
at a page's edge) are no body text: each page's are listed in its front matter (``header:``, ``footer:``) and left
out of its markdown.

A tagged PDF's tags give its reading order, headings, paragraphs, tables and figures (`document_lab.tags`; the
``tagged`` uses, all on by default -- none infers them all); where its tags and the inference disagree is reported
(`document_lab.agreement`, :attr:`Paged.disagreements`).

The PDF itself goes with them, so the layout stands alone. ``out`` is a directory, or -- ending ``.zip`` -- one
archive holding the same files (written beside as ``<out>.part`` and moved into place when whole): a document is
one file to keep, send or index.
"""

from __future__ import annotations

import json
import math
import re
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

from document_lab import formula, layout, png, tags
from document_lab.agreement import compare
from document_lab.ink import Drawing, drawings, rulings
from document_lab.ir import BBox
from document_lab.markdown import Headings, headings, page_markdowns
from document_lab.markdown import table as markdown_table
from document_lab.pagecheck import audit, odd_shapes
from document_lab.pdf import read_pdf, read_raster
from document_lab.regions import Region, Unnumbered, captions_and_prose, regions
from document_lab.tables import tables

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator
    from pathlib import Path

    from document_lab.ir import Document, Page, Table
    from document_lab.markdown import Placed
    from document_lab.pagecheck import Break, Odd

__all__ = ['RENDER_DPI', 'Paged', 'write_pages']

RENDER_DPI: Final = 150  # a page that is not one image is rendered at this resolution
_FOOT: Final = 1.0  # points from the page's foot within which a region runs on to the next page
_COVER: Final = 1.0  # points an image may fall short of each page edge and still cover the page
#: Ink within this many body sizes of other ink is one drawing (`document_lab.ink`); lines of text sit further apart.
DRAWING_REACH: Final = 0.5
#: A drawing at the same place on at least this share of the pages is the pages' furniture (a header's logo).
FURNITURE_SHARE: Final = 0.5


#: What the markdown of a scan without a text layer says in place of its text.
UNREAD: Final = (
    '*This page is a picture without a text layer, so no text of it reads here: `document-lab ocr` lays one over it.*'
)


@dataclass(frozen=True)
class Paged:
    """What :func:`write_pages` wrote: ``pages`` pages to ``out``.

    ``textless``: the 1-based numbers of the pages without text; ``unread``: those of them one image covers (a scan
    or capture without a text layer: `document-lab ocr` lays one). ``structure``: how the clause headings were found
    -- by the PDF's outline or inferred, and where the two disagree (`document_lab.markdown.Headings`).
    """

    out: Path
    pages: int
    textless: tuple[int, ...]
    unread: tuple[int, ...]
    structure: Headings
    #: Where a tagged PDF's tags and layout's inference disagree, in words (`document_lab.agreement`); empty for an
    #: untagged PDF.
    disagreements: tuple[str, ...] = ()
    #: Where the pages' printed numbers break (`document_lab.pagecheck`): a page lost from, or repeated in, the file.
    numbering: tuple[Break, ...] = ()
    #: The pages whose shape is not the usual one (`document_lab.pagecheck.Odd`): to look at, not a fault.
    odd: tuple[Odd, ...] = ()


def _scanned(page: Page) -> bool:
    """Whether one image covers the page: a scan, a capture."""
    return len(page.figures) == 1 and _covers(page.figures[0].provenance.bbox, BBox(0, 0, page.width, page.height))


def _picture(pdf: Path, page: Page) -> tuple[np.ndarray, float]:
    """The page as seen, RGB rows, and its pixels per point.

    A page one image covers is read at that image's resolution, any other drawn by the own renderer.
    """
    whole = BBox(0, 0, page.width, page.height)
    pixels = read_raster(pdf, page.number, whole, dpi=None if _scanned(page) else RENDER_DPI).pixels
    return pixels, pixels.shape[1] / page.width


def _tables(page: Page, pixels: np.ndarray, scale: float, body: float) -> tuple[Table, ...]:
    """The page's ruled tables; a scan's from the rules in its pixels (`document_lab.ink.rulings`).

    Its captions and prose (`document_lab.regions.captions_and_prose`, ``body`` their size) are no stack's cells.
    """
    told = captions_and_prose(page, body)
    return tables(page, rulings=rulings(pixels, scale) if _scanned(page) else None, told=told)


def _covers(box: BBox | None, page: BBox) -> bool:
    """Whether ``box`` holds the ``page`` within :data:`_COVER` of each edge."""
    return box is not None and (
        box.x0 <= page.x0 + _COVER
        and box.y0 <= page.y0 + _COVER
        and box.x1 >= page.x1 - _COVER
        and box.y1 >= page.y1 - _COVER
    )


def _drawings(pixels: np.ndarray, scale: float, page: Page, body: float) -> list[Drawing]:
    """The drawn ink of the page's picture (`document_lab.ink`), its text left out: what regions tell drawings by.

    Ink within :data:`DRAWING_REACH` ``body`` sizes of other ink is one drawing: a figure's parts sit that close.
    """
    text = [BBox(ln.x0, ln.y0, ln.x1, ln.y1) for ln in layout.lines(page, weighted=False)]
    return drawings(pixels, scale, text, DRAWING_REACH * body)


def _without_furniture(drawn: list[list[Drawing]], body: float) -> list[list[Drawing]]:
    """Each page's drawings less the pages' furniture: a header's logo, a running frame.

    Furniture is a drawing at the same place on :data:`FURNITURE_SHARE` of the pages or more (two at least). The same
    place is every edge within one ``body`` size; only the whole document can tell, so it is judged here.

    The drawings are indexed by the grid cell (side ``body``) their top left corner lies in: a drawing at the same
    place has its corner in one of the nine cells round its own, so each is compared with those cells' drawings, not
    with every drawing of every page.
    """
    cell = body if body > 0 else 1.0

    def at(box: BBox) -> tuple[int, int]:
        return math.floor(box.x0 / cell), math.floor(box.y0 / cell)

    def same(a: BBox, b: BBox) -> bool:
        return all(abs(u - v) <= body for u, v in zip(a, b, strict=True))

    grid: dict[tuple[int, int], list[tuple[int, BBox]]] = {}
    for number, page in enumerate(drawn):
        for d in page:
            grid.setdefault(at(d.box), []).append((number, d.box))
    need = max(2, FURNITURE_SHARE * len(drawn))

    def recurs(d: Drawing) -> bool:
        column, row = at(d.box)
        pages = {
            number
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for number, box in grid.get((column + dx, row + dy), ())
            if same(d.box, box)
        }
        return len(pages) >= need

    return [[d for d in page if not recurs(d)] for page in drawn]


def _cut(pixels: np.ndarray, scale: float, region: Region) -> np.ndarray:
    """``region`` of the page's picture, its pixels as they are."""
    box = region.bbox
    x0, x1 = max(int(box.x0 * scale), 0), min(int(np.ceil(box.x1 * scale)), pixels.shape[1])
    y0, y1 = max(int(box.y0 * scale), 0), min(int(np.ceil(box.y1 * scale)), pixels.shape[0])
    return pixels[y0:y1, x0:x1]


def _file(name: str, region: Region) -> str:
    label = re.sub('(?i)(?:figure|table|equation)', '', region.label).strip('() ')  # the kind is named once
    return f'{name}-{region.kind}-{re.sub(r"[^A-Za-z0-9]+", "-", label).strip("-").lower()}.png'


def _number(label: str) -> str | None:
    """The number of an equation's label: ``3`` of ``(3)``; None for an untitled one."""
    found = re.fullmatch(r'\((.+)\)', label)
    return found.group(1) if found else None


def _linked(text: str, links: list[tuple[str | None, str]]) -> str:
    """``text`` with each ``(label, link)`` after the first paragraph holding the label, else (or None) at its end."""
    blocks = text.rstrip('\n').split('\n\n') if text.strip() else []
    tail: list[str] = []
    for label, link in links:
        at = None if label is None else next((i for i, block in enumerate(blocks) if label in block), None)
        if at is None:
            tail.append(link)
        else:
            blocks.insert(at + 1, link)
    return '\n\n'.join(blocks + tail) + '\n' if blocks or tail else ''


@contextmanager
def _files(out: Path) -> Iterator[Callable[[str, bytes], None]]:
    """A ``put(name, data)`` into ``out``: a directory, or a ``.zip`` archive moved into place only when whole."""
    if out.suffix.lower() != '.zip':
        out.mkdir(parents=True, exist_ok=True)
        yield lambda name, data: (out / name).write_bytes(data)
        return
    out.parent.mkdir(parents=True, exist_ok=True)  # made where it was asked for, as a directory's own name is
    part = out.with_name(out.name + '.part')
    try:
        with zipfile.ZipFile(part, 'w') as archive:

            def put(name: str, data: bytes) -> None:
                stored = name.endswith('.png')  # a PNG is compressed already: deflating it again gains nothing
                archive.writestr(name, data, zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)

            yield put
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    part.replace(out)


def _clauses(markdown: str) -> str:
    """The clause headings a page opens (``##`` and deeper), ``; ``-joined: what the index names it by."""
    return '; '.join(line.lstrip('#').strip() for line in markdown.splitlines() if line.startswith('##'))


def _front_matter(run: layout.Running) -> str:
    """The page's running head and foot as YAML front matter (``header:``, ``footer:``); none without them."""
    named = (('header', run.head), ('footer', run.foot))
    fields = [f'{key}: {json.dumps([ln.text for ln in found], ensure_ascii=False)}' for key, found in named if found]
    return '---\n' + '\n'.join(fields) + '\n---\n\n' if fields else ''


def _link(name: str, page: Page, region: Region, latex: dict[int, str]) -> str:
    """The markdown link to ``region``'s picture, marked when it runs on to the next page.

    An equation's ``latex`` (:func:`_latex`, by the region's id) follows it.
    """
    more = ' (continues on the next page)' if region.bbox.y1 >= page.height - _FOOT else ''
    beside = f'\n\n{latex[id(region)]}' if id(region) in latex else ''
    return f'![{region.alt or region.label}]({_file(name, region)}){more}{beside}'


def _latex(pdf: Path, read: Document, found: list[list[Region]], transcribe: formula.Transcribe) -> dict[int, str]:
    """What stands beside each equation's link (`document_lab.formula.beside`), by the region's id.

    Each is read from the crop written (:func:`_cut` of the page's picture, :func:`_picture`).
    """
    latex = {}
    for page, held in zip(read.pages, found, strict=True):
        if equations := [r for r in held if r.kind == 'equation']:
            pixels, scale = _picture(pdf, page)
            for region in equations:
                latex[id(region)] = formula.beside(transcribe(_cut(pixels, scale, region)), _number(region.label))
    return latex


def _ruled_in(region: Region, ruled: tuple[Table, ...]) -> list[Table]:
    """The ruled tables whose center ``region`` holds."""
    out = []
    for table in ruled:
        box = table.provenance.bbox
        if box is not None and region.bbox.contains((box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2):
            out.append(table)
    return out


def _written(region: Region, inside: list[Table]) -> list[Table]:
    """The tables written for ``region``: the ruled ones it holds (``inside``), or the cells its text reads.

    Its ruled tables' rules part its cells and know its merged ones -- unless its text reads more rows than they do
    and no fewer columns (rows set apart by baseline that no rule parts, a data sheet's ordering table), or it holds
    none; then the cells its text reads (:attr:`Region.table`), if any. Text that runs columns its rules part into one
    reads less, however many rows it makes (an OCR'd table's words, apart by less than a column's gap).
    """
    text = region.table
    rows = sum(len(t.rows) for t in inside)
    columns = max((len(row) for t in inside for row in t.rows), default=0)
    if text is not None and len(text.rows) > rows and max(len(row) for row in text.rows) >= columns:
        return [text]
    return inside


def _unruled(found: list[Region], ruled: tuple[Table, ...]) -> list[Region]:
    """``found`` less each untitled table that stands inside a ruled table it does not hold.

    Rows a ruled table holds that no region holds (a continued table's header bands) are its own: the ruled table is
    written for them, and no region of them is cut.
    """

    def inside(region: Region) -> bool:
        x, y = (region.bbox.x0 + region.bbox.x1) / 2, (region.bbox.y0 + region.bbox.y1) / 2
        return any(t.provenance.bbox is not None and t.provenance.bbox.contains(x, y) for t in ruled)

    return [r for r in found if r.kind != 'table' or r.captioned or _ruled_in(r, ruled) or not inside(r)]


def _placed(
    name: str, page: Page, found: list[Region], ruled: tuple[Table, ...], latex: dict[int, str]
) -> list[Placed]:
    """The tables and regions written where they stand on ``page`` (its text, running lines left out).

    A table region's tables (:func:`_written`: its ruled ones, ``ruled`` from `document_lab.tables`, or the cells its
    text reads) are written as markdown tables, a merged cell once, the first after the region's link, in place of
    their lines; a ruled table no region holds stands alone. A region with no caption to be linked after (an untitled
    drawing) takes its lines with it, the text drawn in it.
    """
    out: list[Placed] = []
    every = layout.lines(page, weighted=True)
    held = set()
    for region in found:
        link = _link(name, page, region, latex)
        inside = _ruled_in(region, ruled)
        held.update(map(id, inside))
        if written := _written(region, inside):
            first, *rest = written
            out.append((first.provenance.bbox, f'{link}\n\n{markdown_table(first.rows, first.cell_bboxes)}'))  # type: ignore[arg-type]
            out += [(t.provenance.bbox, markdown_table(t.rows, t.cell_bboxes)) for t in rest]  # type: ignore[misc]
        elif not region.captioned:
            box = region.bbox
            inside = [
                ln
                for ln in every
                if box.x0 <= (ln.x0 + ln.x1) / 2 <= box.x1 and box.y0 <= (ln.y0 + ln.y1) / 2 <= box.y1
            ]
            text = ' '.join(ln.text for ln in layout.ordered(inside))
            out.append((box, f'{link}\n\n*Text in the {region.kind}:* {text}' if text else link))
    out += [(t.provenance.bbox, markdown_table(t.rows, t.cell_bboxes)) for t in ruled if id(t) not in held]  # type: ignore[misc]
    return out


def write_pages(
    pdf: Path,
    out: Path,
    *,
    outline: bool = True,
    tagged: Collection[str] = tags.DEFAULT_USES,
    formulas: formula.Formulas | None = None,
    formula_model: formula.Model = 'texteller',
    unnumbered: Unnumbered = 'strict',
    include_hidden: bool = False,
    include_in_background_color: bool = False,
) -> Paged:
    """Write ``pdf`` page by page into ``out``: a directory (made if missing), or a ``.zip`` archive.

    Each page's picture is `document_lab.pdf.read_raster`'s. ``outline``: the PDF's stated
    outline names the clause headings when it matches the pages; False keeps to its tags and the rules
    (`document_lab.markdown.headings`). ``tagged``: what a tagged PDF's tags give (`document_lab.tags.USES`; by default
    ``DEFAULT_USES``, all but figures); none infers it all from layout. ``formulas``: ``latex`` writes each equation's
    LaTeX after its link, read by ``formula_model`` (`document_lab.formula`); refused by
    :class:`document_lab.formula.FormulaUnavailable` before anything is written when that model cannot run.
    ``unnumbered``: how displays without a number are found (`document_lab.regions.Unnumbered`). Every
    step reads the page as its default view shows it (`document_lab.ir.Page.shown`): its pictures, ruled tables,
    regions, tags, running heads, headings and markdown, and how the tags agree with layout
    (`document_lab.agreement`); ``include_hidden``: what hidden layers draw is read too,
    ``include_in_background_color``: the text filled in the color under it.
    """
    transcribe = None if formulas is None else formula.transcriber(formulas, model=formula_model)
    read = read_pdf(pdf).shown(include_hidden=include_hidden, include_in_background_color=include_in_background_color)
    face = layout.body_face(read)
    body = face[1]
    width = max(3, len(str(len(read.pages))))
    names = [f'page-{number:0{width}d}' for number in range(1, len(read.pages) + 1)]
    drawn, ruled = [], []
    for page in read.pages:
        pixels, scale = _picture(pdf, page)
        drawn.append(_drawings(pixels, scale, page, body))
        ruled.append(_tables(page, pixels, scale, body))
    drawn = _without_furniture(drawn, body)
    shown = {'include_hidden': include_hidden, 'include_in_background_color': include_in_background_color}
    compared = compare(read, drawn, **shown)
    found = [
        _unruled(
            regions(page, face, drawings, structure=read.structure, tagged=tagged, unnumbered=unnumbered, **shown), held
        )
        for page, drawings, held in zip(read.pages, drawn, ruled, strict=True)
    ]
    furniture = layout.running(read)
    text = layout.without_running(read, furniture)
    latex = {} if transcribe is None else _latex(pdf, read, found, transcribe)
    placed = [_placed(*part, latex) for part in zip(names, text.pages, found, ruled, strict=True)]
    structure = headings(text, outline=outline, tagged=tagged, **shown)
    texts = page_markdowns(text, placed, sections=structure, tagged=tagged, **shown)
    index = [f'# {pdf.stem}', '']
    textless, unread = [], []
    with _files(out) as put:
        if out / pdf.name != pdf:  # the layout stands alone; a PDF already where it goes is not copied onto itself
            put(pdf.name, pdf.read_bytes())
        for number, (name, md, page, held) in enumerate(zip(names, texts, read.pages, found, strict=True), start=1):
            pixels, scale = _picture(pdf, page)
            put(f'{name}.png', png.encode(pixels))
            for region in held:
                put(_file(name, region), png.encode(_cut(pixels, scale, region)))
            written = {id(r) for r in held if r.table is not None or _ruled_in(r, ruled[number - 1])}
            links: list[tuple[str | None, str]] = [
                (r.label, _link(name, page, r, latex)) for r in held if id(r) not in written and r.captioned
            ]
            if not any(s.text.strip() for s in page.spans) and _scanned(page):
                links.append((None, UNREAD))
            head = _front_matter(furniture[number - 1])
            put(f'{name}.md', f'{head}[{pdf.name}, page {number}]({name}.png)\n\n{_linked(md, links)}'.encode())
            if not any(s.text.strip() for s in page.spans):
                textless.append(number)
                if _scanned(page):
                    unread.append(number)
            notes = [part for part in (_clauses(md), ', '.join(r.label for r in held)) if part]
            index.append(f'- [page {number}]({name}.md)' + (f' -- {" | ".join(notes)}' if notes else ''))
        put('INDEX.md', ('\n'.join(index) + '\n').encode())
    disagreements = compared.disagreements if compared is not None else ()
    return Paged(
        out, len(read.pages), tuple(textless), tuple(unread), structure, disagreements, audit(read), odd_shapes(read)
    )
