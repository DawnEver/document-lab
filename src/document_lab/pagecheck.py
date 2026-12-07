"""What a capture can lose without a word: a page (the printed numbers jump), and a page's side (its shape is odd).

A capture by screen is the one place a page can go missing without a word: the viewer was paged on, a frame was
lost, the capture was cut. The numbers the pages print are the witness: each is read from the page's running head
and foot (`document_lab.layout.running`) -- a line that is only a number, or one that begins or ends with it -- so a
number in the body, or one inside the head's own text (``EN 10083-1:2006``), is never read. The front matter's
roman numerals and the body's arabic ones are two runs, each judged alone; a page that prints none (a cover, a
blank page) is passed over.

A run is the one offset ``physical page - printed number`` the pages share. A page that does not share it is a
:class:`Break` only when the next page that prints a number shares another offset with it: one page off alone is a
misread (OCR noise), never a break. A number far below the run's is a text numbered afresh (a BS EN's adopted IEC text
begins again behind the front pages the adoption adds): the run goes on from it, and nothing is said. Only a gap (pages
lost) or the number standing still (a page repeated) is a break. A document that prints no number is not judged.

A page whose shape (height over width) is not the shape most pages have is an :class:`Odd` page. That proves nothing: a
landscape page a viewer fitted whole is odd, and so is one it cut at the side (a viewer that keeps its zoom from page to
page runs a landscape page past the screen's edge, and what lies past it is not in the capture). It names the pages to
look at, and judges none.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from document_lab import layout

if TYPE_CHECKING:
    from document_lab.ir import Document

__all__ = ['SHAPE_TOLERANCE', 'Break', 'Odd', 'audit', 'odd_shapes']

#: How far a page's shape (height over width) may be from the usual one, as a share of it, and still be that shape.
SHAPE_TOLERANCE: Final = 0.05

#: What stands beside a number in a foot without being part of it (``- 12 -``, ``[12]``, ``12.``).
_EDGE: Final = '-.()[]|:' + chr(0x2013) + chr(0x2014)
_ARABIC: Final = re.compile(r'\d{1,3}')
_ROMAN: Final = re.compile(r'x{0,3}(?:ix|iv|v?i{0,3})', re.IGNORECASE)
_VALUES: Final = {'i': 1, 'v': 5, 'x': 10}


@dataclass(frozen=True)
class Break:
    """Where a run of printed numbers breaks: ``page`` (1-based) prints ``read`` where ``expected`` follows its run.

    ``roman``: the break is in the front matter's roman numerals.
    """

    page: int
    expected: int
    read: int
    roman: bool = False

    def words(self) -> str:
        """The break in words, naming its cause and its door."""
        if self.read > self.expected:
            what = (
                f'{self.read - self.expected} page(s) missing before it: it prints {self.read} where '
                f'{self.expected} follows'
            )
        else:
            what = f'it prints {self.read} again: a page repeated'
        return (
            f'page {self.page}: {what}; a capture lost its pages -- take it again '
            '(`document-lab capture-files --overwrite`)'
        )


def _roman(token: str) -> int | None:
    """The value of a roman numeral up to 39 (``iv`` is 4), or None when ``token`` is none."""
    low = token.lower()
    if not low or _ROMAN.fullmatch(low) is None:
        return None
    total = 0
    for here, after in zip(low, [*low[1:], ''], strict=True):
        step = _VALUES[here]
        total += -step if after and _VALUES[after] > step else step
    return total


def _numbers(text: str) -> tuple[list[int], list[int]]:
    """The arabic and the roman numbers ``text`` (a head or foot line) prints as its page number.

    A line of one token is that token; of several, its first and last token only: the number opens or closes it.
    """
    tokens = [t for t in (raw.strip(_EDGE) for raw in text.split()) if t]
    ends = tokens[:1] if len(tokens) == 1 else [tokens[0], tokens[-1]] if tokens else []
    arabic = [int(t) for t in ends if _ARABIC.fullmatch(t)]
    roman = [v for t in ends if (v := _roman(t)) is not None and not _ARABIC.fullmatch(t)]
    return arabic, roman


def _candidates(doc: Document) -> tuple[list[set[int]], list[set[int]]]:
    """Each page's arabic and roman page-number candidates, from its running head and foot."""
    arabic: list[set[int]] = []
    roman: list[set[int]] = []
    for run in layout.running(doc):
        a: set[int] = set()
        r: set[int] = set()
        for line in (*run.head, *run.foot):
            more, romans = _numbers(line.text)
            a.update(more)
            r.update(romans)
        arabic.append(a)
        roman.append(r)
    return arabic, roman


def _breaks(found: list[set[int]], *, roman: bool) -> list[Break]:
    """The breaks in one kind of number: ``found[i]`` is page ``i + 1``'s candidates."""
    printing = [(page, {page - v for v in values}) for page, values in enumerate(found, start=1) if values]
    out: list[Break] = []
    offset: int | None = None
    for at, (page, offsets) in enumerate(printing):
        after = printing[at + 1][1] if at + 1 < len(printing) else None
        if offset is None:
            shared = offsets & after if after is not None else set()
            if shared:
                offset = min(shared)
            continue
        if offset in offsets or after is None or offset in after:
            continue  # on the run, or alone off it (a misread), or the last page and nothing confirms it
        if shared := offsets & after:
            moved = min(shared)
            expected, read = page - offset, page - moved
            if read >= expected - 1:  # a gap, or the number standing still; a number far back is a text numbered afresh
                out.append(Break(page, expected, read, roman=roman))
            offset = moved
    return out


def audit(doc: Document) -> tuple[Break, ...]:
    """The breaks in ``doc``'s printed page numbers, front matter first; none when they run on or are not printed."""
    arabic, roman = _candidates(doc)
    return (*_breaks(roman, roman=True), *_breaks(arabic, roman=False))


@dataclass(frozen=True)
class Odd:
    """A page (1-based) whose ``width`` by ``height`` (points) is not the shape most pages of its document have."""

    page: int
    width: int
    height: int

    def words(self) -> str:
        """The page in words: what it is, and what to look at."""
        return (
            f'page {self.page} is {self.width}x{self.height}, not the shape of most pages: a landscape page the viewer '
            'fitted whole, or one it cut at the side -- look at it'
        )


def odd_shapes(doc: Document) -> tuple[Odd, ...]:
    """The pages of ``doc`` whose shape is not the usual one: the median of the pages' height over width.

    A page is odd when its shape is more than :data:`SHAPE_TOLERANCE` of the usual shape from it; a document of one
    page has no usual shape to differ from.
    """
    shapes = [(p.number, p.width, p.height) for p in doc.pages]
    if len(shapes) < 2:  # noqa: PLR2004 -- one page has nothing to be odd against
        return ()
    ratios = sorted(height / width for _, width, height in shapes)
    usual = ratios[len(ratios) // 2]
    return tuple(
        Odd(number, round(width), round(height))
        for number, width, height in shapes
        if abs(height / width / usual - 1) > SHAPE_TOLERANCE
    )
