"""The one ``document-lab`` command line.

``capture`` and ``capture-merge`` make a PDF of page images from the screen, ``capture-files`` one for each PDF its
viewer shows; ``ocr`` lays a text layer over one;
``pages`` writes any PDF as a markdown file and an image per page (standards, manuals); ``paper`` writes a paper as
sections with its figures; ``fonts`` lists the fonts fetched on first use, ``fonts --fetch`` fetches them ahead.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import TYPE_CHECKING

from lab_commons.log import emit

from document_lab import fonts
from document_lab.capture import cli as capture_cli
from document_lab.formula import MODELS
from document_lab.regions import UNNUMBERED

if TYPE_CHECKING:
    from collections.abc import Sequence

    from document_lab.markdown import Headings
    from document_lab.pagecheck import Break

__all__ = ['main']

_NO_OUTLINE = "infer the section headings even where the PDF's outline names them on its pages"
#: `--include-in-background-color`: the text filled in the color under it is read too (`document_lab.ir`).
_IN_BACKGROUND_COLOR = (
    'read the text filled in the color under it too (white on the white page), which shows nothing; left out by default'
)
#: `--include-hidden`: what a layer turned off in the default view draws is read too (`document_lab.ir`).
_HIDDEN = "read what the PDF's layers turned off in its default view draw too; left out by default"

#: `--unnumbered-equations`: how displays without a number are found (`document_lab.regions.Unnumbered`).
_UNNUMBERED = {
    'choices': UNNUMBERED,
    'default': 'strict',
    'help': 'displays without a number: strict (default: those set apart above, below and across, in no table or '
    'figure, showing a formula beyond one relation sign), '
    'loose (every formula line that is no prose: more found, more taken in error) or off (numbered ones only)',
}


_DEFAULT = 'order,headings,paragraphs,tables'
_TAGS_HELP = (
    f"what a tagged PDF's tags give in place of inference, comma-separated (default {_DEFAULT}; also figures; "
    "'none' infers all)"
)


def _uses(text: str) -> frozenset[str]:
    """``--tags``: the uses named, ``none`` for none; an unknown one is refused by name."""
    from document_lab.tags import checked  # noqa: PLC0415 -- the parser loads no reader

    names = () if text == 'none' else [t.strip() for t in text.split(',') if t.strip()]
    try:
        return checked(names)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='document-lab', description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    capture_cli.add_parser(sub)
    capture_cli.add_merge_parser(sub)
    capture_cli.add_files_parser(sub)
    ocr = sub.add_parser('ocr', help='a text layer over a PDF of page images (Tesseract); the pixels kept exactly')
    ocr.add_argument('pdf', type=Path)
    ocr.add_argument('-o', '--out', type=Path, help='the PDF to write (default: the PDF itself, replaced when whole)')
    ocr.add_argument(
        '--lang',
        default='eng',
        help="Tesseract's languages, '+'-joined (default eng; e.g. chi_sim+eng; jpn_vert, chi_sim_vert for columns)",
    )
    ocr.add_argument(
        '--orientation-confidence',
        type=_off_or_float,
        default=argparse.SUPPRESS,
        help="OSD's confidence at which a page is read turned (default: document_lab.ocr's measured one; 'off': never)",
    )
    ocr.add_argument(
        '--deskew-above',
        type=_off_or_float,
        default=argparse.SUPPRESS,
        help="degrees of skew above which a page is read turned back (default: document_lab.ocr's; 'off': never)",
    )
    pages = sub.add_parser(
        'pages',
        help='a PDF as page-NNN.md and page-NNN.png per page, its regions cut out, and INDEX.md (a folder or a .zip)',
    )
    pages.add_argument('pdf', type=Path)
    pages.add_argument('out', type=Path, help='the directory to write the pages into, or a .zip archive')
    pages.add_argument('--tags', type=_uses, default=_DEFAULT, help=_TAGS_HELP)
    pages.add_argument('--no-outline', action='store_true', help=_NO_OUTLINE)
    _formulas_option(pages)
    pages.add_argument('--unnumbered-equations', **_UNNUMBERED)
    pages.add_argument('--include-hidden', action='store_true', help=_HIDDEN)
    pages.add_argument('--include-in-background-color', action='store_true', help=_IN_BACKGROUND_COLOR)
    paper = sub.add_parser('paper', help='a paper PDF to per-section markdown and cropped figures')
    paper.add_argument('pdf', type=Path)
    paper.add_argument('out', type=Path, help='the directory to write the paper layout into')
    paper.add_argument(
        '--tool',
        choices=('marker', 'ir'),
        help="the converter (default: ir; marker needs the gpu extra and surya's model server, and refuses without)",
    )
    paper.add_argument('--tags', type=_uses, default=_DEFAULT, help=_TAGS_HELP)
    paper.add_argument('--no-outline', action='store_true', help=_NO_OUTLINE)
    _formulas_option(paper)
    paper.add_argument('--unnumbered-equations', **_UNNUMBERED)
    paper.add_argument('--include-hidden', action='store_true', help=_HIDDEN)
    paper.add_argument('--include-in-background-color', action='store_true', help=_IN_BACKGROUND_COLOR)
    fonts_cmd = sub.add_parser(
        'fonts',
        help='the fonts document-lab downloads on first use (renderer fallbacks, the glyph reference) and which the '
        'cache holds; DOCUMENT_LAB_OFFLINE=1 forbids downloading',
    )
    fonts_cmd.add_argument('names', nargs='*', help='the fonts (default: all)')
    fonts_cmd.add_argument(
        '--fetch', action='store_true', help='download each the cache lacks now, for later offline use'
    )
    return parser


def _formulas_option(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        '--formulas',
        choices=('latex',),
        help="write each equation crop's LaTeX beside it, read in-process ('formula' extra; default: the crop alone)",
    )
    command.add_argument(
        '--formula-model',
        choices=tuple(MODELS),
        help='the model --formulas reads with: texteller (the default; Apache-2.0, fastest on a GPU) or codeformula-v2 '
        "(docling's CodeFormulaV2; CDLA-Permissive-2.0 weights)",
    )


def _formulas(args: argparse.Namespace) -> dict[str, str]:
    """The formula keywords of ``write_pages`` / ``ingest`` the command line asked for."""
    asked = {'formulas': args.formulas}
    if args.formula_model is not None:
        asked['formula_model'] = args.formula_model
    return asked


def _refused(error: Exception) -> int:
    emit(f'refused: {error}')
    return 2


def _off_or_float(value: str) -> float | None:
    """A command-line number, or ``off`` for None."""
    return None if value == 'off' else float(value)


def _ocr(args: argparse.Namespace) -> int:
    from document_lab import ocr  # noqa: PLC0415 -- a subcommand loads only what it runs

    out = args.out or args.pdf
    asked = {k: v for k, v in vars(args).items() if k in {'orientation_confidence', 'deskew_above'}}  # those given
    laid = ocr.text_layer(args.pdf, out, args.lang, places=ocr.TesseractPlaces.of(os.environ), **asked)
    emit(f'{out}: text layer on {len(laid.readings)} page(s)')
    for note in filter(None, (reading.note() for reading in laid.readings)):
        emit(f'  {note}')
    return 0


def _pages(args: argparse.Namespace) -> int:
    from document_lab.formula import FormulaUnavailable  # noqa: PLC0415
    from document_lab.pdf import Refused  # noqa: PLC0415
    from document_lab.per_page import write_pages  # noqa: PLC0415

    try:
        done = write_pages(
            args.pdf,
            args.out,
            outline=not args.no_outline,
            unnumbered=args.unnumbered_equations,
            tagged=args.tags,
            include_hidden=args.include_hidden,
            include_in_background_color=args.include_in_background_color,
            **_formulas(args),
        )
    except (FormulaUnavailable, Refused) as refused:
        return _refused(refused)
    emit(f'{done.out}: {done.pages} page(s)')
    _structure(done.structure)
    _disagreements(done.disagreements)
    if len(done.textless) == done.pages:
        emit('no page has text: a capture needs `document-lab ocr` first')
        return 1
    if done.unread:
        emit(f'pictures without a text layer: pages {list(done.unread)}; `document-lab ocr` lays one')
    if blank := [n for n in done.textless if n not in done.unread]:
        emit(f'pages without text (blank, or drawings only): {blank}')
    for shape in done.odd:
        emit(f'page shape: {shape.words()}')
    return _numbering(done.numbering)


def _numbering(breaks: Sequence[Break]) -> int:
    """Say where the printed page numbers break; 1 when they do, else 0."""
    for found in breaks:
        emit(f'page numbers: {found.words()}')
    return 1 if breaks else 0


def _capture_files(args: argparse.Namespace) -> int:
    """``capture-files``, then -- for a capture with a text layer (``--ocr``) -- its printed page numbers checked."""
    status = capture_cli.run_files(args)
    if args.ocr is None:
        return status
    from document_lab.pagecheck import audit, odd_shapes  # noqa: PLC0415 -- the capture alone needs no reader
    from document_lab.pdf import read_pdf  # noqa: PLC0415

    for taken in sorted(args.out.glob('*.pdf')):
        if not taken.name.endswith('.partial.pdf'):
            emit(f'{taken.name}:')
            taken_pdf = read_pdf(taken)
            for shape in odd_shapes(taken_pdf):
                emit(f'page shape: {shape.words()}')
            status = max(status, _numbering(audit(taken_pdf)))
    return status


def _paper(args: argparse.Namespace) -> int:
    from document_lab.formula import FormulaUnavailable  # noqa: PLC0415
    from document_lab.paper.convert import MarkerUnavailable  # noqa: PLC0415
    from document_lab.paper.ingest import ingest  # noqa: PLC0415
    from document_lab.pdf import Refused  # noqa: PLC0415

    try:
        done = ingest(
            args.pdf,
            args.out,
            tool=args.tool,
            outline=not args.no_outline,
            unnumbered=args.unnumbered_equations,
            tagged=args.tags,
            include_hidden=args.include_hidden,
            include_in_background_color=args.include_in_background_color,
            **_formulas(args),
        )
    except (MarkerUnavailable, FormulaUnavailable, Refused) as refused:
        return _refused(refused)
    emit(
        f'{args.out}: {done.sections} sections, {done.figures} figures, {done.tables} tables '
        f'({done.choice.tool}: {done.choice.why}); {len(done.appended)} appended paper(s)'
    )
    if done.structure is not None:
        _structure(done.structure)
    _disagreements(done.disagreements)
    return 0


def _fonts(args: argparse.Namespace) -> int:
    unknown = sorted(set(args.names) - set(fonts.FONTS))
    if unknown:
        return _refused(ValueError(f'no font {", ".join(unknown)}: one of {", ".join(fonts.FONTS)}'))
    failed = 0
    emit(f'cache: {fonts.used().cache}')
    for name in args.names or fonts.FONTS:
        font = fonts.FONTS[name]
        held = fonts.held(name)
        if args.fetch and not held:
            try:
                fonts.fetch(name)
            except fonts.FontUnavailable as refused:
                emit(f'refused: {refused}')
                failed += 1
                continue
            held = True
        emit(f'{name}: {"held" if held else "not held"}, {font.size / 1e6:.2f} MB, {font.license}')
    return 2 if failed else 0


def _disagreements(notes: tuple[str, ...]) -> None:
    """Where a tagged PDF's tags and the inference disagree, each in a line (``--tags`` chooses which is used)."""
    if notes:
        emit(f'the tags and the inference disagree ({len(notes)}; --tags chooses which is used):')
        for note in notes:
            emit(f'  {note}')


#: Disagreements between a stated outline and the inferred headings named one by one before the rest are counted.
_SHOWN_DISAGREEMENTS = 5


def _structure(found: Headings) -> None:
    """Say where the section headings came from and where the PDF's outline and the inferred headings disagree."""
    judged = 'from the PDF tags' if found.source == 'tags' else 'inferred'
    if found.source == 'outline':
        emit(f'sections: from the PDF outline ({found.stated} items)')
    elif found.unlocated:
        emit(f'sections: {judged} -- the PDF outline ({found.stated} items) is not found on its pages')
    elif found.stated:
        emit(f'sections: {judged} -- the PDF outline ({found.stated} items) names none of the headings found')
    else:
        emit(f'sections: {judged} (the PDF states no outline, or it was not asked for)')
    lines = found.disagreements
    for line in lines[:_SHOWN_DISAGREEMENTS]:
        emit(f'  {line}')
    if len(lines) > _SHOWN_DISAGREEMENTS:
        emit(f'  ... and {len(lines) - _SHOWN_DISAGREEMENTS} more')


_RUN = {
    'capture': capture_cli.run,
    'capture-merge': capture_cli.run_merge,
    'capture-files': _capture_files,
    'ocr': _ocr,
    'pages': _pages,
    'paper': _paper,
    'fonts': _fonts,
}


def main(argv: list[str] | None = None) -> int:
    """Parse ``argv`` and run its subcommand; the exit status."""
    fonts.use(fonts.Fonts.of(os.environ))  # where fetched fonts are kept, whether they may be downloaded
    parser = _parser()
    args = parser.parse_args(argv)
    if getattr(args, 'formula_model', None) is not None and args.formulas is None:
        parser.error('--formula-model names the model --formulas reads with: add --formulas latex')
    return _RUN[args.command](args)


if __name__ == '__main__':
    raise SystemExit(main())
