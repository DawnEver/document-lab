"""``document-lab capture``: its arguments and its run. Only the run loads the desktop and numpy."""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from lab_commons.log import emit

from document_lab.capture.export import SCREEN_DPI
from document_lab.capture.join import JOIN_TOLERANCE
from document_lab.capture.screen import Region, Window
from document_lab.capture.session import Pace, Settling
from document_lab.capture.stitch import Match

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np

    from document_lab.capture.desktop import Hud, Panel
    from document_lab.capture.export import PdfWriter
    from document_lab.capture.pages import Rhythm
    from document_lab.capture.session import Capture, Lost
    from document_lab.capture.stitch import Stitcher

__all__ = ['add_files_parser', 'add_merge_parser', 'add_parser', 'run', 'run_files', 'run_merge']


def memory() -> Path:
    """Where the last area confirmed is kept: this user's, on this machine (the environment is read here, the entry).

    Each OS's place for a program's own state: ``%LOCALAPPDATA%`` on Windows, ``~/Library/Application Support`` on
    macOS, ``$XDG_STATE_HOME`` (``~/.local/state``) elsewhere.
    """
    if sys.platform == 'win32':
        base = Path(os.environ['LOCALAPPDATA'])
    elif sys.platform == 'darwin':
        base = Path.home() / 'Library' / 'Application Support'
    else:
        base = Path(os.environ.get('XDG_STATE_HOME') or Path.home() / '.local' / 'state')
    return base / 'document-lab' / 'capture-area.json'


def _rect(text: str) -> tuple[int, int, int, int]:
    left, top, width, height = (int(v) for v in text.split(','))
    return left, top, width, height


def _page_height(text: str) -> int | str:
    return 'auto' if text == 'auto' else int(text)


def add_parser(sub: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """Add the ``capture`` subcommand to ``sub`` and return its parser."""
    capture = sub.add_parser(
        'capture',
        help='a window or screen region, scrolled to its end and stitched, to a PDF (Windows, macOS, Linux X11)',
        description='With no target, mark one on the screen: click a window or drag a rectangle, then Enter or '
        'Confirm; the desktop stays usable until Start on the panel beside the area begins. '
        'Finish on the panel beside the area ends it and keeps what was captured.',
    )
    capture.add_argument(
        'out',
        type=Path,
        nargs='?',
        help='the PDF to write (default: the --resume PDF, else capture-<date>-<time>.pdf here)',
    )
    capture.add_argument(
        '--resume',
        type=Path,
        metavar='PDF',
        help='go on from the end of this earlier capture: bring the view to anywhere overlapping where it ended, '
        'then Start; the two are joined where they overlap (as capture-merge does)',
    )
    target = capture.add_mutually_exclusive_group()  # none: mark it on the screen (a click or a drag), then confirm
    target.add_argument('--window', metavar='TITLE', help='the one window whose title contains TITLE')
    target.add_argument('--handle', type=lambda v: int(v, 0), help='the window with this handle (see --list)')
    target.add_argument(
        '--rect', type=_rect, metavar='L,T,W,H', help='a screen rectangle (physical pixels; points on macOS)'
    )
    target.add_argument('--list', action='store_true', help='print the capturable windows and exit')
    capture.add_argument(
        '--now',
        action='store_true',
        help='start at once on the area --window, --handle or --rect names, without waiting for Start on the panel '
        '(a script, a test: nobody is there to click); a start --resume refuses ends the run with its reason',
    )
    scroll = capture.add_argument_group(
        'scrolling', 'By default you scroll (wheel, scrollbar, keys) at your own pace and it follows; Finish ends it.'
    )
    scroll.add_argument('--no-scroll', action='store_true', help='one frame: what the target shows now')
    scroll.add_argument('--auto', action='store_true', help='it scrolls for you, to the end of the view')
    scroll.add_argument('--method', choices=('wheel', 'message', 'keys'), default='wheel', help='how --auto scrolls')
    scroll.add_argument(
        '--notches', type=int, default=Pace.first, help='--auto: wheel notches (or Down presses) of the first step'
    )
    scroll.add_argument(
        '--stride',
        type=float,
        default=Pace.stride,
        help='--auto: the share of the view each step scrolls, its notches measured and grown to it (0: --notches '
        'every step; nearer 1 is faster, and riskier where a notch varies)',
    )
    scroll.add_argument(
        '--stride-max',
        type=float,
        default=Pace.most,
        help='--auto: the share of the view a step grows to while steps keep placing; dropped back to --stride when '
        'one loses the view (at or below --stride: a fixed --stride)',
    )
    scroll.add_argument(
        '--streak',
        type=int,
        default=Pace.streak,
        help='--auto: steps placed in a row before the step grows and the settle gap shrinks (0: never)',
    )
    scroll.add_argument(
        '--stop-when-lost',
        action='store_true',
        help='--auto: end the capture when a view is lost beyond recovery (default: turn red, wait for you to scroll '
        'back over what was captured, then scroll on; only Finish ends it)',
    )
    scroll.add_argument('--delay', type=float, default=1.0, help='--auto: seconds to wait before the first frame')
    scroll.add_argument(
        '--settle',
        type=float,
        default=Settling.interval,
        help='--auto: the least seconds between the two equal grabs that make a view settled; doubled, up to '
        '--settle-max, each time a view taken for settled was still rendering',
    )
    scroll.add_argument(
        '--settle-max',
        type=float,
        default=Settling.max_interval,
        help='--auto: the most seconds --settle grows to for a slow renderer',
    )
    scroll.add_argument(
        '--every', type=float, default=0.0, help='seconds between grabs while you scroll (0: as fast as it can match)'
    )
    scroll.add_argument('--max-frames', type=int, help='stop after this many frames (default: no cap)')
    scroll.add_argument(
        '--keep-lost',
        type=Path,
        metavar='DIR',
        help='save each view it could not place (and the last one it did) here, with the reason: for a report',
    )
    scroll.add_argument(
        '--end-wait',
        type=float,
        default=0.8,
        help='seconds a view that stopped moving gets to move again before it is the end (a feed loading more)',
    )
    scroll.add_argument('--max-height', type=int, help='stop once the image is this many pixels tall')
    match = capture.add_argument_group('stitching')
    match.add_argument(
        '--drop-overlays',
        action='store_true',
        help='paint out what stays put while the page scrolls (floating buttons, sticky bars) from where it recurs',
    )
    match.add_argument('--ignore-top', type=int, default=0, help='rows at the top never matched (changing chrome)')
    match.add_argument('--ignore-bottom', type=int, default=0, help='rows at the bottom never matched')
    match.add_argument('--min-overlap', type=int, help='fewest rows two frames must share (default: 1/4 view)')
    match.add_argument(
        '--tolerance',
        type=float,
        default=Match.tolerance,
        help=f'mean grey levels the shared rows may differ by (default {Match.tolerance:g}; 0: exact)',
    )
    match.add_argument(
        '--join-tolerance',
        type=float,
        default=JOIN_TOLERANCE,
        help=f'--resume: as --tolerance, where this capture meets the earlier one (default {JOIN_TOLERANCE:g}: the '
        'document reopened renders the same text a little differently)',
    )
    match.add_argument(
        '--width-tolerance',
        type=int,
        default=64,
        help='--resume: pixels the area may differ in width from the earlier capture; within them its right edge '
        'moves to match (default 64; 0: refuse any difference)',
    )
    match.add_argument(
        '--outliers',
        type=float,
        default=0.05,
        help='share of cells that may disagree at the true scroll (a scrollbar thumb, a caret); 0: none',
    )
    pdf = capture.add_argument_group('pdf')
    pdf.add_argument(
        '--page-height',
        type=_page_height,
        help="pixels per page (default: A4-shaped; 0: one page, held whole; 'auto': cut on the reader's page "
        'separators, A4-shaped if it finds none)',
    )
    pdf.add_argument('--dpi', type=float, default=96)
    pdf.add_argument(
        '--ocr',
        nargs='?',
        const='eng',
        metavar='LANGS',
        help="add a searchable text layer in Tesseract's LANGS (default eng; e.g. chi_sim+eng, jpn_vert for columns)",
    )
    pdf.add_argument('--png', type=Path, help='also write the stitched image here')
    pdf.add_argument('--open', action='store_true', help='open the PDF once it is written')
    pdf.add_argument(
        '--overwrite', action='store_true', help='replace an existing PDF or PNG (default: refuse, before anything)'
    )
    return capture


def add_merge_parser(sub: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """Add the ``capture-merge`` subcommand to ``sub`` and return its parser."""
    merge = sub.add_parser(
        'capture-merge',
        help='captures of one document, in order, joined where each overlaps the one before',
        description='Each capture goes on from where its start is found in the end of the one before; the rows both '
        'show are kept once. Captures that share nothing, or of different widths, are refused.',
    )
    merge.add_argument('pdfs', type=Path, nargs='+', metavar='PDF', help='two or more captures, top to bottom')
    merge.add_argument('-o', '--out', type=Path, required=True, help='the joined PDF to write')
    merge.add_argument('--min-overlap', type=int, help='fewest rows two captures must share (default: 1/6 of 1000)')
    merge.add_argument(
        '--tolerance',
        type=float,
        default=JOIN_TOLERANCE,
        help=f'mean grey levels the shared rows may differ by (default {JOIN_TOLERANCE:g}: two captures are two '
        'renderings of the same text)',
    )
    merge.add_argument('--outliers', type=float, default=Match.outliers, help='as for capture')
    merge.add_argument('--overwrite', action='store_true', help='replace an existing output')
    return merge


def page_list(text: str) -> tuple[int, ...]:
    """``--pages``: comma-separated pages and ``a-b`` ranges as the pages they name, in order, each once."""
    pages: list[int] = []
    for part in (p.strip() for p in text.split(',')):
        low, dash, high = part.partition('-')
        if not low.isdecimal() or (dash and not high.isdecimal()):
            msg = f'{part!r} names no page: pages are numbers and ranges like 5-9'
            raise argparse.ArgumentTypeError(msg)
        first, last = int(low), int(high) if dash else int(low)
        if first < 1 or last < first:
            msg = f'{part!r} is no page or range of pages (they count from 1, upward)'
            raise argparse.ArgumentTypeError(msg)
        pages.extend(n for n in range(first, last + 1) if n not in pages)
    return tuple(pages)


def add_files_parser(sub: argparse._SubParsersAction) -> argparse.ArgumentParser:
    """Add the ``capture-files`` subcommand to ``sub`` and return its parser."""
    files = sub.add_parser(
        'capture-files',
        help='each PDF opened in its viewer (Acrobat) and captured whole, one PDF each (Windows alone)',
        description='Each PDF is opened in the viewer, its window maximized and shown full screen (one page at a '
        'time); each page is taken as it shows, paged on to the last, one PDF page each; the window is closed.',
    )
    files.add_argument('sources', type=Path, nargs='+', metavar='SOURCE', help='PDFs, directories of PDFs, or lists')
    files.add_argument('-o', '--out', type=Path, required=True, help='the directory the captures go to, one each')
    files.add_argument(
        '--area',
        default='mark',
        help="what is taken of each page: 'mark' (default) -- you mark it once, on the first PDF, from the area "
        "last confirmed, and every page after uses it; 'view' -- the part each page fills of the viewer's page view, "
        'found page by page; or L,T,W,H in physical pixels',
    )
    files.add_argument('--viewer', type=Path, help='the viewer program (default: Adobe Acrobat where installed)')
    files.add_argument(
        '--monitor',
        type=int,
        default=0,
        help='the monitor the viewer is maximized on: 0 the primary (default), then left to right; a portrait one '
        'shows a page taller and sharper',
    )
    files.add_argument('--open-wait', type=float, default=60.0, help='seconds the window of a PDF may take to appear')
    files.add_argument('--overwrite', action='store_true', help='capture again a PDF whose capture exists')
    files.add_argument(
        '--tries',
        type=int,
        default=2,
        metavar='N',
        help='times a PDF is taken when the viewer fails it part way (its window closed, the viewer crashed): '
        'the pages of a failed take are dropped and the document is opened again (default 2)',
    )
    files.add_argument(
        '--panel',
        action='store_true',
        help='a small always-on-top panel beside the viewer while the run goes on: Pause / Resume and Stop, and the '
        'page in hand (needs tkinter; --stop-file works without it)',
    )
    files.add_argument(
        '--stop-file',
        type=Path,
        metavar='PATH',
        help='the run stops when a file appears here: the page in hand is finished, its pages kept as '
        '<name>.partial.pdf, and the PDFs after it are left for the next run -- the safe word of a long run',
    )
    files.add_argument(
        '--pages',
        type=page_list,
        metavar='PAGES',
        help='take just these pages, each gone to directly, e.g. 103,107,290-295: to retake what a run lost (the PDF '
        'written holds them in the order given, not the whole document)',
    )
    files.add_argument('--dpi', type=float, default=SCREEN_DPI, help='pixels per inch the pages are laid out at')
    files.add_argument(
        '--ocr',
        nargs='?',
        const='eng',
        metavar='LANGS',
        help="add a searchable text layer over each capture in Tesseract's LANGS (default eng; e.g. chi_sim+eng)",
    )
    return files


def _report_files(pdfs: list[Path], failed: list[str], out: Path, panel: Panel | None) -> int:
    """Close the panel, say how the run went, and give its exit status."""
    if panel is not None:
        panel.close()
    emit(f'{len(pdfs) - len(failed)} of {len(pdfs)} PDF(s) captured to {out}')
    for line in failed:
        emit(f'  FAILED {line}')
    return 1 if failed else 0


def _panel(args: argparse.Namespace, shown: list[Region]) -> Panel | None:
    """The Pause/Stop panel, on a monitor the viewer is not on (None when the run asks for no panel)."""
    if not args.panel:
        return None
    from document_lab.capture import desktop  # noqa: PLC0415 -- only a run with a panel opens one

    others = [monitor for number, monitor in enumerate(shown) if number != args.monitor] or shown
    return desktop.Panel(others[0])


def _gate(panel: Panel | None, stop_file: Path | None) -> Callable[[str], None]:
    """Between pages: say what is in hand, hold while the panel is paused, and end the run when told to."""
    from document_lab.capture.files import Stopped  # noqa: PLC0415 -- only the gate raises it

    def gate(what: str) -> None:
        if panel is not None:
            panel.say(what)
        while panel is not None and panel.paused and not panel.stopped:
            time.sleep(0.1)
            panel.pump()
        if (stop_file is not None and stop_file.exists()) or (panel is not None and panel.stopped):
            raise Stopped

    return gate


def _attempt(
    files: object,
    desktop: object,
    args: argparse.Namespace,
    viewer: object,
    pdf: Path,
    *,
    out: Path,
    gate: object,
    park: object,
    monitor: object,
    marked: object,
) -> tuple[int, object]:
    """Open ``pdf``, take its pages and shut it: (pages, the area marked), or the failure raised."""
    from document_lab.capture import win32  # noqa: PLC0415 -- capture-files runs on Windows alone

    window = files.open_in(viewer, pdf, args.open_wait, monitor)
    try:
        if args.area == 'mark' and marked is None:
            emit('mark the page to capture (it opens on the area last confirmed), then Enter or Confirm')
            shown = win32.view(window, viewer.view)
            chosen = desktop.select(memory(), desktop.recall(desktop.virtual_screen(), memory()) or shown)
            marked = desktop.area(chosen)
        shapes = files.page_shapes(pdf)
        taken = files.page_through(
            window, viewer, out, area=marked, shapes=shapes, dpi=args.dpi, gate=gate, park=park, only=args.pages
        )
        if args.ocr is not None:
            from document_lab.ocr import TesseractPlaces, text_layer  # noqa: PLC0415

            laid = text_layer(out, out, args.ocr, places=TesseractPlaces.of(os.environ))
            emit(f'  text layer on {len(laid.readings)} page(s)')
            for note in filter(None, (reading.note() for reading in laid.readings)):
                emit(f'    {note}')
        return taken, marked
    finally:
        with contextlib.suppress(OSError):
            files.shut(window, viewer)


def run_files(args: argparse.Namespace) -> int:
    """Run ``document-lab capture-files``; 0 when every PDF was captured whole.

    Windows alone: the viewer's page view is found as the child window that shows the pages, which Windows alone
    exposes; elsewhere the run is refused, naming that.
    """
    if sys.platform != 'win32':
        emit(
            f'capture-files drives Acrobat on Windows, finding its page view as a child window; this is {sys.platform}'
        )
        return 1
    if args.ocr is not None:
        from document_lab.ocr import TesseractPlaces, check  # noqa: PLC0415

        # before the first capture: a missing Tesseract or language is said now, not after it
        check(args.ocr, TesseractPlaces.of(os.environ))
    from document_lab.capture import desktop, files, win32  # noqa: PLC0415 -- the run alone touches the desktop

    pdfs = files.listed(args.sources)
    viewer = files.Viewer(args.viewer) if args.viewer else files.Viewer.acrobat()
    args.out.mkdir(parents=True, exist_ok=True)
    marked = None if args.area in {'mark', 'view'} else Region(*_rect(args.area))
    shown = win32.monitors()
    if not 0 <= args.monitor < len(shown):
        emit(
            f'no monitor {args.monitor}: there are {len(shown)} -- '
            + '; '.join(f'{n}: {m}' for n, m in enumerate(shown))
        )
        return 1
    monitor = shown[args.monitor]
    stop_file = args.stop_file
    panel = _panel(args, shown)
    gate = _gate(panel, stop_file)
    park = files.Park()

    failed: list[str] = []
    for number, pdf in enumerate(pdfs, start=1):
        out = args.out / f'{pdf.stem}.pdf'
        if out.exists() and not args.overwrite:
            emit(f'[{number}/{len(pdfs)}] {pdf.name}: captured already ({out}), kept')
            continue
        emit(f'[{number}/{len(pdfs)}] {pdf.name}')
        why = ''
        for attempt in range(1, max(args.tries, 1) + 1):
            try:
                taken, marked = _attempt(
                    files,
                    desktop,
                    args,
                    viewer,
                    pdf,
                    out=out,
                    gate=gate,
                    park=park,
                    monitor=monitor,
                    marked=marked,
                )
                emit(f'  {taken} page(s) to {out}')
                break
            except files.Stopped:
                with contextlib.suppress(OSError):
                    out.replace(out.with_suffix('.partial.pdf'))
                emit(f'stopped: {out.with_suffix(".partial.pdf").name} keeps the pages taken; {pdf.name} taken again')
                return 2
            except (OSError, LookupError, ValueError) as refused:
                why = str(refused)
                out.unlink(missing_ok=True)  # the pages a take cut short wrote are not the document
                if attempt < max(args.tries, 1):
                    emit(f'  {why} -- taking {pdf.name} again ({attempt + 1} of {args.tries})')
        else:
            failed.append(f'{pdf.name}: {why}')
    park.restore()  # the mouse goes back where the user left it
    return _report_files(pdfs, failed, args.out, panel)


def run_merge(args: argparse.Namespace) -> int:
    """Run ``document-lab capture-merge``; the exit status (1: two captures would not join, nothing written)."""
    import shutil  # noqa: PLC0415

    from document_lab.capture.export import check_name  # noqa: PLC0415
    from document_lab.capture.join import join  # noqa: PLC0415
    from document_lab.capture.stitch import Unstitchable  # noqa: PLC0415

    if len(args.pdfs) < 2:  # noqa: PLR2004
        emit('capture-merge needs two captures or more')
        return 1
    check_name(args.out)
    if args.out.exists() and not args.overwrite:
        msg = f'{args.out} exists: name another output, or add --overwrite to replace it'
        raise FileExistsError(msg)
    match = Match(min_overlap=args.min_overlap, tolerance=args.tolerance, outliers=args.outliers)
    work = args.out.with_name(args.out.name + '.merge.pdf')
    shutil.copyfile(args.pdfs[0], work)
    try:
        for pdf in args.pdfs[1:]:
            try:
                joined = join(work, pdf, work, match)
            except Unstitchable as refused:
                emit(f'{pdf} does not join the captures before it: {refused}')
                return 1
            emit(f'{pdf.name}: {joined.shared} px shared')
        work.replace(args.out)
    finally:
        work.unlink(missing_ok=True)
    emit(f'{args.out.resolve()}: {len(args.pdfs)} captures joined')
    return 0


def _target(args: argparse.Namespace) -> Window | Region:
    from document_lab.capture import desktop  # noqa: PLC0415 -- the run alone touches the desktop

    if args.window:
        return desktop.find_window(args.window)
    if args.handle is not None:
        return desktop.system().window(args.handle)
    if args.rect is not None:
        return Region(*args.rect)
    emit('click a window or drag a rectangle, then Enter or Confirm (Esc cancels); then Start on the panel')
    return desktop.select(memory())


_BACK: Final = {
    'up': 'Lost: scrolled too far at once. Scroll back UP a little, to anything already in the picture below.',
    'down': 'Lost: scrolled back above what is held. Scroll DOWN to anything already in the picture below.',
}


def _say(text: str) -> None:
    sys.stderr.write(chr(13) + text[:100].ljust(100))
    sys.stderr.flush()


class _Shown:
    """The capture's callbacks, each also shown on the terminal line and the on-screen :class:`desktop.Hud`."""

    def __init__(self, hud: Hud, keep: Path | None = None) -> None:
        self.hud, self.keep, self.kept = hud, keep, 0

    def stopped(self) -> bool:
        self.hud.pump()  # once per grab: the panel stays drawn, and its Finish button is heard, in this one thread
        return self.hud.finished

    def paused(self) -> bool:
        return self.hud.paused  # the panel is pumped by stopped(), asked in the same loop

    def progress(self, stitcher: Stitcher) -> None:
        text = f'Capturing: {stitcher.height} px. Keep scrolling; click Finish when you are done.'
        _say(text)
        self.hud.status(text, ok=True)

    def lost(self, where: Lost) -> None:
        _say(_BACK[where.back])
        self.hud.status(_BACK[where.back], ok=False)
        if self.keep is not None and self.kept < _KEPT:
            from document_lab.capture.export import save_png  # noqa: PLC0415

            self.keep.mkdir(parents=True, exist_ok=True)
            self.kept += 1
            save_png(where.last, self.keep / f'lost-{self.kept:02d}-last.png')
            save_png(where.frame, self.keep / f'lost-{self.kept:02d}-view.png')
            (self.keep / f'lost-{self.kept:02d}.txt').write_text(
                f'{where.back}: {where.reason}' + chr(10), encoding='utf-8'
            )


_KEPT: Final = 10  # lost views --keep-lost saves at most

_SHORT: Final = {
    'aborted': 'finished',
    'max_frames': 'stopped at --max-frames',
    'max_height': 'stopped at --max-height',
}


_APART: Final = 3  # times the tolerance a best match may miss by before the frames are taken to share nothing


def _report(result: Capture, tolerance: float = Match.tolerance) -> int:
    """Say how the capture ended; the exit status (1: it stopped short of the end on its own)."""
    sys.stderr.write('\n')
    if result.stopped.startswith('blocked: '):
        emit(f'stopped after {result.frames} frames, short of the end: {result.stopped.removeprefix("blocked: ")}')
        emit('what was stitched is written. The desktop dropped the scroll, for the reason above: clear it, then')
        emit('capture the rest (--resume).')
        return 1
    if result.stopped.startswith('unstitchable: '):
        reason = result.stopped.removeprefix('unstitchable: ')
        emit(f'stopped after {result.frames} frames, short of the end: {reason}')
        if result.error is not None and result.error > _APART * max(tolerance, 1.0):
            emit('what was stitched is written; the frames before and after the scroll share nothing at all: the')
            emit('reader is probably in single-page / page-flip mode. Switch it to continuous scrolling and capture')
            emit('again (a larger --tolerance will not help)')
        else:
            emit('what was stitched is written; try a larger --tolerance, or scroll yourself (leave out --auto)')
        return 1
    if result.stuck:
        emit('the first scroll moved nothing, so only one screen was captured: what is under the middle of the area')
        emit('did not scroll. Scroll it yourself (leave out --auto), or try --method keys')
        return 1
    if result.stopped in _SHORT:
        emit(f'{_SHORT[result.stopped]} after {result.frames} frames')
    return 0


def _report_pages(page_height: int | str | None, rhythm: Rhythm | None) -> None:
    """Say where ``--page-height auto`` cut the pages."""
    if page_height != 'auto':
        return
    if rhythm is None:
        emit('no page separators found in the image: pages cut A4-shaped')
    else:
        emit(f'pages cut on the reader separators, {rhythm.pitch:.1f} px apart')


def _no_reason(_target: Window | Region, _area: Region) -> str | Region | None:
    return None


def _started(
    target: Window | Region,
    refuse: Callable[[Window | Region, Region], str | Region | None] = _no_reason,
    *,
    now: Literal['start', 'auto'] | None = None,
) -> tuple[Window | Region, Region, Hud, bool] | None:
    """The area set, its HUD and whether to scroll for the user (Auto scroll) once a start is clicked; None on Cancel.

    The desktop is free and nothing is grabbed until then; Adjust reopens the selection on the area. A start that
    ``refuse`` gives a reason for is not one: the reason is shown, and the panel waits again. One it answers with an
    area starts there instead (moved sideways to line up with the earlier capture). ``now`` (``--now``) starts at
    once as that answer, none awaited from the panel; a start ``refuse`` gives a reason for is then refused
    (ValueError), nobody being there to move the view.
    """
    from document_lab.capture import desktop  # noqa: PLC0415

    if now:
        area = desktop.area(target)
        verdict = refuse(target, area)
        if isinstance(verdict, str):
            raise ValueError(verdict)
        if verdict is not None:
            target = area = verdict
        hud = desktop.Hud(area)
        hud.begin(now)
        return target, area, hud, now == 'auto'
    while True:
        area = desktop.area(target)
        hud = desktop.Hud(area)
        answer = hud.ready()
        while answer in {'start', 'auto'}:
            verdict = refuse(target, area)
            if isinstance(verdict, str):
                hud.status(verdict, ok=False)
                answer = hud.ready()
                continue
            if verdict is not None:
                hud.close()
                target = area = verdict
                hud = desktop.Hud(area)
            hud.begin(answer)
            return target, area, hud, answer == 'auto'
        hud.close()
        if answer == 'cancel':
            return None
        target = desktop.select(memory(), target)


def _prepare(args: argparse.Namespace) -> str | None:
    """Name and check the output; why the capture cannot run here, None when it can.

    An unnamed output is named for the time; a name Windows cannot hold (`export.check_name`)
    and one that exists (:func:`_refuse_existing`) are refused. It cannot run where tkinter cannot start (the
    selection and the panel are tkinter windows), nor where the desktop refuses it (`screen.System.problem`: a
    permission not granted, a Wayland session).
    """
    if args.resume is not None:
        if args.png is not None:
            msg = '--png would hold only what this capture adds: leave it out with --resume'
            raise ValueError(msg)
        if not args.resume.is_file():
            msg = f'{args.resume}: no such capture to resume'
            raise FileNotFoundError(msg)
    if args.out is None:
        args.out = args.resume or Path(f'capture-{datetime.now().astimezone():%Y%m%d-%H%M%S}.pdf')
    from document_lab.capture import desktop  # noqa: PLC0415
    from document_lab.capture.export import check_name  # noqa: PLC0415

    if args.ocr:
        from document_lab.ocr import TesseractPlaces, check  # noqa: PLC0415

        # before the capture: a missing Tesseract is said now, not after it
        check(args.ocr, TesseractPlaces.of(os.environ))
    for path in (args.out, args.png):
        if path is not None:
            check_name(path)
    _refuse_existing(args)
    if args.now and args.window is None and args.handle is None and args.rect is None:
        msg = '--now starts on a named area: give --window, --handle or --rect'
        raise ValueError(msg)

    return desktop.tk_problem(tuple(sys.version_info[:3]), sys.prefix, sys.base_prefix, os.environ) or (
        desktop.system().problem(sends_input=args.auto)
    )


def _refuse_existing(args: argparse.Namespace) -> None:
    """Refuse an output that exists, unless ``--overwrite``: it may be the very document on screen."""
    for path in (args.out, args.png):
        if path is not None and path.exists() and not args.overwrite and path != args.resume:
            msg = f'{path} exists: name another output, or add --overwrite to replace it'
            raise FileExistsError(msg)


_RERENDER: Final = 3  # times the tolerance a resumed view may miss by and still be the same text rendered anew


def _wider(error: float) -> int:
    """A tolerance with room above ``error``: the next multiple of 5 past one and a half times it."""
    return 5 * -(-round(1.5 * error) // 5)


def _match(args: argparse.Namespace) -> Match:
    return Match(args.ignore_top, args.ignore_bottom, args.min_overlap, args.tolerance, args.outliers)


def _seam_match(args: argparse.Namespace) -> Match:
    """How this capture meets the earlier one (``--resume``): as within it, at ``--join-tolerance``."""
    return Match(args.ignore_top, args.ignore_bottom, args.min_overlap, args.join_tolerance, args.outliers)


def _resumable(args: argparse.Namespace) -> Callable[[Window | Region, Region], str | Region | None]:
    """Why a start cannot go on from the end of ``--resume``, or where the area must move to go on.

    A reason: the area's width differs, or the view shows nothing of the earlier end. An area: this one sits sideways
    on the page from where the earlier capture's did (marked a little differently, or the page moved), and it moves
    to match, so the two line up pixel for pixel.
    """
    if args.resume is None:
        return _no_reason

    def refuse(target: Window | Region, area: Region) -> str | Region | None:
        from document_lab.capture import desktop  # noqa: PLC0415
        from document_lab.capture.join import tail_rows, width  # noqa: PLC0415
        from document_lab.capture.stitch import NoOverlap, Unstitchable, drift  # noqa: PLC0415

        name = args.resume.name
        wide = width(args.resume)
        given = area
        if abs(area.width - wide) > args.width_tolerance:
            return f'The area is {area.width} px wide and {name} {wide} px: Adjust it to {wide} px, then Start.'
        if area.width != wide:  # near enough: the same area marked a few pixels off; its right edge moves
            emit(f'the area is {area.width} px wide and {name} {wide} px: it is made {wide} px wide')
            target = area = Region(area.left, area.top, wide, area.height)
        frame = desktop.Source(target, args.notches, args.method).grab()
        try:
            _, dx = drift(tail_rows(args.resume, 3 * len(frame)), frame, _seam_match(args))
        except NoOverlap as missed:
            if missed.error is not None and missed.error <= _RERENDER * max(args.join_tolerance, 1.0):
                return (
                    f'The nearest place in {name} differs by {missed.error:.1f} grey levels (--join-tolerance '
                    f'{args.join_tolerance:g}). If it is the same text, Cancel and run again with --join-tolerance '
                    f'{_wider(missed.error)}; else scroll to where it ends.'
                )
            return f'The view shows nothing of where {name} ends: scroll back to it, then Start.'
        except Unstitchable as unsure:
            return f'The view fits {name} in more than one place ({unsure}): scroll to something unique, then Start.'
        if dx:
            side = 'right' if dx > 0 else 'left'
            emit(
                f'{name} was captured from {abs(dx)} px further {side} on the page than this area: the area moves '
                f'{abs(dx)} px {side} to line up with it'
            )
            area = Region(area.left + dx, area.top, area.width, area.height)
        return area if area != given else None

    return refuse


def _joined(args: argparse.Namespace, written: Path) -> int:
    """Join what was captured to ``--resume`` into the output; 1 when they did not join (both kept, and said)."""
    from document_lab.capture.join import join  # noqa: PLC0415
    from document_lab.capture.stitch import Unstitchable  # noqa: PLC0415

    if not written.exists():
        emit('nothing was captured: the output is as it was')
        return 1
    try:
        joined = join(args.resume, written, args.out, _seam_match(args))
    except Unstitchable as refused:
        emit(f'what was captured did not join {args.resume.name} ({refused}); it is kept as {written}')
        return 1
    written.unlink()
    emit(f'{args.out.resolve()}: {args.resume.name} continued, {joined.shared} px shared')
    return 0


def run(args: argparse.Namespace) -> int:
    """Run ``document-lab capture`` with the parsed ``args``; the exit status."""
    from document_lab.capture import desktop  # noqa: PLC0415
    from document_lab.capture.export import PdfWriter, PngWriter  # noqa: PLC0415
    from document_lab.capture.session import Limits, capture, follow  # noqa: PLC0415

    if args.list:
        for window in desktop.system().windows():
            shown = desktop.area(window)
            emit(f'{window.handle:#010x}  {shown.width}x{shown.height}  {window.title}')
        return 0
    if problem := _prepare(args):
        emit(problem)
        return 1
    target = _target(args)
    started = _started(target, _resumable(args), now=('auto' if args.auto else 'start') if args.now else None)
    if started is None:
        emit('cancelled')
        return 1
    target, area, hud, auto = started
    source = desktop.Source(target, args.notches, args.method)
    width = area.width
    shown = _Shown(hud, args.keep_lost)
    written = args.out if args.resume is None else args.out.with_name(args.out.name + '.new.pdf')

    # The writers check page size and OCR before the capture starts, and keep what was written whatever stops it.
    with (
        contextlib.closing(hud),
        PdfWriter(written, width, page_height=args.page_height, dpi=args.dpi) as pdf,
        PngWriter(args.png, width) if args.png else contextlib.nullcontext() as png,
    ):

        def sink(rows: np.ndarray) -> None:
            pdf.write(rows)
            if png is not None:
                png.write(rows)
            hud.add(rows)

        limits = Limits(args.max_frames, args.max_height)
        match = _match(args)
        if not (args.auto or auto or args.no_scroll):
            emit('now scroll the area down at your own pace; click Finish on the panel when you are done')
            result = follow(
                source.grab,
                sink,
                aborted=shown.stopped,
                paused=shown.paused,
                interval=args.every,
                limits=limits,
                match=match,
                drop_overlays=args.drop_overlays,
                progress=shown.progress,
                lost=shown.lost,
            )
        else:
            time.sleep(args.delay)
            result = capture(
                source.grab,
                None if args.no_scroll else source.scroll,
                sink,
                limits=limits,
                match=match,
                settling=Settling(interval=args.settle, end_wait=args.end_wait, max_interval=args.settle_max),
                pace=Pace(args.notches, args.stride, args.stride_max, args.streak),
                drop_overlays=args.drop_overlays,
                aborted=shown.stopped,
                paused=shown.paused,
                wait_when_lost=not args.stop_when_lost,
                progress=shown.progress,
                lost=shown.lost,
            )
    return _finished(args, result, pdf, written)


def _finished(args: argparse.Namespace, result: Capture, pdf: PdfWriter, written: Path) -> int:
    """Say how it ended and what was written -- joined to ``--resume`` -- and open it if asked; the exit status."""
    from document_lab.capture import desktop  # noqa: PLC0415

    status = _report(result, args.tolerance)
    _report_pages(args.page_height, pdf.rhythm)
    if args.resume is not None:
        status = _joined(args, written) or status
    else:
        emit(f'{args.out.resolve()}: {pdf.width}x{result.height} px on {pdf.pages} page(s)')
        if args.png:
            emit(f'{args.png.resolve()}: the same, as one image')
    if args.ocr and args.out.exists():
        from document_lab.ocr import TesseractPlaces, text_layer  # noqa: PLC0415

        laid = text_layer(args.out, args.out, args.ocr, places=TesseractPlaces.of(os.environ))
        emit(f'{args.out.name}: text layer on {len(laid.readings)} page(s)')
        for note in filter(None, (reading.note() for reading in laid.readings)):
            emit(f'  {note}')
    if args.open and args.out.exists():
        desktop.system().open_file(args.out)
    return status
