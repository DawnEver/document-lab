"""capture-files without a desktop: which PDFs a run names, a page told from its viewer's backdrop, the end of paging,
and the pages written one image each."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from document_lab.capture import files, win32
from document_lab.capture.cli import page_list
from document_lab.capture.export import PageWriter
from document_lab.capture.files import (
    Viewer,
    document_window,
    go_to,
    held,
    listed,
    page_box,
    page_shapes,
    same_page,
)


@dataclass(frozen=True)
class _Window:  # what document_window reads of a window: its handle and title (screen.Window is the real one)
    handle: int
    title: str


def _pdf(path, pages=1, password=None):
    with pymupdf.open() as doc:
        for _ in range(pages):
            doc.new_page().insert_text((72, 72), 'Rated output', fontsize=11)
        if password:
            doc.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw=password, owner_pw=password)
        else:
            doc.save(path)
    return path


def test_a_run_names_pdfs_directories_and_lists_each_pdf_once_in_order(tmp_path):
    folder = tmp_path / 'raw'
    folder.mkdir()
    b, a = _pdf(folder / 'b.pdf'), _pdf(folder / 'A.pdf')
    alone = _pdf(tmp_path / 'alone.pdf')
    listing = tmp_path / 'list.txt'
    listing.write_text('# the standards\nalone.pdf\n\nraw/b.pdf\n', encoding='utf-8')
    assert listed([folder, listing, alone]) == [a.resolve(), b.resolve(), alone.resolve()]


def test_a_source_naming_nothing_is_refused_not_skipped(tmp_path):
    listing = tmp_path / 'list.txt'
    listing.write_text('gone.pdf\n', encoding='utf-8')
    with pytest.raises(FileNotFoundError, match=r'gone\.pdf'):
        listed([listing])
    with pytest.raises(FileNotFoundError, match='no PDF'):
        listed([tmp_path / 'missing'])


def test_the_page_shapes_are_known_when_the_pdf_opens_here_and_not_when_it_is_secured(tmp_path):
    assert page_shapes(_pdf(tmp_path / 'open.pdf', pages=3)) == pytest.approx([842 / 595] * 3)
    secret = 'only the viewer'  # noqa: S105 -- a planted secured PDF's, not a credential
    assert page_shapes(_pdf(tmp_path / 'secured.pdf', pages=3, password=secret)) is None


def _view(height=300, width=400, page=(40, 260, 120, 280), backdrop=110):
    """A viewer's view: a grey backdrop round a white page holding a line of black text."""
    view = np.full((height, width, 3), backdrop, dtype=np.uint8)
    top, bottom, left, right = page
    view[top:bottom, left:right] = 255
    view[top + 30 : top + 34, left + 10 : right - 10] = 0
    return view


def test_the_page_is_the_part_of_the_view_that_differs_from_its_backdrop():
    assert page_box(_view()) == (40, 260, 120, 280)


def test_a_view_the_page_fills_wholly_is_refused_as_no_whole_page_in_view():
    with pytest.raises(LookupError, match='whole page in view'):
        page_box(np.full((300, 400, 3), 255, dtype=np.uint8))  # zoomed past the page: no backdrop round it
    with pytest.raises(LookupError, match='whole page in view'):
        page_box(_view(page=(40, 260, 190, 210)))  # a sliver, not a page


def test_a_page_running_off_the_top_or_foot_of_the_view_is_refused_as_no_whole_page():
    """A pagedown that scrolled a screenful: the page break mid-view, each page cut by the view's edge."""
    with pytest.raises(LookupError, match='runs off the view'):
        page_box(_view(page=(0, 200, 120, 280)))
    with pytest.raises(LookupError, match='runs off the view'):
        page_box(_view(page=(100, 300, 120, 280)))


def test_a_page_fitted_to_the_view_height_fills_it_top_to_foot_and_is_taken():
    """Acrobat's whole-page zoom of an A4 page: as high as the view, no backdrop above or below; a backdrop 248."""
    assert page_box(_view(page=(0, 300, 120, 280), backdrop=248)) == (0, 300, 120, 280)


def test_a_page_fitted_across_a_portrait_view_fills_its_width_with_the_backdrop_above_and_below():
    assert page_box(_view(height=500, width=300, page=(60, 440, 0, 300), backdrop=248)) == (60, 440, 0, 300)


def test_a_table_rule_as_dark_as_the_backdrop_does_not_cut_the_page():
    """Full screen puts the page on black; a table's black rules across it are the page's, not the backdrop."""
    view = _view(height=600, width=300, page=(50, 550, 0, 300), backdrop=0)
    for y in (300, 330, 360):
        view[y : y + 3, 40:260] = 0
    assert page_box(view) == (50, 550, 0, 300)


def test_paging_past_the_last_page_changes_nothing_and_a_new_page_does():
    first = _view()
    assert same_page(first, first.copy())
    turned = first.copy()
    turned[150:200, 130:270] = 0
    assert not same_page(first, turned)
    assert not same_page(first, first[:, :-1])  # another size is another page


def test_pages_are_written_one_image_each_at_their_own_widths(tmp_path):
    out = tmp_path / 'taken.pdf'
    with PageWriter(out, dpi=72) as pdf:
        pdf.add(_view())
        pdf.add(_view(height=200, width=300, page=(10, 190, 50, 250)))
    with pymupdf.open(out) as doc:
        assert [(p.rect.width, p.rect.height) for p in doc] == [(400, 300), (300, 200)]
    assert not out.with_name(out.name + '.part').exists()


def test_a_writer_given_no_page_writes_nothing(tmp_path):
    with PageWriter(tmp_path / 'none.pdf') as pdf:
        assert pdf.pages == 0
    assert not (tmp_path / 'none.pdf').exists()


def test_the_document_window_is_the_one_the_viewer_opened_though_titled_with_the_documents_own_title():
    """A secured standard opens as 'BS EN IEC 60072\u20111:2022 (SECURED)' (a U+2011 hyphen, a colon), not the file."""
    home = _Window(0x10, 'Adobe Acrobat Reader (64-bit)')
    opened = _Window(0x11, 'BS EN IEC 60072\u20111:2022 (SECURED) - Adobe Acrobat Reader (64-bit)')
    assert document_window([opened, home], {0x10}, 'BS EN IEC 60072-1_2022') == opened


def test_a_window_titled_with_the_files_name_is_the_document_for_a_viewer_reusing_its_window():
    reused = _Window(0x10, 'BS EN IEC 60072-2_2025.pdf - SumatraPDF')
    assert document_window([reused], {0x10}, 'BS EN IEC 60072-2_2025') == reused


def test_a_left_over_window_title_does_not_stand_for_a_window_the_viewer_opened():
    """Two windows of one standard, one left over from an earlier run: the one this run opened is taken."""
    left_over = _Window(0x10, 'BS EN IEC 60072-3_2026.pdf - Adobe Acrobat Reader (64-bit)')
    opened = _Window(0x11, 'BS EN IEC 60072\u20113:2026 (SECURED) - Adobe Acrobat Reader (64-bit)')
    assert document_window([opened, left_over], {0x10}, 'BS EN IEC 60072-3_2026') == opened


def test_no_new_window_and_none_named_after_the_file_is_refused_naming_what_shows():
    home = _Window(0x10, 'Adobe Acrobat Reader (64-bit)')
    with pytest.raises(LookupError, match=r'none opened'):
        document_window([home], {0x10}, 'BS EN IEC 60072-1_2022')


def test_two_windows_the_viewer_opened_are_refused_as_one_document_in_one_window():
    one = _Window(0x11, 'BS EN IEC 60072\u20111:2022 (SECURED) - Adobe Acrobat Reader (64-bit)')
    two = _Window(0x12, 'Library - Adobe Acrobat Reader (64-bit)')
    with pytest.raises(LookupError, match=r"2 of the viewer's 2 window"):
        document_window([one, two], {0x10}, 'BS EN IEC 60072-1_2022')


def test_the_capture_holds_while_the_user_works_in_another_window():
    assert held(front=False, idle=0.4)  # another window in front, and the machine used half a second ago
    assert not held(front=False, idle=30.0)  # the user has left the machine: the page may turn
    assert not held(front=True, idle=0.1)  # the viewer holds the keyboard: the input is the capture's own


def test_every_page_image_is_stored_deflated(tmp_path):
    out = tmp_path / 'many.pdf'
    page = _view(height=226, width=160)
    with PageWriter(out, dpi=72) as pdf:
        for _ in range(3):
            pdf.add(page)
    assert pdf.pages == 3
    with pymupdf.open(out) as doc:
        filters = {doc.xref_get_key(doc[i].get_images(full=True)[0][0], 'Filter')[1] for i in range(doc.page_count)}
    assert filters == {'/FlateDecode'}  # spelling-ignore-line: the PDF filter's own name


def test_a_run_with_a_text_layer_refuses_a_missing_language_before_any_capture(tmp_path, monkeypatch):
    from document_lab import ocr  # noqa: PLC0415
    from document_lab.capture import cli  # noqa: PLC0415

    monkeypatch.setattr(cli.sys, 'platform', 'win32')  # the run's own platform refusal comes first elsewhere
    monkeypatch.setattr(ocr, '_executable', lambda _places: tmp_path / 'tesseract')
    said = {'--version': 'tesseract v5.4.0\n', '--list-langs': 'List of available languages in "/t/" (1):\neng\n'}
    monkeypatch.setattr(ocr, '_run', lambda command: said[command[1]])
    parser = argparse.ArgumentParser()
    cli.add_files_parser(parser.add_subparsers(dest='command'))
    args = parser.parse_args(
        ['capture-files', str(tmp_path / 'none.pdf'), '-o', str(tmp_path / 'out'), '--ocr', 'jpn_vert']
    )
    with pytest.raises(OSError, match=r"no language data for \['jpn_vert'\]: it has \['eng'\]"):
        cli.run_files(args)
    assert not (tmp_path / 'out').exists()  # refused before the run made anything


def test_a_page_list_names_pages_and_ranges_in_the_order_given():
    assert page_list('103,107,290-292') == (103, 107, 290, 291, 292)
    assert page_list(' 5 , 3 ') == (5, 3)
    assert page_list('4,4,5') == (4, 5)  # a page once


@pytest.mark.parametrize('text', ['', '0', '-3', '5-3', 'a', '1,,2', '1-', '1.5'])
def test_a_page_list_that_names_no_page_is_refused(text):
    with pytest.raises(argparse.ArgumentTypeError):
        page_list(text)


def test_a_page_is_gone_to_by_the_viewers_chord_its_digits_enter_and_then_fitted_to_the_view(monkeypatch):
    said = []
    monkeypatch.setattr(win32, 'press', lambda _window, chord: said.append(('press', chord)))
    monkeypatch.setattr(win32, 'key', lambda chord: said.append(('key', chord)))
    monkeypatch.setattr(files.time, 'sleep', lambda _seconds: None)
    go_to(object(), Viewer(Path('acrobat')), 107)
    assert said == [
        ('press', 'ctrl+shift+n'),
        ('key', '1'),
        ('key', '0'),
        ('key', '7'),
        ('key', 'enter'),
        ('press', 'ctrl+0'),
    ]


def test_a_run_of_pages_jumps_to_its_first_page_once_more_before_taking_it(monkeypatch):
    jumped = []
    monkeypatch.setattr(files, 'go_to', lambda _window, _viewer, number: jumped.append(number))
    monkeypatch.setattr(files, '_yield_to_user', lambda *_a: None)
    monkeypatch.setattr(files, '_take', lambda *_a, **_k: (np.zeros((4, 4, 3), dtype=np.uint8), None))
    monkeypatch.setattr(PageWriter, 'add', lambda self, _take: None)
    monkeypatch.setattr(PageWriter, '__enter__', lambda self: self)
    monkeypatch.setattr(PageWriter, '__exit__', lambda *_a: None)
    PageWriter.pages = 0
    files._only(
        object(), Viewer(Path('acrobat')), Path('out.pdf'), pages=(107, 111), area=None, dpi=96.0, gate=None, park=None
    )
    assert jumped == [107, 107, 111]  # a warm-up jump, then each page


def test_a_landscape_page_fitted_across_a_portrait_view_is_a_band_of_rows_and_is_found_by_them():
    """The whole page of a landscape sheet on a portrait monitor: wide as the view, a third of its height, on black."""
    view = _view(height=600, width=300, page=(200, 380, 0, 300), backdrop=0)
    assert page_box(view) == (200, 380, 0, 300)


def test_a_band_that_does_not_fill_the_view_across_is_no_page():
    with pytest.raises(LookupError, match='whole page in view'):
        page_box(_view(height=600, width=300, page=(200, 380, 120, 180), backdrop=0))


def test_a_press_the_user_made_impossible_is_waited_out_and_made_again_before_anything_is_answered(monkeypatch):
    """The user at the keyboard keeps the viewer from the front a moment: wait, never press Enter (it pages on)."""
    calls = []

    def press(_window, chord):
        calls.append(chord)
        if len(calls) < 3:
            msg = 'could not be brought to the front'
            raise OSError(msg)

    keys = []
    monkeypatch.setattr(win32, 'press', press)
    monkeypatch.setattr(win32, 'key', keys.append)
    waited = []
    monkeypatch.setattr(files.time, 'sleep', waited.append)
    files._press(object(), 'pagedown')
    assert calls == ['pagedown'] * 3
    assert keys == []  # no dialog was answered
    assert waited[:2] == [files.PRESS_WAIT, files.PRESS_WAIT]


def test_a_press_that_never_goes_in_answers_a_dialog_once_then_is_refused(monkeypatch):
    calls = []

    def press(_window, chord):
        calls.append(chord)
        msg = 'could not be brought to the front'
        raise OSError(msg)

    keys = []
    monkeypatch.setattr(win32, 'press', press)
    monkeypatch.setattr(win32, 'key', keys.append)
    monkeypatch.setattr(files.time, 'sleep', lambda _seconds: None)
    with pytest.raises(OSError, match='front'):
        files._press(object(), 'pagedown')
    assert keys == ['enter']  # a dialog of the viewer's own, answered once, after the waiting
    assert len(calls) == files.PRESS_TRIES + 1
