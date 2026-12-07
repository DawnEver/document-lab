"""Page checks: a document's printed numbers run on page by page; a page lost from a capture breaks the run."""

import pymupdf
import pytest

from document_lab.pagecheck import Break, Odd, audit, odd_shapes
from document_lab.pdf import read_pdf


#: PyMuPDF's bundled Droid Sans Fallback: it has an en dash, which the base-14 Helvetica written by default lacks.
CJK = 'cjk'


def _pdf(
    path,
    feet,
    *,
    running_head='EN 10083-1:2006 (E)',
    body=lambda n: f'Clause {n}. See EN 10002-1 and 642.',
    foot_font=None,
):
    """One page per entry of ``feet`` (the text its foot prints, None for none), each with a running head and a body.

    The feet are set in the bundled font ``foot_font`` names (embedded), else in base-14 Helvetica.
    """
    doc = pymupdf.open()
    for n, foot in enumerate(feet, start=1):
        page = doc.new_page(width=400, height=560)
        page.insert_text((250, 30), running_head, fontsize=8)
        page.insert_text((60, 200), body(n), fontsize=10)
        if foot is not None and foot_font is not None:
            page.insert_font(fontname='foot', fontbuffer=pymupdf.Font(foot_font).buffer)
            page.insert_text((190, 530), foot, fontsize=9, fontname='foot')
        elif foot is not None:
            page.insert_text((190, 530), foot, fontsize=9)
    doc.save(path)
    return read_pdf(path)


def test_a_document_whose_numbers_run_on_has_no_break(tmp_path):
    read = _pdf(tmp_path / 'ok.pdf', [None, 'i', 'ii', '1', '2', '3', '4', '5', None])
    assert audit(read) == ()


def test_a_lost_page_is_found_by_the_number_that_jumps(tmp_path):
    # printed 1..8 with 5 missing: the page after 4 prints 6
    read = _pdf(tmp_path / 'lost.pdf', ['1', '2', '3', '4', '6', '7', '8'])
    assert audit(read) == (Break(page=5, expected=5, read=6),)


def test_two_lost_pages_are_one_break_naming_both(tmp_path):
    read = _pdf(tmp_path / 'two.pdf', ['1', '2', '3', '6', '7', '8'])
    assert audit(read) == (Break(page=4, expected=4, read=6),)


def test_numbering_that_starts_over_is_no_break(tmp_path):
    # a BS EN adopts an IEC text behind its own front pages: the text is numbered from 2 again, no page is lost
    read = _pdf(tmp_path / 'again.pdf', [None, '1', '2', '3', '4', '2', '3', '4', '5', '6'])
    assert audit(read) == ()


def test_a_page_lost_after_numbering_started_over_is_still_found(tmp_path):
    read = _pdf(tmp_path / 'again-lost.pdf', ['1', '2', '3', '4', '2', '3', '5', '6', '7'])
    assert audit(read) == (Break(page=7, expected=4, read=5),)


def test_a_repeated_page_is_found_by_the_number_that_stands_still(tmp_path):
    read = _pdf(tmp_path / 'twice.pdf', ['1', '2', '3', '3', '4', '5'])
    assert audit(read) == (Break(page=4, expected=4, read=3),)


def test_numbers_in_the_head_and_body_are_no_page_numbers(tmp_path):
    # the head prints 10083, 1, 2006 and every body names 642; none of them is the foot's page number
    read = _pdf(tmp_path / 'noise.pdf', ['1', '2', '3', '4'])
    assert audit(read) == ()


@pytest.mark.parametrize('dash', ['-', chr(0x2013)])  # the en dash drawn in a font that has one
def test_a_number_between_dashes_or_beside_a_title_is_read(tmp_path, dash):
    read = _pdf(tmp_path / 'dash.pdf', [f'{dash} {n} {dash}' for n in (1, 2, 4, 5)], foot_font=CJK)
    assert any(f'{dash} 1 {dash}' in s.text for s in read.pages[0].spans)  # read back as drawn, no stand-in glyph
    assert audit(read) == (Break(page=3, expected=3, read=4),)


def test_the_front_matter_runs_in_roman_numerals_apart_from_the_body(tmp_path):
    read = _pdf(tmp_path / 'roman.pdf', ['i', 'ii', 'iv', 'v', '1', '2'])
    assert audit(read) == (Break(page=3, expected=3, read=4, roman=True),)


def test_a_document_without_printed_numbers_is_not_judged(tmp_path):
    read = _pdf(tmp_path / 'bare.pdf', [None, None, None, None])
    assert audit(read) == ()


def test_a_lone_misread_is_no_break(tmp_path):
    # page 3's foot is read as 9 (OCR noise); 4 and 5 still follow 2
    read = _pdf(tmp_path / 'noise2.pdf', ['1', '2', '9', '4', '5', '6'])
    assert audit(read) == ()


def test_a_break_reads_in_words_naming_its_door():
    text = Break(page=5, expected=5, read=6).words()
    assert 'page 5' in text
    assert '1 page(s) missing' in text
    assert 'capture-files --overwrite' in text


@pytest.mark.parametrize(('read', 'expected', 'phrase'), [(3, 4, 'repeated'), (6, 4, '2 page(s) missing')])
def test_a_break_says_lost_or_repeated(read, expected, phrase):
    assert phrase in Break(page=4, expected=expected, read=read).words()


def _sized(path, sizes):
    """One blank page per ``(width, height)`` of ``sizes``, in points."""
    doc = pymupdf.open()
    for width, height in sizes:
        doc.new_page(width=width, height=height)
    doc.save(path)
    return read_pdf(path)


def test_pages_of_the_usual_shape_are_not_odd(tmp_path):
    read = _sized(tmp_path / 'same.pdf', [(1200, 1698), (1199, 1697), (1200, 1698), (1200, 1697)])
    assert odd_shapes(read) == ()


def test_a_page_of_another_shape_is_named_with_its_size(tmp_path):
    read = _sized(tmp_path / 'odd.pdf', [(1200, 1698), (1200, 1199), (1200, 1698), (1200, 1698), (1200, 849)])
    assert odd_shapes(read) == (Odd(page=2, width=1200, height=1199), Odd(page=5, width=1200, height=849))


def test_the_usual_shape_is_the_one_most_pages_have_not_the_first(tmp_path):
    read = _sized(tmp_path / 'first.pdf', [(1200, 1199), (1200, 1698), (1200, 1698), (1200, 1698)])
    assert odd_shapes(read) == (Odd(page=1, width=1200, height=1199),)


def test_a_document_of_one_page_has_no_odd_one(tmp_path):
    assert odd_shapes(_sized(tmp_path / 'one.pdf', [(1200, 1199)])) == ()


def test_an_odd_page_says_what_to_look_at():
    text = Odd(page=2, width=1200, height=1199).words()
    assert 'page 2' in text
    assert '1200x1199' in text
    assert 'cut' in text
