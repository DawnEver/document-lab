"""Furniture: a drawing at the same place on half the pages is the pages', found without comparing every pair."""

import random
import time

from document_lab.ink import Drawing
from document_lab.ir import BBox
from document_lab.per_page import _without_furniture

BODY = 1.0


def _drawing(x0, y0, x1, y1):
    return Drawing(BBox(x0, y0, x1, y1), rules=(0, 0), loose=0.0, stroke=0.0)


def _by_pairs(drawn, body):
    """The previous implementation, every drawing against every drawing of every page: the reference."""

    def same(a, b):
        return all(abs(u - v) <= body for u, v in zip(a, b, strict=True))

    def recurs(d):
        pages = sum(any(same(d.box, o.box) for o in page) for page in drawn)
        return pages >= max(2, 0.5 * len(drawn))

    return [[d for d in page if not recurs(d)] for page in drawn]


def test_a_drawing_at_the_same_place_on_half_the_pages_is_furniture_and_the_rest_stays():
    logo = _drawing(10, 10, 60, 40)
    pages = [[logo, _drawing(100, 200, 300, 400 + 10 * n)] for n in range(4)]
    kept = _without_furniture(pages, BODY)
    assert all(logo not in page for page in kept)
    assert all(len(page) == 1 for page in kept)


def test_a_drawing_on_fewer_than_half_the_pages_stays():
    mark = _drawing(10, 10, 60, 40)
    pages = [[mark], [], [], []]
    assert _without_furniture(pages, BODY) == pages


def test_a_document_of_one_page_has_no_furniture():
    pages = [[_drawing(10, 10, 60, 40)]]
    assert _without_furniture(pages, BODY) == pages


def test_a_drawing_within_one_body_of_another_is_at_the_same_place_across_a_grid_line():
    # 9.6 and 10.4 lie in different cells of a grid of cell BODY, and are 0.8 apart: the same place
    a, b = _drawing(9.6, 9.6, 59.6, 39.6), _drawing(10.4, 10.4, 60.4, 40.4)
    kept = _without_furniture([[a], [b]], BODY)
    assert kept == [[], []]


def test_a_drawing_more_than_one_body_off_is_not_at_the_same_place():
    a, b = _drawing(10, 10, 60, 40), _drawing(11.2, 10, 60, 40)
    pages = [[a], [b]]
    assert _without_furniture(pages, BODY) == pages


def test_it_agrees_with_the_previous_implementation_on_random_pages():
    rng = random.Random(7)  # noqa: S311 -- a seeded fixture, not a secret
    for _ in range(40):
        spots = [(rng.uniform(0, 8), rng.uniform(0, 8)) for _ in range(5)]
        pages = []
        for _ in range(rng.randint(1, 9)):
            page = []
            for _ in range(rng.randint(0, 7)):
                x, y = rng.choice(spots)
                x, y = x + rng.uniform(-1.4, 1.4), y + rng.uniform(-1.4, 1.4)
                page.append(_drawing(x, y, x + rng.uniform(1, 3), y + rng.uniform(1, 3)))
            pages.append(page)
        assert _without_furniture(pages, BODY) == _by_pairs(pages, BODY)


def test_a_long_document_of_many_drawings_is_judged_in_seconds_not_hours():
    rng = random.Random(3)  # noqa: S311 -- a seeded fixture, not a secret
    furniture = _drawing(20, 20, 80, 50)
    pages = [
        [
            furniture,
            *(
                _drawing(x, y, x + 5, y + 5)
                for x, y in ((rng.uniform(0, 600), rng.uniform(0, 800)) for _ in range(150))
            ),
        ]
        for _ in range(400)
    ]
    started = time.perf_counter()
    kept = _without_furniture(pages, BODY)
    assert time.perf_counter() - started < 10  # 60 000 drawings: pairwise is 3.6e9 comparisons
    assert all(furniture not in page for page in kept)
