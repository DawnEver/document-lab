"""Curves digitized from synthetic vector plots whose data are known exactly (the planted controls)."""

import dataclasses
import math

import numpy as np
import pymupdf
import pytest

from document_lab.numbers import bound
from document_lab.pdf import read_pdf
from document_lab.plot import (
    OUTLINE_LENGTH,
    JoinedMarkers,
    RasterPlot,
    UnmatchedBarFill,
    UnreadFrame,
    UnrecognizedFrame,
    bars,
    outline_text,
    plots,
)
from tests.synthetic import (
    BLUE,
    FONT_SIZE,
    FRAME,
    MARK_SIZE,
    RED,
    TICK_BAR,
    Axis,
    PlotSpec,
    clipped_plots_pdf,
    draw_mark,
    draw_plot,
    hidden_layer,
    mark_box_height,
    plot_pdf,
    to_page,
)

#: Glyph shapes are read against document_lab.glyphs' reference font, fetched first (tests/conftest.py).
pytestmark = pytest.mark.usefixtures('reference_font')

XS = [float(x) for x in range(0, 101, 10)]


def _one_plot(tmp_path, spec, **kwargs):
    doc = read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec))
    (plot,) = plots(doc.page(1), **kwargs)
    return plot


def test_a_linear_plot_reads_back_its_curve(tmp_path):
    spec = PlotSpec(Axis([0, 20, 40, 60, 80, 100]), Axis([0, 50, 100, 150, 200, 250]), [(lambda x: 2 * x + 5, XS, RED)])
    plot = _one_plot(tmp_path, spec)
    assert (plot.x.scale, plot.y.scale) == ('linear', 'linear')
    (curve,) = plot.curves
    assert curve.x == pytest.approx(XS, abs=0.01)  # data units of x
    assert curve.y == pytest.approx([2 * x + 5 for x in XS], abs=0.02)  # data units of y
    assert curve.axis_scales == ('linear', 'linear')
    assert curve.stroke == RED


def test_a_log_y_axis_is_detected_and_inverted(tmp_path):
    spec = PlotSpec(
        Axis([0, 25, 50, 75, 100]), Axis([1, 10, 100, 1000], log=True), [(lambda x: 10 ** (x / 50), XS, RED)]
    )
    plot = _one_plot(tmp_path, spec)
    assert (plot.x.scale, plot.y.scale) == ('linear', 'log10')
    (curve,) = plot.curves
    assert np.log10(curve.y) == pytest.approx([x / 50 for x in XS], abs=1e-3)  # decades


def test_a_log_log_plot_with_power_of_ten_labels(tmp_path):
    xs = [10 ** (k / 4) for k in range(13)]  # 1 .. 1000
    spec = PlotSpec(
        Axis([1, 10, 100, 1000], log=True, power_labels=False),
        Axis([0.01, 0.1, 1, 10, 100], log=True, power_labels=True),
        [(lambda x: 0.05 * x, xs, BLUE)],
    )
    plot = _one_plot(tmp_path, spec)
    assert (plot.x.scale, plot.y.scale) == ('log10', 'log10')
    assert sorted(v for _, v in plot.y.ticks) == pytest.approx([0.01, 0.1, 1, 10, 100], rel=1e-12, abs=0)
    (curve,) = plot.curves
    assert np.log10(curve.x) == pytest.approx(np.log10(xs), abs=1e-3)
    assert np.log10(curve.y) == pytest.approx(np.log10([0.05 * x for x in xs]), abs=1e-3)


def test_each_stroked_curve_is_its_own_curve_and_grid_and_ticks_are_not_curves(tmp_path):
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([0, 100, 200]),
        [(lambda x: x, XS, RED), (lambda x: 200 - x, XS, BLUE)],
        grid=True,
    )
    plot = _one_plot(tmp_path, spec)
    by_color = {c.stroke: c for c in plot.curves}
    assert set(by_color) == {RED, BLUE}
    assert by_color[BLUE].y == pytest.approx([200 - x for x in XS], abs=0.02)


def test_without_tick_marks_the_labels_alone_calibrate(tmp_path):
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 10, 20]), [(lambda x: x / 5, XS, RED)], tick_marks=False)
    (curve,) = _one_plot(tmp_path, spec).curves
    assert curve.x == pytest.approx(XS, abs=0.05)
    assert curve.y == pytest.approx([x / 5 for x in XS], abs=0.2)  # a label's box center is not its tick


def test_a_caller_can_force_the_scale(tmp_path):
    # Two labels cannot tell linear from log; the caller who knows says so.
    spec = PlotSpec(Axis([0, 100]), Axis([1, 100], log=True), [(lambda x: 10 ** (x / 50), XS, RED)])
    assert _one_plot(tmp_path, spec).y.scale == 'linear'
    (curve,) = _one_plot(tmp_path, spec, y_scale='log10').curves
    assert np.log10(curve.y) == pytest.approx([x / 50 for x in XS], abs=1e-3)


def test_a_curve_cites_its_page_and_box(tmp_path):
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)])
    (curve,) = _one_plot(tmp_path, spec).curves
    x0, y1 = to_page(spec, 0, 0)
    x1, y0 = to_page(spec, 100, 100)
    assert curve.provenance.page == 1
    assert tuple(curve.provenance.bbox) == pytest.approx((x0, y0, x1, y1), abs=0.01)


def test_a_page_without_a_plot_has_none(tmp_path):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), '12 34', fontsize=9)
    doc.save(tmp_path / 'p.pdf')
    assert plots(read_pdf(tmp_path / 'p.pdf').page(1)) == []


def test_a_raster_plot_is_refused_not_skipped(tmp_path):
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]))
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    draw_plot(page, spec)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 4, 4), False)
    page.insert_image(
        pymupdf.Rect(spec.frame.x0 + 5, spec.frame.y0 + 5, spec.frame.x1 - 5, spec.frame.y1 - 5), pixmap=pix
    )
    doc.save(tmp_path / 'r.pdf')
    with pytest.raises(RasterPlot, match='raster'):
        plots(read_pdf(tmp_path / 'r.pdf').page(1))


def test_the_grid_of_a_plot_above_is_not_a_mark_of_the_plot_below(tmp_path):
    """TDK SIFERRIT N97 p3: the log plot's grid lines, as long as the frame below but above it, snapped its labels."""
    upper = PlotSpec(
        Axis([1, 10, 100, 1000, 1e4, 1e5, 1e6], log=True),  # N97's ~40 grid lines over the frame's width
        Axis([0, 50, 100]),
        [(lambda x: 50.0, [1.0, 1e6], BLUE)],
        frame=pymupdf.Rect(100, 80, 400, 280),
        grid=True,
        minor_grid=True,
    )
    lower = PlotSpec(
        Axis([0, 100, 200, 300, 400, 500]),
        Axis([0, 50, 100]),
        [(lambda x: x / 5, [100.0, 300.0, 450.0], RED)],
        frame=pymupdf.Rect(111, 380, 411, 580),  # offset so the grid above lands near some labels (292 for 300)
        tick_marks=False,  # N97's grid is cut by its legend: no mark of its own near most labels
    )
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    draw_plot(page, upper)
    draw_plot(page, lower)
    doc.save(tmp_path / 'two.pdf')
    found = plots(read_pdf(tmp_path / 'two.pdf').page(1))
    (below,) = [p for p in found if p.frame.y0 > 300]
    (curve,) = below.curves
    assert curve.x == pytest.approx([100, 300, 450], abs=0.5)  # data units of x


def test_the_tick_values_are_the_label_values(tmp_path):
    spec = PlotSpec(Axis([0, 20, 40]), Axis([-1, 0, 1]), [(math.sin, XS[:5], RED)])
    plot = _one_plot(tmp_path, spec)
    assert sorted(v for _, v in plot.y.ticks) == [-1, 0, 1]


def test_minor_log_grid_lines_do_not_capture_a_decade_label(tmp_path):
    # Real sheets draw 2..9 x grid lines inside each decade; a label box center sits nearer a minor line than its own.
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([10, 100, 1000, 10000], log=True, power_labels=True, label_drop=4.0),
        [(lambda x: 10 ** (1 + x / 50), XS, RED)],
        grid=True,
        minor_grid=True,
        tick_marks=False,
    )
    plot = _one_plot(tmp_path, spec)
    for pos, value in plot.y.ticks:
        assert pos == pytest.approx(to_page(spec, 0, value)[1], abs=1e-3)  # points
    (curve,) = plot.curves
    assert np.log10(curve.y) == pytest.approx([1 + x / 50 for x in XS], abs=1e-3)


def test_a_frame_drawn_as_four_lines_and_a_drawn_minus_in_an_exponent(tmp_path):
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([0.01, 0.1, 1, 10], log=True, power_labels=True, vector_minus=True),
        [(lambda x: 10 ** (x / 50 - 2), XS, RED)],
        frame_as_lines=True,
    )
    plot = _one_plot(tmp_path, spec)
    assert sorted(v for _, v in plot.y.ticks) == pytest.approx([0.01, 0.1, 1, 10], rel=1e-12, abs=0)
    (curve,) = plot.curves
    assert np.log10(curve.y) == pytest.approx([x / 50 - 2 for x in XS], abs=1e-3)


def test_a_drawn_minus_before_a_plain_label_makes_it_negative(tmp_path):
    spec = PlotSpec(Axis([-50, 0, 50, 100], vector_minus=True), Axis([0, 50, 100]), [(lambda x: x / 2 + 25, XS, RED)])
    plot = _one_plot(tmp_path, spec)
    assert sorted(v for _, v in plot.x.ticks) == [-50, 0, 50, 100]
    (curve,) = plot.curves
    assert curve.x == pytest.approx(XS, abs=0.05)


def test_a_smaller_number_beside_the_y_axis_is_not_a_tick_label(tmp_path):
    # A unit's superscript ("kW/m3") sits where y labels sit, in a smaller size.
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)], stray=[('3', 90, 150, 5)])
    assert sorted(v for _, v in _one_plot(tmp_path, spec).y.ticks) == [0, 50, 100]


def test_grid_lines_cut_short_by_a_legend_are_not_curves(tmp_path):
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)], grid=True, grid_reach=0.75)
    assert [c.stroke for c in _one_plot(tmp_path, spec).curves] == [RED]


def test_grid_lines_drawn_in_pieces_around_labels_are_not_curves(tmp_path):
    """TDK ACT1210 p5: each grid line stops at every label set over the grid; its pieces came back as 47 curves.

    The control: a straight two-point data segment inside the frame, on no grid line, is still a curve.
    """
    curves = [(lambda x: x, XS, RED), (lambda _: 50, [20.0, 60.0], BLUE)]
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), curves, grid=True, grid_gaps=[(0.2, 0.3), (0.6, 0.7)])
    assert sorted(c.stroke for c in _one_plot(tmp_path, spec).curves) == sorted([RED, BLUE])


def test_a_broken_linear_axis_is_mapped_piecewise_at_its_scale_change(tmp_path):
    # -25..50 every 25 over the left half, 50..250 every 50 over the right: one straight line skews every value.
    x = Axis([-25, 0, 25, 50, 100, 150, 200, 250], at=[0, 1 / 6, 2 / 6, 3 / 6, 5 / 8, 6 / 8, 7 / 8, 1])
    xs = [-25.0, -10.0, 0.0, 30.0, 50.0, 75.0, 120.0, 250.0]
    spec = PlotSpec(x, Axis([0, 50, 100]), [(lambda v: v / 5 + 50, xs, RED)])
    (curve,) = _one_plot(tmp_path, spec).curves
    assert curve.x == pytest.approx(xs, abs=0.05)  # data units of x


def test_a_label_off_the_tick_row_or_outside_the_frame_is_not_a_tick(tmp_path):
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([0, 50, 100]),
        [(lambda x: x, XS, RED)],
        stray=[('7', 250, 322, 8), ('400', 404, 312, 8), ('9', 72, 180, 8)],  # below the row, past x1, off the column
    )
    plot = _one_plot(tmp_path, spec)
    assert sorted(v for _, v in plot.x.ticks) == [0, 50, 100]
    assert sorted(v for _, v in plot.y.ticks) == [0, 50, 100]
    (curve,) = plot.curves
    assert curve.x == pytest.approx(XS, abs=0.01)


def test_ticks_that_are_not_monotone_along_the_axis_are_refused(tmp_path):
    spec = PlotSpec(Axis([0, 50, 100], labels=['0', '100', '50']), Axis([0, 50, 100]), [(lambda x: x, XS, RED)])
    doc = read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec))
    with pytest.raises(ValueError, match='monotone'):
        plots(doc.page(1))


def test_a_minus_set_as_its_own_span_makes_the_label_negative(tmp_path):
    spec = PlotSpec(
        Axis([-25, 0, 25, 50], span_minus=True),
        Axis([-100, -50, 0, 50], span_minus=True),
        [(lambda x: 2 * x - 50, [-25.0, 0.0, 50.0], RED)],
    )
    plot = _one_plot(tmp_path, spec)
    assert sorted(v for _, v in plot.x.ticks) == [-25, 0, 25, 50]
    assert sorted(v for _, v in plot.y.ticks) == [-100, -50, 0, 50]
    (curve,) = plot.curves
    assert curve.y == pytest.approx([-100, -50, 50], abs=0.05)  # data units of y


def test_a_curve_carries_its_dash_array_and_a_solid_one_none(tmp_path):
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([0, 50, 100]),
        [(lambda x: x, XS, RED), (lambda x: 100 - x, XS, BLUE, '[3 1.5] 0')],
    )
    by_color = {c.stroke: c for c in _one_plot(tmp_path, spec).curves}
    assert by_color[RED].dashes == ()
    assert by_color[BLUE].dashes == (3.0, 1.5)  # points: on, off


def test_fragments_meeting_end_to_end_in_one_style_are_one_curve(tmp_path):
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([0, 100, 200]),
        [(lambda x: 2 * x, XS, RED), (lambda x: 200 - x, XS, BLUE, '[3 1.5] 0')],
        fragments=4,
    )
    by_color = {c.stroke: c for c in _one_plot(tmp_path, spec).curves}
    assert set(by_color) == {RED, BLUE}
    assert sorted(by_color[RED].x) == pytest.approx(XS, abs=0.01)  # data units of x, each sample once
    assert by_color[RED].y == pytest.approx([2 * x for x in by_color[RED].x], abs=0.02)
    assert by_color[BLUE].dashes == (3.0, 1.5)


def test_fragments_of_different_styles_are_not_joined(tmp_path):
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([0, 50, 100]),
        [(lambda x: x, XS[:6], RED), (lambda x: x, XS[5:], RED, '[3 1.5] 0')],  # meet at x = 50
    )
    assert sorted(c.dashes for c in _one_plot(tmp_path, spec).curves) == [(), (3.0, 1.5)]


def test_a_short_sample_line_beside_a_label_is_a_legend_entry_not_a_curve(tmp_path):
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([0, 100, 200]),
        [(lambda x: x, XS, RED), (lambda x: 2 * x, XS, BLUE, '[3 1.5] 0')],
        legend=[('25 C', RED, None), ('100 C', BLUE, '[3 1.5] 0')],
    )
    plot = _one_plot(tmp_path, spec)
    assert sorted(c.stroke for c in plot.curves) == sorted([RED, BLUE])
    assert [(e.label, e.stroke, e.dashes) for e in plot.legend] == [('25 C', RED, ()), ('100 C', BLUE, (3.0, 1.5))]


def test_a_label_set_one_glyph_per_span_reads_as_one_number(tmp_path):
    """Handbook 2013 p99: ``250`` is three spans ``2``, ``5``, ``0`` abutting on one baseline -- one label."""
    spec = PlotSpec(Axis([0, 150, 250], glyph_spans=True), Axis([0, 50, 100]), [(lambda x: x / 5, [0.0, 250.0], RED)])
    plot = _one_plot(tmp_path, spec)
    assert sorted(v for _, v in plot.x.ticks) == [0, 150, 250]
    (curve,) = plot.curves
    assert curve.y == pytest.approx([0, 50], abs=0.05)  # data units of y


def test_a_drawn_minus_running_into_its_digits_box_still_makes_the_label_negative(tmp_path):
    """Handbook 2013 p126: the dash of ``-50`` ends 0.6 pt INSIDE the ``50`` span's box."""
    spec = PlotSpec(
        Axis([-50, 0, 50, 100], vector_minus=True, minus_gap=-0.6),
        Axis([0, 50, 100]),
        [(lambda x: x / 2 + 25, XS, RED)],
    )
    plot = _one_plot(tmp_path, spec)
    assert sorted(v for _, v in plot.x.ticks) == [-50, 0, 50, 100]


def test_an_exponent_minus_set_as_its_own_span_makes_the_power_negative(tmp_path):
    """Handbook 2013 p108: ``10`` then ``-`` then ``2``, the minus a span of its own -- 10^-2, not 10^2 or 10."""
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([0.01, 0.1, 1, 10], log=True, power_labels=True, span_minus=True),
        [(lambda x: 10 ** (x / 50 - 2), XS, RED)],
    )
    plot = _one_plot(tmp_path, spec)
    assert sorted(v for _, v in plot.y.ticks) == pytest.approx([0.01, 0.1, 1, 10], rel=1e-12, abs=0)


def test_an_underscore_minus_span_makes_a_label_and_a_power_negative(tmp_path):
    """TDK SIFERRIT N97 p3: ``10`` ``_`` ``2`` is 10^-2 and ``_`` ``60`` is -60, the minus an underscore of its own."""
    xs = [-60.0, -30.0, 0.0, 30.0, 60.0]
    spec = PlotSpec(
        Axis([-60, -20, 20, 60], span_minus=True, minus_glyph='_'),
        Axis([0.01, 0.1, 1, 10], log=True, power_labels=True, span_minus=True, minus_glyph='_'),
        [(lambda x: 10 ** (x / 40 - 0.5), xs, RED)],
    )
    plot = _one_plot(tmp_path, spec)
    assert sorted(v for _, v in plot.x.ticks) == [-60, -20, 20, 60]
    assert sorted(v for _, v in plot.y.ticks) == pytest.approx([0.01, 0.1, 1, 10], rel=1e-12, abs=0)


def test_a_bare_mantissa_between_power_of_ten_labels_is_that_multiple_of_the_decade_below(tmp_path):
    """TDK SIFERRIT N97 p4: ``10^0 5 10^1 5 10^2 5`` reads 1, 5, 10, 50, 100, 500 -- not a refusal, not 5 thrice."""
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([1, 5, 10, 50, 100, 500], log=True, power_labels=True),
        [(lambda x: 10 ** (x / 50), XS, RED)],
    )
    plot = _one_plot(tmp_path, spec)
    assert sorted(v for _, v in plot.y.ticks) == pytest.approx([1, 5, 10, 50, 100, 500], rel=1e-12, abs=0)
    (curve,) = plot.curves
    # decades; a quarter point on this frame (about 0.013 decade per point): the label boxes snap to the tick marks
    assert np.log10(curve.y) == pytest.approx([x / 50 for x in XS], abs=3e-3)


def test_a_bare_mantissa_past_a_missing_decade_label_reads_its_own_decade(tmp_path):
    """N97 p4 prints no 10^3: ``10^2 5 5 10^4`` reads 500 and 5000 by position, not 500 twice."""
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([1, 10, 100, 500, 5000, 10000], log=True, power_labels=True),
        [(lambda x: 10 ** (x / 25), XS, RED)],
    )
    plot = _one_plot(tmp_path, spec)
    assert sorted(v for _, v in plot.y.ticks) == pytest.approx([1, 10, 100, 500, 5000, 10000], rel=1e-12, abs=0)


def test_a_bare_digit_without_power_of_ten_labels_still_refuses_a_non_monotone_axis(tmp_path):
    """The planted control: ``1 5 10 5 100`` with no power labels is not a log axis to repair."""
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([1, 3, 10, 30, 100], log=True, labels=['1', '5', '10', '5', '100']),
        [(lambda x: 10 ** (x / 50), XS, RED)],
    )
    doc = read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec))
    with pytest.raises(ValueError, match='not monotone'):
        plots(doc.page(1))


def test_an_outlined_exponent_set_a_point_apart_is_still_the_power(tmp_path):
    """TDK SIFERRIT N97 p5: outlines carry no side bearing; ``10`` and ``1`` set 1 pt apart are 2.6 pt apart in ink."""
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([1, 10, 100, 1000], log=True, power_labels=True, exponent_gap=1.0),
        [(lambda x: 10 ** (x / 50), XS, RED)],
    )
    doc = read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec, outlined=True))
    (plot,) = plots(doc.page(1))
    assert sorted(v for _, v in plot.y.ticks) == pytest.approx([1, 10, 100, 1000], rel=1e-12, abs=0)


def test_a_non_uniform_axis_maps_linearly_between_each_pair_of_labeled_ticks(tmp_path):
    # 4S2F's B-H loop: -50..100 every 50 over 60 % of the axis, then 100, 500, 1000 over the rest.
    x = Axis([-50, 0, 50, 100, 500, 1000], at=[0, 0.2, 0.4, 0.6, 0.8, 1])
    xs = [-50.0, -20.0, 0.0, 70.0, 100.0, 300.0, 750.0, 1000.0]
    spec = PlotSpec(x, Axis([0, 50, 100]), [(lambda v: v / 20 + 50, xs, RED)])
    plot = _one_plot(tmp_path, spec)
    (curve,) = plot.curves
    assert curve.x == pytest.approx(xs, abs=0.05)  # data units of x
    assert len(plot.x.pieces) == 3  # 50 per fifth, 400 per fifth, 500 per fifth


def test_a_uniform_axis_still_reads_as_one_linear_piece(tmp_path):
    spec = PlotSpec(Axis([0, 20, 40, 60, 80, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)])
    plot = _one_plot(tmp_path, spec)
    assert (plot.x.scale, len(plot.x.pieces)) == ('linear', 1)


def test_a_log_axis_still_reads_as_one_log10_piece(tmp_path):
    spec = PlotSpec(Axis([1, 10, 100, 1000], log=True), Axis([0, 50, 100]), [(lambda x: x / 20, [1.0, 1000.0], RED)])
    plot = _one_plot(tmp_path, spec)
    assert (plot.x.scale, len(plot.x.pieces)) == ('log10', 1)


def test_labels_set_as_glyph_outlines_calibrate_the_axes(tmp_path):
    """4S2F p5 fig 4: every tick label is a filled glyph outline, no text -- the plot read as having no labels."""
    x = Axis([-50, 0, 50, 100, 500, 1000], at=[0, 0.2, 0.4, 0.6, 0.8, 1])
    xs = [-50.0, 0.0, 70.0, 300.0, 1000.0]
    spec = PlotSpec(x, Axis([0, 100, 200, 300, 400, 500]), [(lambda v: v / 4 + 200, xs, RED)])
    doc = read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec, outlined=True))
    assert not doc.page(1).spans  # the planted premise: nothing here is text
    (plot,) = plots(doc.page(1))
    assert sorted(v for _, v in plot.x.ticks) == [-50, 0, 50, 100, 500, 1000]
    assert sorted(v for _, v in plot.y.ticks) == [0, 100, 200, 300, 400, 500]
    (curve,) = plot.curves
    assert curve.x == pytest.approx(xs, abs=0.5)  # data units of x; a glyph box center is not its tick
    assert curve.y == pytest.approx([v / 4 + 200 for v in xs], abs=1.0)  # data units of y


def test_outlined_powers_of_ten_and_a_drawn_minus_read_as_their_values(tmp_path):
    """4S2F p5 fig 1: ``10`` and its raised exponent are outlines a hair apart; a drawn dash makes it negative."""
    spec = PlotSpec(
        Axis([-50, 0, 50, 100], vector_minus=True),
        Axis([0.01, 0.1, 1, 10, 100], log=True, power_labels=True, vector_minus=True),
        [(lambda x: 10 ** (x / 50), [-50.0, 0.0, 100.0], RED)],
    )
    doc = read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec, outlined=True))
    (plot,) = plots(doc.page(1))
    assert sorted(v for _, v in plot.x.ticks) == [-50, 0, 50, 100]
    assert sorted(v for _, v in plot.y.ticks) == pytest.approx([0.01, 0.1, 1, 10, 100], rel=1e-12, abs=0)
    (curve,) = plot.curves
    assert np.log10(curve.y) == pytest.approx([-1, 0, 2], abs=0.01)  # decades


def test_outlined_units_and_grades_read_as_text(tmp_path):
    """TDK SIFERRIT N96/N88: units, grades and legends are outlines; the letter-blind reader dropped every one."""
    words = ['mT', 'degC', 'N96', 'N88', 'kHz', 'oO0']
    stray = [(w, 450.0, 120.0 + 20 * k, 8.0) for k, w in enumerate(words)]
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)], stray=stray)
    page = read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec, outlined=True)).page(1)
    assert not page.spans  # the planted premise: nothing here is text
    text = outline_text(page)
    assert sorted(s.text for s in text) == sorted(words)  # tick labels are numbers, not text
    for span in text:
        assert span.provenance.bbox.x0 == pytest.approx(450.0, abs=1.5)  # points: the word's own ink


def test_an_outlined_legend_names_its_sample_line(tmp_path):
    legend = [('N96', RED, None), ('100mT', BLUE, None)]
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)], legend=legend)
    (plot,) = plots(read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec, outlined=True)).page(1))
    assert sorted(s.label for s in plot.legend) == ['100mT', 'N96']


def test_a_letter_the_reference_font_draws_as_another_is_refused_not_guessed(tmp_path):
    """``l`` and ``I`` are one bar in Helvetica: a word holding either is absent, never read as its twin."""
    stray = [('Il', 450.0, 120.0, 8.0), ('l', 450.0, 140.0, 8.0), ('mT', 450.0, 160.0, 8.0)]
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)], stray=stray)
    page = read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec, outlined=True)).page(1)
    assert [s.text for s in outline_text(page)] == ['mT']  # the control beside them still reads


@pytest.mark.parametrize('label', ['l00', '5l'])
def test_an_unreadable_outlined_tick_label_refuses_the_frame_by_name(tmp_path, label):
    """Older SIFERRIT sheets: a label the glyph reader cannot read was dropped and the axis fit from the rest."""
    spec = PlotSpec(Axis([0, 50, 100], labels=['0', '50', label]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)])
    page = read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec, outlined=True)).page(1)
    with pytest.raises(UnrecognizedFrame, match='unrecognized frame'):
        plots(page)


def test_an_outlined_unit_letter_in_place_of_a_tick_label_is_no_label(tmp_path):
    """TDK ACT1210 p6 sets ``°C`` where the 140 label belongs: its lone ``C``, a ``c`` by shape, refused the frame."""
    spec = PlotSpec(Axis([0, 50, 100], labels=['0', 'C', '100']), Axis([0, 50, 100]), [(lambda x: x, XS, RED)])
    (plot,) = plots(read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec, outlined=True)).page(1))
    assert sorted(v for _, v in plot.x.ticks) == [0, 100]


def test_a_tick_drawn_as_a_bar_beside_the_corner_label_is_the_axis_not_the_labels_glyph(tmp_path):
    """Ticks drawn as filled bars: the x axis's first one stands beside the y axis's ``0`` as close as a glyph would,
    and read with it as a mark it made the ``0`` no number, refusing the frame."""
    spec = PlotSpec(
        Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)], filled_ticks=True, y_label_gap=2.0
    )
    (plot,) = plots(read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec, outlined=True)).page(1))
    assert sorted(v for _, v in plot.y.ticks) == [0, 50, 100]
    assert sorted(v for _, v in plot.x.ticks) == [0, 50, 100]


def test_a_bar_beside_the_corner_label_off_the_frame_is_still_the_labels_and_refuses(tmp_path):
    """The planted wrong truth: a bar the size of a tick but standing off the frame's side is no tick of it."""
    thick, long = TICK_BAR
    left = FRAME.x0 - 2.0  # beyond EDGE_TOL of the frame's side, between it and the label
    bar = (left - thick / 2, FRAME.y1 - long, left + thick / 2, FRAME.y1)
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([0, 50, 100]),
        [(lambda x: x, XS, RED)],
        tick_marks=False,
        y_label_gap=3.2,
        bars=[bar],
    )
    with pytest.raises(UnrecognizedFrame, match='unrecognized frame'):
        plots(read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec, outlined=True)).page(1))


def test_a_recognized_outlined_frame_still_reads_beside_an_outlined_axis_title(tmp_path):
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)], stray=[('Il', 240.0, 325.0, 8.0)])
    page = read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec, outlined=True)).page(1)
    (plot,) = plots(page)  # an unreadable word below the label row is a title, not a label
    assert sorted(v for _, v in plot.x.ticks) == [0, 50, 100]


def test_outlined_lowercase_words_dotted_letters_and_primes_read_as_text(tmp_path):
    """TDK legends and drawings: ``max.``, ``min.`` (an ``i``'s dot is its own fill) and ``µ'``/``µ''`` were absent."""
    mu = chr(0xB5)
    words = ['max.', 'min.', mu + "'", mu + "''", 'mT']
    stray = [(w, 450.0, 120.0 + 20 * k, 8.0) for k, w in enumerate(words)]
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)], stray=stray)
    page = read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec, outlined=True)).page(1)
    assert sorted(s.text for s in outline_text(page)) == sorted(words)


def test_an_outlined_word_is_read_at_its_own_scale_and_a_lone_letter_by_shape_alone(tmp_path):
    """``ox`` tops at the x-height and ``OX`` at the ascent; a lone ``x`` has no baseline to tell ``x`` from ``X``."""
    stray = [('ox', 450.0, 120.0, 8.0), ('OX', 450.0, 140.0, 8.0), ('x', 450.0, 160.0, 8.0), ('B', 450.0, 180.0, 8.0)]
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)], stray=stray)
    page = read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec, outlined=True)).page(1)
    assert sorted(s.text for s in outline_text(page)) == ['B', 'OX', 'ox']


def test_an_outlined_word_of_one_shape_at_either_scale_is_refused(tmp_path):
    """``xx`` and ``zz`` draw the same shapes as ``XX`` and ``ZZ``: nothing tells their scale, so neither is read;
    ``max.`` is read at the x-height, its ``m`` and ``a`` lying far from their place at the ascent."""
    stray = [('xx', 450.0, 120.0, 8.0), ('ZZ', 450.0, 140.0, 8.0), ('max.', 450.0, 160.0, 8.0)]
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)], stray=stray)
    page = read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec, outlined=True)).page(1)
    assert [s.text for s in outline_text(page)] == ['max.']


def test_an_outlined_number_before_min_or_max_is_one_bound_span(tmp_path):
    """TDK E-core drawings: a window span set ``12.5 min.`` is a lower bound, not a bare number beside a word."""
    stray = [('12.5', 420.0, 400.0, 8.0), ('min.', 440.0, 400.0, 8.0), ('3', 420.0, 430.0, 8.0)]
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)], stray=stray)
    page = read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec, outlined=True)).page(1)
    (span,) = outline_text(page)  # the lone 3 stays a number
    assert span.text == '12.5 min.'
    assert bound(span.text) == ('min', 12.5)


def test_a_curve_drawn_past_its_frame_is_read_inside_it(tmp_path):
    """DMEGC: curves are drawn past the frame and clipped there; a curve with any point outside was dropped whole."""
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: 1.5 * x - 25, XS, RED)])
    (curve,) = _one_plot(tmp_path, spec).curves
    assert curve.y == pytest.approx(1.5 * curve.x - 25, abs=0.02)  # data units of y
    assert curve.x.min() == pytest.approx(50 / 3, abs=0.05)  # data units of x: where it enters at y = 0
    assert curve.x.max() == pytest.approx(250 / 3, abs=0.05)  # and leaves at y = 100


@pytest.mark.parametrize('grid', [False, True])
def test_axes_drawn_through_the_corner_still_frame_the_plot(tmp_path, grid):
    """Axes that run on past the origin (an outward tick at the corner) meet nowhere at their ends.

    With a grid, the grid lines cross the axes near the corner too: the lowest and leftmost crossing lines frame it.
    """
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)], overhang=6.0, grid=grid)
    (plot,) = _one_plot_list(tmp_path, spec)
    assert tuple(plot.frame) == pytest.approx((100, 100, 400, 300), abs=0.5)  # points: not a grid line's frame
    (curve,) = plot.curves
    assert curve.y == pytest.approx(curve.x, abs=0.05)  # data units of y


def _one_plot_list(tmp_path, spec):
    return plots(read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec)).page(1))


def test_a_page_whose_every_labeled_frame_fails_to_read_raises_naming_the_page_and_frame(tmp_path):
    """SIFERRIT N72 p3: a frame with one readable x label read as no plot and raised nothing."""
    spec = PlotSpec(Axis([0, 50, 100], labels=['', '50', '']), Axis([0, 50, 100]), [(lambda x: x, XS, RED)])
    doc = read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec))
    with pytest.raises(UnreadFrame, match=r'page 1: .*\(100\.0, 100\.0, 400\.0, 300\.0\)'):
        plots(doc.page(1))


def test_a_readable_frame_beside_an_unreadable_one_is_still_returned(tmp_path):
    """The control: the refusal is for a page that reads NO plot, not for a stray box beside one that reads."""
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)])
    doc = pymupdf.open(plot_pdf(tmp_path / 'plot.pdf', spec))
    doc[0].draw_rect(pymupdf.Rect(450, 400, 550, 500), color=(0, 0, 0), width=0.8)
    doc[0].insert_text((440, 503), '7', fontname='helv', fontsize=8)  # one label: the box reads as no plot
    doc.save(tmp_path / 'two.pdf')
    (plot,) = plots(read_pdf(tmp_path / 'two.pdf').page(1))
    assert tuple(plot.frame) == pytest.approx((100, 100, 400, 300), abs=0.5)  # points


def _with_stroke(tmp_path, spec, points):
    doc = pymupdf.open(plot_pdf(tmp_path / 'plot.pdf', spec))
    doc[0].draw_polyline(points, color=BLUE, width=1.0)
    doc.save(tmp_path / 'stroked.pdf')
    return read_pdf(tmp_path / 'stroked.pdf').page(1)


def _left_of_50(spec):
    return to_page(spec, 50, 0)[0] - pymupdf.get_text_length('50', fontname='helv', fontsize=8) / 2


def test_a_curve_stroke_running_flat_into_a_tick_label_is_not_its_minus(tmp_path):
    """SIFERRIT N48 p3, DMEGC dmr96a/dmr52w: a curve continuing past the frame crossed the label row.

    Its short flat segments ending just left of ``50`` were read as a minus, so the axis read 0, -50, 100.
    """
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)])
    x0 = _left_of_50(spec)
    stroke = [(x0 - 60, 250.0), (x0 - 30, 309.0), *((x0 - 30 + 2 * k, 309.0) for k in range(15))]
    plot = plots(_with_stroke(tmp_path, spec, stroke))[0]
    assert sorted(v for _, v in plot.x.ticks) == [0, 50, 100]


def test_a_lone_short_stroke_before_a_tick_label_is_still_its_minus(tmp_path):
    """The control: a minus drawn as a path of its own still negates the label the curve stroke must not."""
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)])
    x0 = _left_of_50(spec)
    with pytest.raises(ValueError, match='monotone'):
        plots(_with_stroke(tmp_path, spec, [(x0 - 3.5, 309.0), (x0 - 1.0, 309.0)]))


def _with_multiplier(tmp_path, spec, cy):
    """``spec`` with a ``10^-6`` set right-aligned under the top y label at ``cy``, as TDK SIFERRIT N48 p3 does."""
    from tests.synthetic import _power_label  # noqa: PLC0415 -- the synthetic power-label drawing

    doc = pymupdf.open(plot_pdf(tmp_path / 'plot.pdf', spec))
    _power_label(doc[0], 1e-6, spec.frame.x0 - 4, cy, vector_minus=False, span_minus=True, minus_glyph='_')
    doc.save(tmp_path / 'multiplied.pdf')
    return read_pdf(tmp_path / 'multiplied.pdf').page(1)


def test_a_power_of_ten_stacked_under_the_end_label_scales_the_axis(tmp_path):
    """SIFERRIT N48 p3: ``250`` over ``10^-6`` read as two ticks, so the axis read [250, 1e-06, 50, 0, -50]."""
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)], grid=True)
    (plot,) = plots(_with_multiplier(tmp_path, spec, spec.frame.y0 + 10))
    assert sorted(v for _, v in plot.y.ticks) == pytest.approx([0, 50e-6, 100e-6], rel=1e-9, abs=1e-12)
    (curve,) = plot.curves
    assert curve.y == pytest.approx(curve.x * 1e-6, abs=1e-8)  # data units of y: the axis is in 10^-6


def test_a_power_of_ten_between_two_labels_is_a_tick_not_a_multiplier(tmp_path):
    """The control: a lone power label set between labels, not stacked at the end, stays a tick and is refused."""
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)], grid=True)
    with pytest.raises(ValueError, match='monotone'):
        plots(_with_multiplier(tmp_path, spec, to_page(spec, 0, 75)[1]))


def _outlined_with(tmp_path, spec, draw):
    doc = pymupdf.open(plot_pdf(tmp_path / 'plot.pdf', spec, outlined=True))
    draw(doc[0])
    doc.save(tmp_path / 'drawn.pdf')
    return read_pdf(tmp_path / 'drawn.pdf').page(1)


def _log_grid(**kwargs):
    """A log y axis 1..100 with a minor grid, so a word anywhere in the label column sits on a grid line."""
    return PlotSpec(
        Axis([0, 50, 100]), Axis([1, 10, 100], log=True), [(lambda x: 1 + x, XS, RED)], minor_grid=True, **kwargs
    )


def _arrow(page, cx, apex):
    """An axis-title arrow: a filled head 3.8 x 9.5 points over a hairline shaft, as SIFERRIT N48 p4 draws it."""
    shape = page.new_shape()
    shape.draw_polyline([(cx + 0.15, apex), (cx + 1.9, apex + 9.5), (cx - 1.9, apex + 9.5), (cx - 0.15, apex)])
    shape.finish(fill=(0, 0, 0), color=None, closePath=True)
    shape.commit()
    page.draw_line((cx, apex + 8.2), (cx, apex + 28), color=(0, 0, 0), width=0.3)


def test_an_outlined_axis_title_arrowhead_in_the_label_column_is_no_tick_label(tmp_path):
    """SIFERRIT N48 p4: the y title's filled arrowhead read as a glyph of no digit, refusing the frame."""
    (plot,) = plots(_outlined_with(tmp_path, _log_grid(), lambda page: _arrow(page, 89.0, 135.0)))
    assert sorted(v for _, v in plot.y.ticks) == [1, 10, 100]


def test_an_outlined_ohm_sign_in_the_label_column_is_a_unit_not_a_label(tmp_path):
    """TDK impedance figures set ``Ω`` under a log y axis' top label, on a minor grid line: it refused the frame."""
    page = read_pdf(plot_pdf(tmp_path / 'plot.pdf', _log_grid(stray=[('Ω', 85.0, 143.0, 8.0)]), outlined=True)).page(1)
    (plot,) = plots(page)
    assert sorted(v for _, v in plot.y.ticks) == [1, 10, 100]
    assert [s.text for s in outline_text(page)] == ['Ω']


def test_an_unreadable_outlined_word_in_the_label_column_still_refuses(tmp_path):
    """The control: a real glyph the reader cannot read where the arrowhead sat still refuses the frame."""
    page = read_pdf(plot_pdf(tmp_path / 'plot.pdf', _log_grid(stray=[('Il', 85.0, 143.0, 8.0)]), outlined=True)).page(1)
    with pytest.raises(UnrecognizedFrame, match='unrecognized frame'):
        plots(page)


#: A stroked glyph of no stroke-font character, a label high (7 points): what a lettered label the reader lacks is.
SPIRAL = [(0, 0), (1, 0), (1, 1), (-1, 1), (-1, -1.5), (2, -1.5), (2, 3.5), (-2, 3.5), (-2, -3.5), (2, -3.5)]


def _spiral(page, x, y):
    page.draw_polyline([(x + dx, y + dy) for dx, dy in SPIRAL], color=(0, 0, 0), width=0.4)


def _stroked_digits(page, spec, *, where='labels'):
    """A stroked glyph of no stroke-font character (:data:`SPIRAL`) at each tick label's place."""
    f = spec.frame
    places = [(to_page(spec, v, 0)[0], f.y1 + 10) for v in spec.x.ticks]
    places += [(f.x0 - 8, to_page(spec, 0, v)[1]) for v in spec.y.ticks]
    if where == 'away':
        places = [(x + 150, y - 300) for x, y in places[:1]]
    for x, y in places:
        _spiral(page, x, y)


def _stroked_lettered(tmp_path, where):
    blank = ['', '', '']
    spec = PlotSpec(Axis([0, 50, 100], labels=blank), Axis([0, 50, 100], labels=blank), [(lambda x: x, XS, RED)])
    doc = pymupdf.open(plot_pdf(tmp_path / 'plot.pdf', spec))
    _stroked_digits(doc[0], spec, where=where)
    doc.save(tmp_path / 'stroked.pdf')
    return read_pdf(tmp_path / 'stroked.pdf').page(1)


def test_tick_labels_drawn_as_stroked_lettering_refuse_the_frame_by_name(tmp_path):
    """Stroke-font labels of characters the font lacks read as nothing: the frame is refused by name, not empty."""
    with pytest.raises(UnrecognizedFrame, match=r'stroked lines .*: \(100\.0, 100\.0, 400\.0, 300\.0\)'):
        plots(_stroked_lettered(tmp_path, 'labels'))


def test_a_stroked_mark_away_from_the_label_band_refuses_nothing(tmp_path):
    """The control: a frame with no labels and no lettering beside it is still no plot, not a refusal."""
    assert plots(_stroked_lettered(tmp_path, 'away')) == []


@pytest.mark.parametrize('gap', [1.8, 3.0])
def test_a_text_exponent_set_apart_from_its_ten_is_still_the_power(tmp_path, gap):
    """SIFERRIT N48 p4: ``10`` and a raised ``1`` 1.8 pt apart in text read as three 10s, a non-monotone axis."""
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([1, 10, 100, 1000], log=True, power_labels=True, exponent_gap=gap),
        [(lambda x: 10 ** (x / 50), XS, RED)],
    )
    (plot,) = plots(read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec)).page(1))
    assert sorted(v for _, v in plot.y.ticks) == pytest.approx([1, 10, 100, 1000], rel=1e-12, abs=0)


def test_a_small_number_a_word_gap_past_a_ten_is_not_its_exponent(tmp_path):
    """The control: a smaller raised number farther than a word gap from ``10`` is no power; the axis stays 10."""
    spec = PlotSpec(
        Axis([0, 50, 100]), Axis([0, 5, 10]), [(lambda x: x / 10, XS, RED)], stray=[('3', 104.0, 97.0, 5.0)]
    )
    plot = _one_plot(tmp_path, spec)
    assert sorted(v for _, v in plot.y.ticks) == [0, 5, 10]


def test_a_readable_frame_beside_a_stroke_lettered_one_is_still_returned(tmp_path):
    """SIFERRIT N91 p6: one stroke-lettered inset must not refuse the page's readable plots; it is skipped."""
    blank = ['', '', '']
    lettered = PlotSpec(
        Axis([0, 50, 100], labels=blank),
        Axis([0, 50, 100], labels=blank),
        [(lambda x: x, XS, RED)],
        frame=pymupdf.Rect(100, 450, 400, 650),
    )
    readable = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)])
    doc = pymupdf.open(plot_pdf(tmp_path / 'plot.pdf', readable))
    draw_plot(doc[0], lettered)
    _stroked_digits(doc[0], lettered)
    doc.save(tmp_path / 'both.pdf')
    (plot,) = plots(read_pdf(tmp_path / 'both.pdf').page(1))
    assert tuple(plot.frame) == pytest.approx((100, 100, 400, 300), abs=0.5)  # points


def _stroke_plot(x_labels=None, **kwargs):
    return PlotSpec(
        Axis([-60, 0, 100, 200], labels=x_labels),
        Axis([1, 10, 100, 1000], log=True, power_labels=True),
        [(lambda x: 10 ** ((x + 60) / 100), XS_WIDE, RED)],
        stroke_font=True,
        **kwargs,
    )


XS_WIDE = [float(x) for x in range(-60, 201, 20)]


def _stroke_page(tmp_path, spec, draw=None):
    doc = pymupdf.open(plot_pdf(tmp_path / 'plot.pdf', spec))
    if draw is not None:
        draw(doc[0])
    doc.save(tmp_path / 'lettered.pdf')
    return read_pdf(tmp_path / 'lettered.pdf').page(1)


def test_tick_labels_in_the_stroke_font_calibrate_the_axes(tmp_path):
    """SIFERRIT N27/N30/N41/N72 letter every label as stroked polylines: a minus, digits and raised exponents read."""
    (plot,) = plots(_stroke_page(tmp_path, _stroke_plot()))
    assert sorted(v for _, v in plot.x.ticks) == [-60, 0, 100, 200]
    assert sorted(v for _, v in plot.y.ticks) == pytest.approx([1, 10, 100, 1000], rel=1e-12, abs=0)
    (curve,) = plot.curves
    assert curve.y == pytest.approx(10 ** ((curve.x + 60) / 100), rel=0.01)  # data units of y


def test_an_unreadable_stroked_tick_label_among_read_ones_refuses_the_frame(tmp_path):
    """The control: a label-sized stroked glyph of no character on a tick, among read labels, refuses the frame."""
    spec = _stroke_plot(x_labels=['-60', '0', '', '200'])
    x, _ = to_page(spec, 100, 1)
    with pytest.raises(UnrecognizedFrame, match='read as no number or word'):
        plots(_stroke_page(tmp_path, spec, lambda page: _spiral(page, x, spec.frame.y1 + 10)))


def test_a_small_unread_stroked_mark_on_the_label_row_refuses_nothing(tmp_path):
    """SIFERRIT N88 p6, N96 p3/p5: the stroked ring of a degree sign on a tick of the label row refused the page."""
    spec = PlotSpec(Axis([0, 50, 100], labels=['0', '', '100']), Axis([0, 50, 100]), [(lambda x: x, XS, RED)])
    x, _ = to_page(spec, 50, 0)
    ring = [(x + 1.1 * math.cos(k * math.pi / 8), 307.0 + 1.1 * math.sin(k * math.pi / 8)) for k in range(17)]
    (plot,) = plots(_stroke_page(tmp_path, spec, lambda page: page.draw_polyline(ring, color=(0, 0, 0), width=0.4)))
    assert sorted(v for _, v in plot.x.ticks) == [0, 100]


def _hatched_wedge(page, cx, top):
    """An arrowhead pointing up, its outline and a zigzag filling it stroked in hairlines (SIFERRIT N22 p3)."""
    base = top + 8.4
    page.draw_polyline([(cx, top), (cx + 1.9, base), (cx - 1.9, base), (cx, top)], color=(0, 0, 0), width=0.4)
    zigzag = []
    for k in range(13):
        x = cx - 1.8 + 0.3 * k
        edge = top + 8.4 * abs(x - cx) / 1.9
        zigzag += [(x, base), (x, edge)] if k % 2 else [(x, edge), (x, base)]
    page.draw_polyline(zigzag, color=(0, 0, 0), width=0.4)


def _left_of_power(spec, value):
    """Where the stroke-font ``10`` of the power label ``value`` starts, and that label's height on the page."""
    from tests.synthetic import STROKE_HEIGHT, stroke_width  # noqa: PLC0415 -- the stroke-font metrics

    exp = str(round(math.log10(value)))
    left = spec.frame.x0 - 4 - stroke_width('10') - 1.5 - stroke_width(exp, STROKE_HEIGHT * 0.8)
    return left, to_page(spec, 0, value)[1]


def test_a_hatched_arrowhead_beside_a_stroked_label_is_no_glyph_of_it(tmp_path):
    """SIFERRIT N22 p3: the y title's hatched arrowhead joined the ``300`` beside it into one word read as nothing."""
    spec = _stroke_plot()
    left, y = _left_of_power(spec, 100)
    (plot,) = plots(_stroke_page(tmp_path, spec, lambda page: _hatched_wedge(page, left - 1.2 - 1.9, y - 4.2)))
    assert sorted(v for _, v in plot.y.ticks) == pytest.approx([1, 10, 100, 1000], rel=1e-12, abs=0)


def test_a_stroked_glyph_of_no_character_beside_a_stroked_label_still_refuses(tmp_path):
    """The control: where the arrowhead sat, a glyph that is no wedge and reads as nothing keeps the word unread."""
    spec = _stroke_plot()
    left, y = _left_of_power(spec, 100)
    with pytest.raises(UnrecognizedFrame, match='read as no number or word'):
        plots(_stroke_page(tmp_path, spec, lambda page: _spiral(page, left - 1.2 - 2.0, y)))


def test_a_stroked_letter_on_the_label_row_is_no_tick_label(tmp_path):
    """SIFERRIT N22 p3: the ``C`` of ``°C`` sits on the label row between 100 and 160; a unit is no tick label.

    The reading that made N22's ``C`` a ``0`` is refused in ``tests/unit/test_glyphs.py`` (a letter nearer than any
    digit); here the page path is held to it.
    """
    from tests.synthetic import stroke_text  # noqa: PLC0415 -- the stroke-font drawing

    spec = _stroke_plot()
    x, _ = to_page(spec, 150, 1)
    (plot,) = plots(_stroke_page(tmp_path, spec, lambda page: stroke_text(page, 'C', x, spec.frame.y1 + 13.5)))
    assert sorted(v for _, v in plot.x.ticks) == [-60, 0, 100, 200]


def test_a_stroked_zero_on_the_label_row_is_a_label(tmp_path):
    """The control: a ``0`` where the ``C`` sat is a tick label, and the axis it breaks is refused as not monotone."""
    from tests.synthetic import stroke_text  # noqa: PLC0415 -- the stroke-font drawing

    spec = _stroke_plot()
    x, _ = to_page(spec, 150, 1)
    with pytest.raises(ValueError, match='monotone'):
        plots(_stroke_page(tmp_path, spec, lambda page: stroke_text(page, '0', x, spec.frame.y1 + 13.5)))


def test_stroke_font_lettering_inside_a_frame_is_no_curve(tmp_path):
    """SIFERRIT N27 p5: ``300 mT`` lettered inside the frame came back as 69 curves, one per hairline fragment."""
    from tests.synthetic import stroke_text  # noqa: PLC0415 -- the stroke-font drawing

    spec = _stroke_plot()
    (plot,) = plots(_stroke_page(tmp_path, spec, lambda page: stroke_text(page, '300mT', 300.0, 280.0)))
    assert [c.stroke for c in plot.curves] == [RED]


def test_an_unread_stroke_inside_a_frame_is_still_a_curve(tmp_path):
    """The control: only lettering that READS is withheld; a stroked glyph of no character stays a curve."""
    spec = _stroke_plot()
    (plot,) = plots(_stroke_page(tmp_path, spec, lambda page: _spiral(page, 300.0, 280.0)))
    assert sorted(len(c.x) for c in plot.curves) == sorted([len(XS_WIDE), len(SPIRAL)])


@pytest.mark.parametrize('title', ['Initial permeability', 'PFe', 'Induction (T)'])
def test_a_rotated_outlined_y_title_in_the_label_column_is_no_tick_label(tmp_path, title):
    """Issue 30 (Proterial hj-b3-e p18/p41, VITROPERM Fig. 2, ATM B-P): a y title set rotated, as glyph outlines,
    in the column where the y tick labels sit, was taken for a tick label and refused the frame.
    """
    y = Axis([0, 250, 500, 750, 1000])
    label_left = FRAME.x0 - 4 - pymupdf.get_text_length('1000', fontname='helv', fontsize=8)
    planted = (
        title,
        label_left + 3,
        262.0,
        6.0,
    )  # reads upward across the 250 tick, left of its label, inside the labels' column
    titled = PlotSpec(Axis([0, 50, 100]), y, [(lambda x: x, XS, RED)], y_title=planted)
    control = PlotSpec(Axis([0, 50, 100]), y, [(lambda x: x, XS, RED)])
    read = [
        plots(read_pdf(plot_pdf(tmp_path / f'{k}.pdf', spec, outlined=True)).page(1))
        for k, spec in enumerate((titled, control))
    ]
    (plot,), (bare,) = read
    assert sorted(v for _, v in plot.y.ticks) == [0, 250, 500, 750, 1000]
    assert plot.y.ticks == bare.y.ticks  # the title removed gives the same ticks


BLACK = (0.0, 0.0, 0.0)
WHITE = (1.0, 1.0, 1.0)
DOTS = [(10.0, 30.0), (40.0, 55.0), (70.0, 62.0), (90.0, 80.0)]
TRIANGLES = [(20.0, 15.0), (50.0, 25.0), (80.0, 45.0)]
#: A filled frame of 0..100 on both axes over `FRAME`: 3 points per x unit, 2 per y unit.
PERCENT = Axis([0, 20, 40, 60, 80, 100])


def _marker_spec(**kwargs):
    return PlotSpec(
        PERCENT,
        PERCENT,
        filled_frame=True,
        tick_marks=False,
        grid=True,
        **{'markers': [('\u25cf', DOTS, BLACK), ('\u25b2', TRIANGLES, RED)], **kwargs},
    )


def _page_with(tmp_path, spec, draw):
    """``spec`` drawn on a page, then ``draw(page)`` over it; the page read back."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    draw_plot(page, spec)
    draw(page)
    doc.save(tmp_path / 'marks.pdf')
    return read_pdf(tmp_path / 'marks.pdf').page(1)


def test_a_frame_drawn_as_a_filled_rectangle_is_a_plot(tmp_path):
    plot = _one_plot(tmp_path, _marker_spec(markers=[], curves=[(lambda x: x / 2, XS, BLUE)]))
    assert tuple(plot.frame) == pytest.approx(tuple(FRAME), abs=0.01)  # points
    (curve,) = plot.curves
    assert curve.y == pytest.approx([x / 2 for x in XS], abs=0.05)  # data units of y


def _filled_shape_page(tmp_path, corners):
    """A filled, unstroked shape of ``corners`` with tick labels at `FRAME`'s sides and a curve inside: no grid."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.draw_polyline(corners, color=None, fill=(0.95, 0.95, 0.95), width=0, closePath=True)
    spec = PlotSpec(PERCENT, PERCENT)
    for v in PERCENT.ticks:
        px, py = to_page(spec, v, v)
        page.insert_text((px - 4, FRAME.y1 + 10), str(v), fontname='helv', fontsize=8)
        page.insert_text((FRAME.x0 - 16, py + 3), str(v), fontname='helv', fontsize=8)
    page.draw_polyline([to_page(spec, x, x / 2) for x in XS], color=BLUE, width=1.0)
    doc.save(tmp_path / 'shape.pdf')
    return read_pdf(tmp_path / 'shape.pdf').page(1)


@pytest.mark.parametrize(
    ('corners', 'frames'),
    [
        ([FRAME.bl, FRAME.br, FRAME.tr, FRAME.tl], 1),
        ([FRAME.bl, FRAME.br, FRAME.tr, FRAME.tl, FRAME.bl], 1),  # closed by a line back to its start, too
        ([pymupdf.Point(FRAME.x0 + 10, FRAME.y1), FRAME.br, FRAME.tr, FRAME.tl], 0),  # planted: a corner off its box
    ],
)
def test_only_a_filled_rectangle_frames_a_plot_not_a_filled_shape_its_box_would(tmp_path, corners, frames):
    assert len(plots(_filled_shape_page(tmp_path, corners))) == frames


def test_marker_glyphs_read_as_points_one_series_per_glyph_and_fill(tmp_path):
    plot = _one_plot(tmp_path, _marker_spec())
    series = {(m.glyph, m.fill): m for m in plot.markers}
    assert set(series) == {('\u25cf', BLACK), ('\u25b2', RED)}
    dots, triangles = series['\u25cf', BLACK], series['\u25b2', RED]
    # The planted centers are the glyphs' ink, measured on a rendered pixmap; the reader places a glyph at its font
    # box's center, which here sits within 0.17 pt of the ink (0.09 data units).
    assert np.column_stack([dots.x, dots.y]) == pytest.approx(np.array(DOTS), abs=0.15)  # data units
    assert np.column_stack([triangles.x, triangles.y]) == pytest.approx(np.array(TRIANGLES), abs=0.15)
    assert dots.size == pytest.approx(mark_box_height(), abs=0.05)  # points: the font box, not the ink (2.2)
    assert dots.label is None
    assert dots.provenance.page == 1
    assert plot.curves == ()


def test_a_white_glyph_is_an_open_marker_its_own_series(tmp_path):
    spec = _marker_spec()

    def open_dot(page):
        center = to_page(spec, 30, 90)
        draw_mark(page, '\u25cf', *center, WHITE)
        page.draw_circle(center, 1.8, color=BLACK, width=0.5)  # the outline the white fill sits in

    (plot,) = plots(_page_with(tmp_path, spec, open_dot))
    series = {m.fill: m for m in plot.markers if m.glyph == '\u25cf'}
    assert len(series[BLACK].x) == len(DOTS)
    assert np.column_stack([series[WHITE].x, series[WHITE].y]) == pytest.approx(np.array([[30, 90]]), abs=0.15)


def test_curves_through_markers_split_one_glyph_into_series(tmp_path):
    upper, lower = [(10.0, 70.0), (50.0, 80.0), (90.0, 90.0)], [(10.0, 20.0), (50.0, 30.0), (90.0, 35.0)]
    ax, ay = to_page(PlotSpec(PERCENT, PERCENT), 90, 90)
    spec = _marker_spec(markers=[('\u25cf', upper + lower, BLACK)], stray=[('annot', ax + 3, ay + 2, 8)])

    def lines(page):
        for line in (upper, lower):
            page.draw_polyline([to_page(spec, x, y) for x, y in line], color=BLACK, width=0.6)

    (plot,) = plots(_page_with(tmp_path, spec, lines))
    got = sorted(np.round(np.column_stack([m.x, m.y])).tolist() for m in plot.markers)
    # the dot at (90, 90) beside the annotation is a curve's end, not a legend entry
    assert got == [[list(p) for p in lower], [list(p) for p in upper]]
    assert all(m.label is None for m in plot.markers)


def test_a_marker_glyph_beside_a_label_is_the_series_legend_not_a_point(tmp_path):
    plot = _one_plot(tmp_path, _marker_spec(marker_legend=[('\u25b2', 'DAC (50HRC)', RED)]))
    (triangles,) = [m for m in plot.markers if m.glyph == '\u25b2']
    assert triangles.label == 'DAC (50HRC)'
    assert len(triangles.x) == len(TRIANGLES)


def test_marker_glyphs_without_a_plot_or_outside_the_frame_are_not_points(tmp_path):
    """The planted negative: bullets and symbols set as text are not data, on a plain page or below a plot."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    for k, glyph in enumerate('\u25cf\u25b2\u25a0'):
        draw_mark(page, glyph, 80, 100 + 20 * k, BLACK)
        page.insert_text((90, 102 + 20 * k), f'item {k} 12 34', fontname='helv', fontsize=8)
    for k in range(4):
        draw_mark(page, '\u25cf', 100 + 40 * k, 200 + 15 * k, BLACK)  # a scatter of glyphs with no frame or ticks
    plot_page = doc.new_page(width=612, height=792)
    draw_plot(plot_page, _marker_spec())
    draw_mark(plot_page, '\u25cf', 150, 400, BLACK)  # a bullet below the plot, past its labels
    doc.save(tmp_path / 'n.pdf')
    pdf = read_pdf(tmp_path / 'n.pdf')
    assert plots(pdf.page(1)) == []
    (plot,) = plots(pdf.page(2))
    (dots,) = [m for m in plot.markers if m.glyph == '\u25cf']
    assert len(dots.x) == len(DOTS)


def test_marker_glyphs_joined_into_one_span_refuse_the_frame(tmp_path):
    """Two dots set side by side on one baseline read as one span, whose glyphs' places are not stated: refused."""
    spec = _marker_spec()

    def pair(page):
        x, y = to_page(spec, 30, 90)
        draw_mark(page, '\u25cf', x, y, BLACK)
        draw_mark(page, '\u25cf', x + MARK_SIZE, y, BLACK)  # starts where the first one ends: one span

    page = _page_with(tmp_path, spec, pair)
    assert any(s.text.replace(' ', '') == '\u25cf\u25cf' for s in page.spans)  # the premise: the reader joined them
    with pytest.raises(JoinedMarkers, match='page 1'):
        plots(page)


def test_a_plot_a_hidden_layer_draws_is_read_only_when_asked(tmp_path):
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)], stray=[('mT', 450.0, 120.0, 8.0)])
    page = hidden_layer(read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec, outlined=True)).page(1))
    assert (plots(page), outline_text(page)) == ([], [])
    (plot,) = plots(page, include_hidden=True)
    assert plot.curves[0].y == pytest.approx(XS, abs=0.5)
    assert [s.text for s in outline_text(page, include_hidden=True)] == ['mT']


def test_a_plot_the_colorant_none_paints_is_read_only_when_asked(tmp_path):
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)], stray=[('mT', 450.0, 120.0, 8.0)])
    page = read_pdf(plot_pdf(tmp_path / 'plot.pdf', spec, outlined=True)).page(1)
    inkless = dataclasses.replace(page, paths=tuple(dataclasses.replace(p, inkless=True) for p in page.paths))
    assert (plots(inkless), outline_text(inkless)) == ([], [])
    assert plots(inkless, include_hidden=True) == []  # what marks nothing is no hidden layer's
    (plot,) = plots(inkless, include_inkless=True)
    assert plot.curves[0].y == pytest.approx(XS, abs=0.5)
    assert [s.text for s in outline_text(inkless, include_inkless=True)] == ['mT']


def test_markers_a_hidden_layer_draws_are_read_only_when_asked(tmp_path):
    page = read_pdf(plot_pdf(tmp_path / 'plot.pdf', _marker_spec())).page(1)
    marks = {'\u25cf', '\u25b2'}
    page = dataclasses.replace(
        page, spans=tuple(dataclasses.replace(s, hidden=True) if s.text in marks else s for s in page.spans)
    )
    (plot,) = plots(page)
    assert plot.markers == ()
    (shown,) = plots(page, include_hidden=True)
    assert sorted(len(m.x) for m in shown.markers) == [len(TRIANGLES), len(DOTS)]


def test_markers_filled_in_the_color_under_them_are_read_only_when_asked(tmp_path):
    page = read_pdf(plot_pdf(tmp_path / 'plot.pdf', _marker_spec())).page(1)
    marks = {'●', '▲'}
    page = dataclasses.replace(
        page,
        spans=tuple(dataclasses.replace(s, in_background_color=True) if s.text in marks else s for s in page.spans),
    )
    (plot,) = plots(page)
    assert plot.markers == ()
    (shown,) = plots(page, include_in_background_color=True)
    assert sorted(len(m.x) for m in shown.markers) == [len(TRIANGLES), len(DOTS)]


def test_a_stroke_drawn_as_its_filled_outline_is_read_as_the_stroke_along_its_centerline(tmp_path):
    """IEEE-10012660 pp. 8, 11: every curve is the thin filled outline of its stroke -- four plots read no curve."""
    xs = [float(x) for x in range(0, 101, 2)]
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([0, 50, 100]),
        [(lambda x: 50 + 40 * math.sin(x / 9), xs, RED), (lambda x: 0.8 * x + 5, XS, BLUE)],
        outline_width=0.6,
    )
    plot = _one_plot(tmp_path, spec)
    wave, line = sorted(plot.curves, key=lambda c: c.stroke != RED)
    assert (wave.stroke, line.stroke) == (RED, BLUE)  # its fill color is the stroke's
    assert wave.width == pytest.approx(0.6, abs=0.03)  # points: the outline's width
    assert wave.y == pytest.approx(50 + 40 * np.sin(wave.x / 9), abs=0.5)  # data units of y: on the centerline
    assert line.y == pytest.approx(0.8 * line.x + 5, abs=0.3)  # data units of y
    assert wave.x.min() == pytest.approx(0, abs=0.5) and wave.x.max() == pytest.approx(100, abs=0.5)  # end to end


def test_a_filled_shape_that_outlines_no_stroke_is_no_curve(tmp_path):
    """The planted wrong truth: a wedge and a band filled under a wavy edge are long and thin, but their sides part --
    read as stroke outlines they would be curves the plot never draws. Only the stroked curve beside them is one."""
    xs = [float(x) for x in range(0, 101, 2)]
    band = [(x, 10 + 0.3 + 0.2 * math.sin(x / 8)) for x in xs] + [(100.0, 10.0), (0.0, 10.0)]
    wedge = [(x, 80 + 0.04 * (x - 10)) for x in xs[5:46]] + [(x, 80 - 0.04 * (x - 10)) for x in xs[45:4:-1]]
    spec = PlotSpec(
        Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: 0.5 * x + 40, XS, RED)], fills=[(band, BLUE), (wedge, BLUE)]
    )
    for corners, _ in spec.fills:  # the premise: each is long and thin enough to be weighed as a stroke's outline
        ring = np.array([to_page(spec, x, y) for x, y in corners])
        after = np.roll(ring, -1, axis=0)
        perimeter = np.hypot(*(after - ring).T).sum()
        area = abs(np.sum(ring[:, 0] * after[:, 1] - after[:, 0] * ring[:, 1])) / 2
        assert perimeter / 2 >= OUTLINE_LENGTH * (2 * area / perimeter)
    (curve,) = _one_plot(tmp_path, spec).curves
    assert curve.stroke == RED


# Bar charts ---------------------------------------------------------------------------------------------------------

GREEN = (0.0, 0.6, 0.0)
CATS = Axis([1, 2, 3], labels=['A', 'B', 'C'], at=[0.2, 0.5, 0.8])


def _bar_page(tmp_path, spec, bars, legend=()):
    """``spec``'s frame and labels, filled unstroked rectangles ``bars`` and a legend of swatches.

    ``bars``: (category, half width (points), value from, value to, fill, offset (points)) each, drawn along the value
    axis -- y unless the spec's y axis is the categorical one. ``legend``: (label, fill) each, a 6 pt swatch.
    """
    horizontal = spec.y.labels is not None

    def draw(page):
        for cat, half, v0, v1, fill, offset in bars:
            if horizontal:
                (xa, yc), (xb, _) = to_page(spec, v0, cat), to_page(spec, v1, cat)
                rect = pymupdf.Rect(min(xa, xb), yc + offset - half, max(xa, xb), yc + offset + half)
            else:
                (xc, ya), (_, yb) = to_page(spec, cat, v0), to_page(spec, cat, v1)
                rect = pymupdf.Rect(xc + offset - half, min(ya, yb), xc + offset + half, max(ya, yb))
            page.draw_rect(rect, color=None, fill=fill, width=0)
        for k, (text, fill) in enumerate(legend):
            x, y = spec.frame.x1 + 20, spec.frame.y0 + 12 * k
            page.draw_rect(pymupdf.Rect(x, y, x + 6, y + 6), color=None, fill=fill, width=0)
            page.insert_text((x + 8, y + 5.5), text, fontname='helv', fontsize=FONT_SIZE)

    return _page_with(tmp_path, spec, draw)


def test_a_vertical_bar_chart_reads_back_its_values(tmp_path):
    spec = PlotSpec(CATS, PERCENT)
    page = _bar_page(tmp_path, spec, [(1, 8, 0, 30, RED, 0), (2, 8, 0, 70, RED, 0), (3, 8, 0, 55, RED, 0)])
    (chart,) = bars(page)
    assert chart.orientation == 'vertical'
    assert chart.x_axis is None
    assert chart.legend == ()
    assert [b.category for b in chart.bars] == ['A', 'B', 'C']
    assert [len(b.segments) for b in chart.bars] == [1, 1, 1]
    assert [b.segments[0].top for b in chart.bars] == pytest.approx([30, 70, 55], abs=0.05)  # data units of y
    assert [b.segments[0].base for b in chart.bars] == pytest.approx([0, 0, 0], abs=0.05)
    assert all(b.segments[0].label is None and b.segments[0].fill == RED for b in chart.bars)


def test_stacked_bars_match_their_segments_to_the_legend(tmp_path):
    spec = PlotSpec(CATS, PERCENT)
    drawn = [(1, 8, 0, 20, RED, 0), (1, 8, 20, 50, BLUE, 0), (2, 8, 0, 40, RED, 0), (2, 8, 40, 90, BLUE, 0)]
    page = _bar_page(tmp_path, spec, drawn, legend=[('Copper', RED), ('Iron', BLUE)])
    (chart,) = bars(page)
    assert chart.legend == (('Copper', RED), ('Iron', BLUE))
    a, b = chart.bars
    assert (a.category, b.category) == ('A', 'B')
    assert [s.label for s in a.segments] == ['Copper', 'Iron']
    assert [(s.base, s.top) for s in b.segments] == [
        (pytest.approx(0, abs=0.05), pytest.approx(40, abs=0.05)),
        (pytest.approx(40, abs=0.05), pytest.approx(90, abs=0.05)),
    ]


def test_grouped_bars_are_separate_bars_of_one_category(tmp_path):
    spec = PlotSpec(CATS, PERCENT)
    drawn = [(1, 5, 0, 30, RED, -6), (1, 5, 0, 60, BLUE, 6), (2, 5, 0, 45, RED, -6), (2, 5, 0, 15, BLUE, 6)]
    page = _bar_page(tmp_path, spec, drawn, legend=[('2025', RED), ('2026', BLUE)])
    (chart,) = bars(page)
    assert [(b.category, b.segments[0].label) for b in chart.bars] == [
        ('A', '2025'),
        ('A', '2026'),
        ('B', '2025'),
        ('B', '2026'),
    ]
    assert [b.segments[0].top for b in chart.bars] == pytest.approx([30, 60, 45, 15], abs=0.05)


def test_horizontal_bars_read_their_values_off_x(tmp_path):
    spec = PlotSpec(PERCENT, CATS)
    page = _bar_page(tmp_path, spec, [(1, 8, 0, 25, GREEN, 0), (2, 8, 0, 80, GREEN, 0)])
    (chart,) = bars(page)
    assert chart.orientation == 'horizontal'
    assert chart.y_axis is None
    assert sorted((b.category, b.segments[0].top) for b in chart.bars) == [
        ('A', pytest.approx(25, abs=0.05)),
        ('B', pytest.approx(80, abs=0.05)),
    ]


def test_a_bar_fill_no_legend_entry_names_is_refused(tmp_path):
    spec = PlotSpec(CATS, PERCENT)
    page = _bar_page(tmp_path, spec, [(1, 8, 0, 30, RED, 0), (2, 8, 0, 50, GREEN, 0)], legend=[('Copper', RED)])
    with pytest.raises(UnmatchedBarFill, match=r'page 1.*fill \(0\.0, 0\.6'):
        bars(page)


def test_a_page_with_no_bars_has_no_bar_chart(tmp_path):
    spec = PlotSpec(PERCENT, PERCENT, [(lambda x: x / 2, XS, BLUE)])
    assert bars(_page_with(tmp_path, spec, lambda page: None)) == []


def test_a_curve_clipped_to_its_frame_does_not_leak_into_the_plot_below(tmp_path):
    """Issue 172: a curve drawn past its frame and clipped there; its hidden run crossed the next figure's frame and
    was read as that plot's curve (the reader kept the whole path, which the clip only partly shows).
    """
    top = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]))
    below = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), frame=pymupdf.Rect(100, 400, 400, 600))
    line = [(250.0, 500.0), (400.0, 100.0)]  # shown in the top frame from (325, 300); hidden below it
    page = read_pdf(clipped_plots_pdf(tmp_path / 'clip.pdf', [top, below], [(FRAME, line)])).page(1)
    upper, lower = sorted(plots(page), key=lambda p: p.frame.y0)
    assert lower.curves == ()  # nothing the page shows is drawn there
    (curve,) = upper.curves
    assert curve.y == pytest.approx(4 * curve.x - 300, abs=0.5)  # data units: the shown run, x 75 to 100
    assert curve.x.min() == pytest.approx(75, abs=0.5)
