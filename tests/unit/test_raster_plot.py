"""Curves recovered from RASTER plots: a known vector plot rendered to pixels, so every expected value is known."""

import numpy as np
import pymupdf
import pytest

from document_lab.glyphs import UnreadableGlyph
from document_lab.ir import BBox
from document_lab.pdf import read_raster
from document_lab.plot import NoCurveOfColor, NoPlotFrame, UnreadableTickLabels, raster_plot
from tests.synthetic import BLUE, FRAME, RED, Axis, PlotSpec, raster_pdf

#: Glyph shapes are read against document_lab.glyphs' reference font, fetched first (tests/conftest.py).
pytestmark = pytest.mark.usefixtures('reference_font')

XS = [float(x) for x in range(0, 101, 5)]


def _raster(tmp_path, spec, dpi):
    path, clip = raster_pdf(tmp_path / 'raster.pdf', spec, dpi)
    return read_raster(path, 1, BBox(*clip))


def _within_pixels(curve, fn, slope):
    """Every recovered point lies on ``fn`` within a pixel in y plus a pixel in x carried through the slope."""
    tol = 1.5 * (curve.y_uncertainty + abs(slope) * curve.x_uncertainty)  # data units of y, from the pixel size
    return np.abs(curve.y - fn(curve.x)) <= tol


def test_a_rendered_curve_is_recovered_within_its_pixel_size(tmp_path):
    spec = PlotSpec(Axis([0, 20, 40, 60, 80, 100]), Axis([0, 50, 100, 150, 200, 250]), [(lambda x: 2 * x + 5, XS, RED)])
    raster = _raster(tmp_path, spec, dpi=300)  # 8 pt labels about 24 px high
    plot = raster_plot(raster)
    assert sorted(v for _, v in plot.x.ticks) == [0, 20, 40, 60, 80, 100]
    assert sorted(v for _, v in plot.y.ticks) == [0, 50, 100, 150, 200, 250]
    (curve,) = plot.curves
    assert curve.basis == 'raster'
    pixel = 72 / 300  # points per pixel
    assert curve.x_uncertainty == pytest.approx(pixel * 100 / 300, rel=0.05, abs=0)  # data units of x per pixel
    assert _within_pixels(curve, lambda x: 2 * x + 5, 2).all()
    assert curve.x.min() <= 1 and curve.x.max() >= 99  # data units of x: the whole curve
    assert curve.provenance.page == 1
    assert curve.provenance.bbox is not None


def test_a_vector_curve_says_its_basis_and_has_no_pixel_uncertainty(tmp_path):
    from document_lab.pdf import read_pdf  # noqa: PLC0415
    from document_lab.plot import plots  # noqa: PLC0415
    from tests.synthetic import plot_pdf  # noqa: PLC0415

    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)])
    (plot,) = plots(read_pdf(plot_pdf(tmp_path / 'v.pdf', spec)).page(1))
    (curve,) = plot.curves
    assert (curve.basis, curve.x_uncertainty, curve.y_uncertainty) == ('vector', None, None)


def test_two_crossing_curves_of_two_colors_stay_separate(tmp_path):
    spec = PlotSpec(
        Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED), (lambda x: 100 - x, XS, BLUE)], grid=True
    )
    plot = raster_plot(_raster(tmp_path, spec, dpi=200))
    assert len(plot.curves) == 2  # one per color; the grid is not a curve
    by_hue = {int(np.argmax(c.stroke)): c for c in plot.curves}
    assert _within_pixels(by_hue[0], lambda x: x, 1).all()  # red
    assert _within_pixels(by_hue[2], lambda x: 100 - x, -1).all()  # blue


def test_labels_too_few_pixels_high_raise_by_name_unless_the_caller_states_them(tmp_path):
    spec = PlotSpec(Axis([0, 50, 100]), Axis([-10, 0, 10]), [(lambda x: x / 5 - 10, XS, RED)])
    raster = _raster(tmp_path, spec, dpi=100)  # 8 pt labels about 8 px high
    with pytest.raises(UnreadableTickLabels, match='x axis') as caught:
        raster_plot(raster)
    assert isinstance(caught.value.__cause__, UnreadableGlyph)
    plot = raster_plot(raster, x_values=[0, 50, 100], y_values=[-10, 0, 10])
    (curve,) = plot.curves
    assert _within_pixels(curve, lambda x: x / 5 - 10, 0.2).all()


def test_stated_values_that_do_not_match_the_label_count_are_refused(tmp_path):
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 10, 20]), [(lambda x: x / 5, XS, RED)])
    with pytest.raises(UnreadableTickLabels, match='3 labels'):
        raster_plot(_raster(tmp_path, spec, dpi=100), x_values=[0, 100], y_values=[0, 10, 20])


def test_a_blank_image_has_no_plot_frame(tmp_path):
    with pytest.raises(NoPlotFrame):
        raster_plot(_raster(tmp_path, None, dpi=100))


def test_an_axis_title_aligned_with_the_labels_far_edge_is_not_a_label(tmp_path):
    """3E10 p2 fig 4: the y title ``B`` is flush with ``500``'s left edge; the labels share the edge facing the axis."""
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([0, 100, 200]),
        [(lambda x: 2 * x, XS, RED)],
        stray=[('B', 100 - 4 - 13.34, 153, 8)],  # flush with the left edge of '100' and '200', between them
    )
    plot = raster_plot(_raster(tmp_path, spec, dpi=100), x_values=[0, 50, 100], y_values=[0, 100, 200])
    (curve,) = plot.curves
    assert _within_pixels(curve, lambda x: 2 * x, 2).all()


def test_a_dark_curve_crossing_grid_lines_stays_one_curve(tmp_path):
    """3E10 p2: removing the grid cuts a black curve at every grid line; the cuts are bridged, not new curves."""
    black = (0, 0, 0)
    spec = PlotSpec(Axis([0, 25, 50, 75, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, black)], grid=True, grid_grey=0)
    plot = raster_plot(_raster(tmp_path, spec, dpi=150), x_values=[0, 25, 50, 75, 100], y_values=[0, 50, 100])
    (curve,) = plot.curves
    assert curve.x.min() <= 2 and curve.x.max() >= 98  # data units of x: the whole curve
    assert _within_pixels(curve, lambda x: x, 1).all()


def test_a_curve_of_a_stated_color_is_traced_into_data_coordinates_alone(tmp_path):
    """VITROPERM loss figures: one curve per color, and the caller names the one it wants."""
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([0, 50, 100]),
        [(lambda x: x, XS, RED), (lambda x: 30 + 0.004 * x * x, XS, BLUE)],
        grid=True,
    )
    raster = _raster(tmp_path, spec, dpi=200)
    (curve,) = raster_plot(raster, color=BLUE).curves
    assert curve.y == pytest.approx(30 + 0.004 * curve.x**2, abs=1.0)  # data units of y: a pixel is 0.18 here
    assert curve.x.min() <= 2 and curve.x.max() >= 98  # data units of x: the whole curve
    (red,) = raster_plot(raster, color=RED).curves  # the control: the other color is the other curve
    assert red.y == pytest.approx(red.x, abs=1.0)  # data units of y


def test_a_color_no_curve_is_drawn_in_raises_by_name(tmp_path):
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)])
    raster = _raster(tmp_path, spec, dpi=200)
    with pytest.raises(NoCurveOfColor, match='color'):
        raster_plot(raster, color=(0.0, 0.6, 0.0))
    with pytest.raises(NoCurveOfColor):
        raster_plot(raster, color=(0.0, 0.0, 0.0))  # dark ink: the frame is no curve


def test_raster_axes_drawn_through_the_corner_still_frame_the_plot(tmp_path):
    """VITROPERM MF/SST fig 2: one curve, axes running on past the origin -- no ends meet, and no frame was found."""
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)], overhang=6.0)
    plot = raster_plot(_raster(tmp_path, spec, dpi=300))
    assert tuple(plot.frame) == pytest.approx((100, 100, 400, 300), abs=1.0)  # points
    (curve,) = plot.curves
    assert _within_pixels(curve, lambda x: x, 1).all()


def test_a_border_box_around_the_figure_is_not_its_frame(tmp_path):
    """DMEGC: a box around the figure, with numbers below and left of it, was taken as the frame (the largest)."""
    stray = [('1', 120.0, 358.0, 8.0), ('2', 300.0, 358.0, 8.0), ('3', 62.0, 120.0, 8.0), ('4', 62.0, 250.0, 8.0)]
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([0, 50, 100]),
        [(lambda x: x, XS, RED)],
        border=pymupdf.Rect(70, 85, 410, 345),
        stray=stray,
    )
    path, clip = raster_pdf(tmp_path / 'raster.pdf', spec, 300, margin=60.0)
    plot = raster_plot(read_raster(path, 1, BBox(*clip)))
    assert tuple(plot.frame) == pytest.approx((100, 100, 400, 300), abs=1.0)  # points
    assert sorted(v for _, v in plot.x.ticks) == [0, 50, 100]


def test_stated_values_a_readable_label_contradicts_are_refused(tmp_path):
    """Stated values are checked against the page: a label that reads 50 is not 40 because the caller says so."""
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)])
    raster = _raster(tmp_path, spec, dpi=300)
    with pytest.raises(UnreadableTickLabels, match='reads 50'):
        raster_plot(raster, x_values=[0, 40, 100])
    plot = raster_plot(raster, x_values=[0, 50, 100])  # the control: the stated values the labels agree with
    assert sorted(v for _, v in plot.x.ticks) == [0, 50, 100]


@pytest.mark.parametrize('title', ['Initial permeability', 'PFe', 'Induction (T)'])
def test_a_rotated_y_title_in_the_label_column_is_no_raster_tick_label(tmp_path, title):
    """Issue 30 (VITROPERM Fig. 2, ATM B-P): a turned y title read as extra y labels; the lanes cropped it off by hand.

    The labels are stated, so a title counted as labels is a count mismatch, as on those figures.
    """
    y = Axis([0, 25, 50, 75, 100])
    label_left = FRAME.x0 - 4 - pymupdf.get_text_length('100', fontname='helv', fontsize=8)
    planted = (title, label_left + 3, 262.0, 6.0)  # reads upward across the 25 tick, left of its label
    plots = []
    for name, spec in (
        ('titled', PlotSpec(Axis([0, 50, 100]), y, [(lambda x: x, XS, RED)], y_title=planted)),
        ('control', PlotSpec(Axis([0, 50, 100]), y, [(lambda x: x, XS, RED)])),
    ):
        (tmp_path / name).mkdir()
        plots.append(raster_plot(_raster(tmp_path / name, spec, dpi=200), y_values=[0, 25, 50, 75, 100]))
    plot, bare = plots
    assert sorted(v for _, v in plot.y.ticks) == [0, 25, 50, 75, 100]
    assert plot.y.ticks == bare.y.ticks  # the title removed gives the same ticks


def test_a_curve_drawn_over_the_x_axis_from_the_origin_still_frames_the_plot(tmp_path):
    """A curve that starts along the x axis (a B-H or loss curve from zero) covers the axis' dark pixels with its
    color: the axis read from dark ink alone broke there -- no frame, or one cut short where the curve leaves it.
    """
    xs = [float(x) for x in range(0, 101, 5)]
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: max(0.0, 2 * (x - 50)), xs, RED)])
    plot = raster_plot(_raster(tmp_path, spec, dpi=300))
    assert sorted(v for _, v in plot.x.ticks) == [0, 50, 100]
    assert sorted(v for _, v in plot.y.ticks) == [0, 50, 100]
    assert (plot.frame.x0, plot.frame.x1, plot.frame.y1) == pytest.approx(
        (100, 400, 300), abs=1
    )  # not cut at the curve


# Same-color curves (issue 172): a diode forward I-V figure draws one curve per temperature, all in one color, which
# cross, touch and run close together. Each comes back as its own curve, or the reader refuses by name.

XS_FINE = [float(x) for x in range(101)]


def _one_per_curve(plot, curves):
    """Each planted ``(fn, slope)`` matched to the recovered curve nearest it: one each, no curve left over.

    Every point lies on its function within its pixel size, and the curve runs the whole width (a junction's gap aside).
    """
    assert len(plot.curves) == len(curves)
    nearest = [min(plot.curves, key=lambda c, fn=fn: float(np.median(np.abs(c.y - fn(c.x))))) for fn, _ in curves]
    assert len({id(c) for c in nearest}) == len(curves)
    for curve, (fn, slope) in zip(nearest, curves, strict=True):
        assert _within_pixels(curve, fn, slope(curve.x)).all()
        assert curve.x.min() <= 2 and curve.x.max() >= 98  # data units of x: the whole curve
    return nearest


def test_crossing_curves_of_one_color_come_back_one_per_curve(tmp_path):
    curves = [
        (lambda x: x, lambda x: 1 + 0 * x),
        (lambda x: 100 - x, lambda x: -1 + 0 * x),
        (lambda x: 10 + 0.5 * x, lambda x: 0.5 + 0 * x),  # crosses the other two apart, at x = 20 and x = 60
    ]
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(fn, XS, BLUE) for fn, _ in curves])
    _one_per_curve(raster_plot(_raster(tmp_path, spec, dpi=200)), curves)


def test_tangent_curves_of_one_color_part_the_way_they_came(tmp_path):
    """Two curves touching at one point with one slope: their curvature, not their direction, says which is which."""
    curves = [
        (lambda x: 50 + 0.02 * (x - 50) ** 2, lambda x: 0.04 * (x - 50)),
        (lambda x: 50 - 0.02 * (x - 50) ** 2, lambda x: -0.04 * (x - 50)),
    ]
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(fn, XS_FINE, BLUE) for fn, _ in curves])
    _one_per_curve(raster_plot(_raster(tmp_path, spec, dpi=200)), curves)


def test_curves_of_one_color_running_close_at_one_end_come_back_apart(tmp_path):
    """The diode figure's low-current end: five curves a stroke apart, fanning out (a Hough split took them as one)."""
    curves = [
        (lambda x, k=k: 10 + 1.0 * k + (0.15 + 0.15 * k) * x, lambda x, k=k: 0.15 + 0.15 * k + 0 * x) for k in range(5)
    ]
    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(fn, XS, BLUE) for fn, _ in curves])
    _one_per_curve(raster_plot(_raster(tmp_path, spec, dpi=300)), curves)


def test_legend_samples_and_a_leader_line_of_the_curves_color_are_no_curves(tmp_path):
    """A boxed legend of sample lines and a label with a leader line to its curve, all in the curves' color."""
    curves = [
        (lambda x: 0.7 * x, lambda x: 0.7 + 0 * x),
        (lambda x: 10 + 0.5 * x, lambda x: 0.5 + 0 * x),
        (lambda x: 5 + 0.006 * x * x, lambda x: 0.012 * x),
    ]
    spec = PlotSpec(
        Axis([0, 50, 100]),
        Axis([0, 50, 100]),
        [(fn, XS, BLUE) for fn, _ in curves],
        legend=[('25 C', BLUE, None), ('125 C', BLUE, None), ('150 C', BLUE, None)],
        legend_box=True,
        leaders=[('Tj = 25', (15, 35), (5, 12.5), BLUE)],  # ends on the second curve
    )
    _one_per_curve(raster_plot(_raster(tmp_path, spec, dpi=200)), curves)


def test_curves_of_one_color_that_run_as_one_band_are_refused_by_name(tmp_path):
    """Three curves leaving one point together: over their first stroke widths no pixel tells them apart."""
    from document_lab.plot import InseparableCurves  # noqa: PLC0415

    spec = PlotSpec(
        Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x, k=k: 10 + 0.1 * k * x, XS, BLUE) for k in (1, 2, 3)]
    )
    with pytest.raises(InseparableCurves, match=r'3 curves .* x = 0'):
        raster_plot(_raster(tmp_path, spec, dpi=200))


def test_a_page_of_images_alone_is_refused_by_name_not_read_as_holding_no_plot(tmp_path):
    """Issue 172: a page drawing only an image (an exported figure) gave [] -- which reads as "no plot here"."""
    import dataclasses  # noqa: PLC0415

    from document_lab.pdf import read_pdf  # noqa: PLC0415
    from document_lab.plot import RasterPlot, bars, plots  # noqa: PLC0415

    spec = PlotSpec(Axis([0, 50, 100]), Axis([0, 50, 100]), [(lambda x: x, XS, RED)])
    page = read_pdf(raster_pdf(tmp_path / 'raster.pdf', spec, 100)[0]).page(1)
    for read in (plots, bars):
        with pytest.raises(RasterPlot, match='only images'):
            read(page)
    assert plots(dataclasses.replace(page, figures=())) == []  # the control: with no image, it holds nothing
