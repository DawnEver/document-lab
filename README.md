# document-lab

Documents (PDF first, HTML tables second) to typed data that carries its provenance: every value can say which
file (by sha256), page and box -- or HTML locator -- it was read from.

| module | does |
|---|---|
| `ir` | frozen IR: `Provenance`, `TextSpan`, `VectorPath`, `Table`/`Cell`, `Figure`, `Raster`, `Page` (with its `links`), `Document` (with what it states beside its pages: `outline`, `page_labels`, `metadata` -- `/Info` and XMP, which is newer --, form `fields`, `attachments`), `Destination`, `Action`; a tagged PDF's `Document.structure` (`Element`s: role as stated and standard role, `/Alt`, `/ActualText`, attributes, and the very spans, paths and figures they cover); `spaced` (every stated space a plain one, for text joined, split or matched) |
| `pdf` | `read_pdf(path, password=, annotations=)`: spans (each with its words' boxes), vector paths and image figures, each with its page and box (a hidden layer's flagged `hidden`, the colorant `None`'s `inkless`, text filled in the color under it `in_background_color` -- `Page.shown` leaves them out, and so do `markdown`, `regions` and `plot` unless asked; annotations' when asked), colors in sRGB (ICC-based ones through their embedded profiles, by `moxcms`), read by the package's own reader (`document_lab._pdf`, the Rust crate `crates/pdf`), and the document's own data (outline, links, labels, metadata, form fields, embedded files) as stated; `read_raster(path, page, bbox, jpx_decode=, jpx_opacity=, fallback_widths=)`: a region's pixels at its images' native resolution -- one image whole is its own samples (through its profile), read by the reader, any other region drawn by the package's own renderer (the Rust crate `crates/render`: paths, clips, images (JPEG, CCITT fax, JPEG 2000, JBIG2) and text from the reader's own interpreter, glyphs from their fonts' outlines (read by `skrifa`; a standard font not embedded drawn with PDFium's BSD-licensed Foxit substitutes, a CJK or Microsoft symbol font not embedded with an OFL fallback fetched on first use, `fonts`), shadings, tiling and shading patterns, soft masks and transparency groups with the 16 blend modes, anti-aliased by `tiny-skia`, an image drawn nearest sampled as MuPDF samples it; where ISO 32000 and MuPDF read apart, the standard's reading by default and MuPDF's on request -- a JPEG 2000's `/Decode` and its opacity channel under `/SMaskInData 0`, ignored by the standard (`jpx_decode`, `jpx_opacity`: `'standard'` or `'mupdf'`) -- and a CJK fallback's glyphs at their own advance, as MuPDF sets them, or stretched to the file's widths (`fallback_widths='stated'`); a region holding what it cannot draw -- a glyph of a font it has no program for or whose fallback cannot be had, an image that does not decode, a shading or pattern that does not read, an operation of its content that does not read -- is refused by name, and `document-lab pages`/`paper` report it as refused; PyMuPDF is no runtime dependency, only the tests' reference); `read_attachment(path, attachment)`: an embedded file's bytes |
| `html` | `read_html(path)`: every `<table>` as a `Table` (standard-library parser) |
| `plot` | `plots(page)`: curves digitized from VECTOR plots (axes linear, log10, or piecewise between labeled ticks; labels as text, glyph outlines or stroke-font polylines; fragments joined; legend samples apart; data points set as marker glyphs, and frames drawn as filled rectangles); a raster plot raises `RasterPlot`. `raster_plot(raster)`: one plot traced from pixels, each point with its pixel uncertainty; unreadable labels raise `UnreadableTickLabels` unless stated (`x_values=`, `y_values=`) |
| `strokes` | thick strokes in a `Raster`: `fragments` (a morphological opening drops hairlines), `link` (dashes joined end to start along their own direction; crossing curves stay apart), `bands` (fragments to the nearest solid curve), `dots` + `split_by_dots` (a smaller opening keeps dash-dot dots; they trace the dash-dot curve, telling it from a dashed one two strokes away) |
| `glyphs` | digits and words read from glyph shapes (outlines, pixels or stroked polylines) against a `Font`: `SANS` (URW's Nimbus Sans, the Helvetica MuPDF draws, its program fetched on first use, `fonts`; set by the own renderer), or `STROKE` (the SIFERRIT stroke font, templates in `strokefont`); a near tie, a twin, a letter nearer than any digit or a glyph under 14 px raises `UnreadableGlyph` |
| `numbers` | the one number grammar: `parse_number` (whole text) and `first_number` (a cell's leading value) |
| `extract` | typed values against the caller's `Schema` from key-value (`from_rows`) or column (`from_columns`) tables |
| `ai` | `ask(responder, schema, page_or_table)`: the same values read by a model through ai-lab (`[ai]` extra) |
| `ocr` | `document-lab ocr <pdf> [-o out] [--lang eng] [--orientation-confidence N\|off] [--deskew-above DEG\|off]`: a Tesseract text layer, in its languages (`chi_sim+eng`; `jpn_vert`, `chi_sim_vert` for text set in columns), over every page that is one image and has no text -- read as the page shows it however it is placed; a page OSD is sure is printed sideways (a landscape table) read turned as well, line by line the surer kept, one it is unsure of said and read as placed; a page fed askew read turned back by its skew; a fax scan handed over as stored in a TIFF -- each word invisible over where it is seen, along the baseline it is seen on, one read down a column laid as vertical writing, laid by our own writer; the pixels kept exactly, a page never laid twice; how each page was read is printed. Needs Tesseract 5.3 or later with its `osd` data (Install) |
| `layout` | `lines(page)` / `ordered(lines)`: a page's spans as lines in reading order (columns, a clause number with its title, vertical columns right to left however wide an OCR's boxes run, text turned sideways read along its own lines, each run placed as a block), all in the page's frame: `reading_way(spans)` is the way most of its characters read (a landscape table printed sideways reads sideways; a tie for most reads as the page stands); `furniture(page)`: text turned against that way outside its text (a margin's stamp, the upright head over a sideways table), left out of its lines; `wordy(text)` tells words from OCR noise |
| `tags` | a tagged PDF's tags in layout's terms: stated reading order, blocks and heading levels (`reading(doc)`), tables with spanning cells (`tables(doc, page)`), tagged table and figure regions; `USES` names each use, its own option (`DEFAULT_USES`: all but figures) |
| `markdown` | `to_markdown(doc, tagged=DEFAULT_USES)` / `page_markdowns(doc)`: the IR as markdown -- headings, paragraphs -- whole, or each page standing alone; a tagged PDF's order, headings and paragraphs from its tags; `headings(doc, outline=True, tagged=DEFAULT_USES)`: the sections the PDF's outline names when it matches the pages, else its tags' and the inferred, the heading lines written (`Headings.written`), and where the outline and the inferred disagree |
| `agreement` | `compare(doc, include_hidden=False, include_in_background_color=False)`: a tagged PDF's tags against the inference -- headings, reading order, tables, figures -- each side reading the page as `Page.shown` does with the options its headings were judged with, and the disagreements in words |
| `regions` | `regions(page, face, drawings=(), structure=None, unnumbered='strict')`: a page's figures, tables and equations from its text (a tagged PDF's tables and figures from its tags; `face`: the body's font and size, `layout.body_face`) -- a caption and the prose around it, a display equation, rows of cells, each caption and row read in its own frame (a caption up the side of a landscape table cuts the table across the page from it) -- so an OCR'd capture has them too; with the page's drawings (`ink`), a ruled table, a figure without a caption and a formula drawn as well; a table's cells read from its text (`Region.table`); `equations(page, face, drawings=(), unnumbered='strict')`: every display equation, found by its own content in the page's frame (`layout.reading_way`: a landscape page printed sideways read with its text level) -- a numbered one always, from its number at the right of its column (or set past it, level with its formula, up to the page's text frame), one without a number as `unnumbered` asks: `strict` takes a formula line that stands apart (a gap above and below beyond the paragraph's line gap, a double-spaced page's too, set in from its column's edge or centered in it), lies in no table (ruled, captioned or aligned columns), figure drawing or flowchart and touches none as it grows (a figure's label, a plot's), and shows a formula beyond one relation sign (a math font or symbol, a sub- or superscript, rows stacked, a bar); `loose` takes every line of no prose stating a relation (`=`, `<`, an arrow), more found and more taken in error; `off` none -- its box its formula's lines and its number when printed, nothing else, never past the prose or a rule drawn across its text (a table's header rule): in its column, or across both only where a formula line itself crosses the middle, a formula OCR'd as noise taken all the same, a cases row or a matrix's row that reads as words kept, a number printed twice the one beside its formula; prose with a formula in it stays prose; labeled by its number (`(3)`, `(16a)`) or `Untitled equation N` in page order -- the one finder of every equation, a paper's and a captured page's |
| `tables` | `tables(page, rulings=None)`: a PDF page's ruled tables from its rules and text alone, each cell its text and its box (rules stroked or drawn as thin filled bars; a merged cell repeats its text and box in every slot it covers, as `html` does), ready for `extract`; `grids(page)` also names each grid of rules that is no table and why (`NotATable`: a single box, a plot's frame, a rule stopping inside a cell, text across a rule); a table ruled by its rows alone (booktabs: a top rule, one under its header, a bottom rule, nothing down) has its columns read from the white space of its rows below its header and its rows parted by its rules (a cell wrapped over lines one cell, a rule under every row a row each, a group between rules its rows), and a list, a figure, prose or a formula's fraction bars between rules is none; a scanned page's rules come from its picture (`rulings`, from `ink`), read in the frame its skew turns back, its words from its OCR layer; a grid or a table ruled by its rows printed sideways is read in the frame its text stands upright in; `aligned(spans, body=None)`: the cells spans set by white space alone, the columns those `body` parts (`Region.table`'s) |
| `ink` | `drawings(pixels, scale, text, reach)`: the drawn ink of a page's picture, its text left out -- each drawing's box, its rules, the ink off them and its longest stroke; `rulings(pixels, scale)`: a scan's horizontal and vertical rules as boxes (points) and its measured skew, the rules' geometry turned back (never the pixels), robust to noise, broken, thick and double rules, every threshold an option -- for `tables`; `skew(pixels)`: the angle a picture's lines of text and rules stand turned, or None when no lines tell it -- for `ocr` |
| `png` | `encode(image)`: 8-bit gray or RGB pixels as a PNG file's bytes; its parts (`header`, `scanlines`, `chunk`) let a writer stream rows (`capture.export.PngWriter`) |
| `per_page` | `document-lab pages <pdf> <out>`: a PDF as `page-NNN.md` (its text) and `page-NNN.png` (the page as seen, a captured page's own pixels) per page, each region cut out (`page-NNN-figure-2.png`, `-table-1`, `-equation-a-1`) and linked where its caption or number is (a table as a markdown table in place: a ruled one from its rules -- a scan's found in its pixels, its cells from its text layer, one printed sideways read in its text's frame -- else one its text makes rows of; a scan without a text layer says so), running heads and page numbers listed in each page's front matter, not its body (`layout.running`), and `INDEX.md`, with the PDF itself -- into a directory, or one archive when `out` ends `.zip` -- for standards, manuals and data sheets, cited by clause on their page (the clauses the PDF's outline names, `--no-outline` to infer them; `--include-hidden` reads what layers turned off draw too, `--include-in-background-color` text filled in the color under it; `--unnumbered-equations {off,strict,loose}` how displays without a number are cut out, as `regions.equations` -- `strict` by default: it misses some, `loose` takes table cells, flowchart labels and prose fragments for displays, and a wrong crop costs a reader more than a display left in the text). every run checks the pages' printed numbers (`pagecheck`: the front matter's roman numerals and the body's arabic ones, read from each page's running head and foot, run on page by page) and says where they jump or stand still -- a capture that lost a page -- naming the page and exiting 1, as `capture-files --ocr` does for each capture it takes; `ocr` reads each page's four head and foot corners again by itself, since Tesseract's page reading drops a number standing alone in a margin; OCR'd text is for finding; a formula's or a table's values are read off its picture; `--formulas latex` also writes each equation's LaTeX under its crop (`formula`) |
| `paper` | `document-lab paper <pdf> <out>`: a paper as per-section markdown (written from the IR, its running heads and feet left out by `layout.without_running`, its sections the PDF's outline when it matches the pages -- `--no-outline` to infer them --, what layers turned off draw and text filled in the color under it left out unless `--include-hidden` or `--include-in-background-color`; marker-pdf only on request, `--tool marker`) plus cropped figures/tables/equations -- every display equation, numbered or not, cut out with its number when printed and nothing else (`regions.equations`; `--unnumbered-equations {off,strict,loose}`, `strict` by default, as `pages`), named by its number or by its page and order (`page-03-equation-untitled-2.png`) and linked once where its section sets it; a table-of-contents page opens no sections, and on a page that is one picture (a screen-captured or scanned PDF, OCR'd) a figure, table or equation is cut out where its text locates it (`regions`), else the page is linked whole, once; `--formulas latex` writes each equation's LaTeX under its crop (`formula`) |
| `fonts` | the font programs drawn or read with but never shipped -- the own renderer's fallbacks (Noto Sans and Serif CJK, Noto Sans Symbols 2, Noto Sans Symbols, Noto Sans Math; OFL) and `glyphs`' reference sans (URW's Nimbus Sans as MuPDF ships it, AGPL with a document exception) -- each pinned by URL, sha256 and size, downloaded on FIRST USE into the user cache (`DOCUMENT_LAB_CACHE`, else the platform's: `%LOCALAPPDATA%\document-lab\cache`, `~/Library/Caches/document-lab`, `~/.cache/document-lab`), every download logged; `DOCUMENT_LAB_OFFLINE=1` forbids the network, `document-lab fonts [--fetch]` lists or fetches them ahead; a font that cannot be had raises `FontUnavailable` by name, never a guess |
| `formula` | `transcriber('latex', model=...)`: an equation crop's pixels to LaTeX in-process through torch and transformers, on a CUDA GPU when one answers, else the CPU -- `texteller` (the default: TexTeller, Apache-2.0 code and weights, fastest on a GPU) or `codeformula-v2` (docling's CodeFormulaV2, CDLA-Permissive-2.0 weights; `--formula-model codeformula-v2`) (`[formula]` extra; weights fetched into the Hugging Face cache); refused by name (`FormulaUnavailable`) where the extra or the weights are missing |
| `capture` | `document-lab capture <out.pdf>`: any window or screen region, scrolled to its end and stitched losslessly, to a PDF of page images -- the stage before `ocr` (Windows, macOS, Linux under X11; `[capture]` extra; `--ocr LANGS` runs `ocr` on the result); `--resume` and `capture-merge` join captures where they overlap; `capture-files` (Windows) takes each PDF of a directory or list page by page as its viewer (Acrobat) shows it, one PDF each |

A screen-captured standard, end to end: `capture std.pdf` -> `ocr std.pdf` -> `pages std.pdf std.zip`.

```python
from document_lab.pdf import read_pdf
from document_lab.plot import plots

doc = read_pdf('sheet.pdf')
for page in doc.pages:
    for plot in plots(page):  # x_scale= / y_scale= force 'linear' or 'log10'
        for curve in plot.curves:
            print(curve.axis_scales, curve.x, curve.y, curve.dashes, curve.provenance.page, curve.provenance.bbox)
        for sample in plot.legend:  # a legend's sample line: its label and the style of the curve it names
            print(sample.label, sample.stroke, sample.dashes)
        for series in plot.markers:  # data points set as text glyphs, one series per glyph, fill and joining curve
            print(series.glyph, series.fill, series.x, series.y, series.size, series.label)

# A raster plot: its pixels, read at the images' native resolution; labels too coarse to read are stated.
raster = read_raster('sheet.pdf', 2, figure_bbox)  # from document_lab.pdf
plot = raster_plot(raster, x_values=[-25, 0, 25, 50, 150, 250], y_values=[0, 100, 200, 300, 400, 500])
for curve in plot.curves:  # curve.basis == 'raster'
    print(curve.x, curve.y, curve.x_uncertainty, curve.y_uncertainty)  # one pixel, in data units, per point
```

A `Value` keeps the source `text` beside the typed `value` (a `≈`, `≤` or `±25%` is never lost) and a `basis`:
`rule` (deterministic code here) or `model`. A field the document does not state is absent, never `None`.

## Capture

```
document-lab capture                               # mark an area, Confirm, Start, scroll it yourself, Finish
document-lab capture out.pdf --drop-overlays       # paint out floating buttons and sticky bars where they recur
document-lab capture out.pdf --auto                # it scrolls for you, to the end
document-lab capture out.pdf --no-scroll           # one frame
document-lab capture out.pdf --window "Notepad" --ocr chi_sim+eng
document-lab capture --list                        # the capturable windows and their handles
document-lab capture out.pdf --page-height auto    # pages cut on the reader's own page separators
document-lab capture --resume part.pdf             # go on from where part.pdf ended, into part.pdf
document-lab capture-merge a.pdf b.pdf -o ab.pdf   # join captures where each overlaps the one before
document-lab capture-files raw/ -o captured/         # each PDF as Acrobat shows it, page by page (mark the page once)
document-lab capture out.pdf --open                # open the PDF once written
```

Requires a tkinter that starts: Python 3.13.0 in a venv cannot (cpython #125235, `Can't find a usable init.tcl`);
use Python >= 3.13.1, or copy the base install's `tcl` folder into `.venv\tcl`. And a desktop
(`capture.screen.System`, one module per OS): Windows (`capture.win32`, ctypes); macOS (`capture.quartz`, ctypes over
Quartz -- coordinates are points, a grab one pixel a point, color-matched to sRGB, a window less the edge macOS draws over (a ring and its rounded corners); the app running Python needs Screen Recording, and
Accessibility to scroll for you, both in System Settings > Privacy & Security); Linux under X11 (`capture.x11`,
python-xlib from the `capture` extra; an EWMH window manager; a covered window is refused, X11 keeping no picture of
it). A Wayland session lets no program read other windows: log in to its X11 session. The capture checks all this
before it opens any window and prints the remedy. `capture-files` drives Acrobat on Windows alone.

Targets: none dims every monitor -- live on Windows; elsewhere a picture of the screen, grabbed as it opens, Tk there
having no transparent color -- the last area confirmed already marked (kept in `capture-area.json` under
`%LOCALAPPDATA%\document-lab`, `~/Library/Application Support/document-lab` or `$XDG_STATE_HOME/document-lab`; not if
it is off the screen now) -- the window under the pointer
is outlined; a click marks it, a drag marks a
rectangle (shown clear, the rest dim, its W x H above its corner) -- a new drag, inside it or out, marks again; its edges, corners and top handle
drag to adjust it, arrows nudge it (Shift: 10 px, Ctrl: resize); Enter or Confirm sets it, Esc cancels -- or
`--window TITLE` (must match one), `--handle`, `--rect L,T,W,H`. Once set, nothing covers the desktop: open or arrange
other windows freely while the area waits, framed in blue, until the panel beside it starts the capture:
**Start (I scroll)** follows your own scrolling, **Auto scroll** scrolls for you to the end (as `--auto`); either way
Finish ends it, and **Pause** holds it: nothing is grabbed or scrolled -- scroll anywhere, use any window -- until
Resume, which picks up wherever the view overlaps what was captured (red, with the way back, until it does).
Adjust reopens the selection with the area still marked, to drag or redo it (Esc there keeps it as it was); Cancel
quits, nothing written.

Scrolling: by default you scroll -- wheel, scrollbar, keys, at your own pace -- and it follows, grabbing a frame every
`--every` seconds and placing each new position; pauses end nothing. A view that does not follow the last one -- a
flick too far, or back up -- is looked for in the last three views captured and picks up wherever it overlaps them;
only a view outside all of them is skipped, the frame turning red with which way to go back. The Finish button on
the panel ends it (not a key, which is too easily hit). Frames placed to a fraction of a row add up without drift. `--auto` scrolls for you
(`--method wheel|message|keys`) until the view stops moving, each step about half the view: a notch is measured, not
assumed, and the notches grow to `--stride` of the view (default 0.5; 0 keeps `--notches`, the first step, every step);
every `--streak` steps placed in a row (default 3) the step grows a quarter, up to `--stride-max` (default 0.75), and
the settle gap halves back toward `--settle` -- a step that loses the view drops back to `--stride` (`--stride-max`
at `--stride`: a fixed pace) -- `--end-wait` (default 0.8 s) gives a feed
that loads more time to grow -- and says so, exit 1, if its first scroll moved nothing. Neither has a length cap unless
`--max-frames`/`--max-height`; the height so far shows while it runs. A frame `--auto` cannot place -- caught
mid-render, or a step past the overlap -- is looked at again, then found by scrolling back, the steps halved; only
one it cannot recover ends it (kept by `--keep-lost`). A view is settled when two grabs `--settle` seconds apart
(default 0.12) are equal; a frame taken for settled that a second look then places was still rendering, so the gap
doubles for every later step, up to `--settle-max` (default 1.0) -- a slow renderer (Acrobat in reading mode) gets
the wait it needs instead of bouncing between its first pages; raise `--settle` to start there. A reader in
single-page / page-flip mode shares nothing between frames: the capture stops and says to switch it to continuous
scrolling (no `--tolerance` helps). A scroll the desktop refuses (on Windows a UAC prompt, an elevated window in
front, the lock screen; on macOS Accessibility not granted) ends it the same way: what was stitched is written, the reason printed, exit 1. An output that exists is refused before anything unless
`--overwrite`: it may be the very document on screen; so is a name Windows cannot hold (`a:b.pdf` would be written as
a hidden stream of a file `a`), with one it can. A window is read
through `PrintWindow` (on macOS from the window server), so another window over it does not show; the wheel, which does land on whatever covers it,
refuses then (bring it forward, or `--method message` -- which some applications act on only some of the time, so it
may stop early); `keys` refuses a window it cannot bring forward.

Stitching (`capture.stitch`): what stays put while the page scrolls -- a sticky header, a floating button, a scrollbar
thumb -- is left out of the match, so no setting is needed for it. The scroll is the offset at which the frames are
most alike -- not exactly alike: at 175% scaling an application scrolls by fractions of a pixel and re-renders the text,
so no offset ever matches pixel for pixel. Its mean grey error, the worst `--outliers` share (default 5%) left out, must
be at most `--tolerance` (default 8) and clearly below every offset that is not its neighbor; candidates come from the
mean squared difference of every row at every offset, by FFT. An offset that is not unique (a repeating view), or none, stops the capture there: what was stitched is written, the reason is printed and the exit status is 1.
`--drop-overlays` (off by default) also removes the overlays from where they would recur: each spot of the page is
taken from the frame that showed it least covered. `--ignore-top/--ignore-bottom` exclude chrome that changes as it
scrolls. PDF: `--page-height` (pixels; default A4-shaped, `0` one page; `auto` finds the reader's page separators --
rows that recur, equally spaced, from the first page to the end, not a viewer border repeating at the scroll step --
and starts each page on one, A4-shaped if there are none, and says which; `capture.pages.page_rhythm`), `--dpi`, `--ocr [LANGS]` (the finished
PDF through `ocr`, default `eng`), `--png`; page size and Tesseract are checked before the capture starts.

Resuming: a capture that stopped part way -- Finish, a lost view, a crash -- goes on with `--resume part.pdf`: bring
the view to anywhere overlapping where it ended and Start; a start whose area is not as wide, or whose view shows
nothing of that end, is refused on the panel with what to do, and it waits again. What is captured is joined to it
(into `part.pdf`, or the output named). `capture-merge a.pdf b.pdf [...] -o out.pdf` joins finished captures the same
way (`capture.join.join`): each one's first rows are found in the end of the one before and the rows both show kept
once, matched at `--join-tolerance` (`capture-merge --tolerance`; default 20, as the document reopened renders the same
text ~15 grey levels apart); the search reaches back as far as the earlier capture goes; only the seam is redrawn,
every other page copied as it is (its OCR layer too). Captures that share nothing,
fit more than one place, or differ in width are refused, never butted together.

A PDF only its viewer may open (a secured standard): `capture-files <pdf|dir|list.txt>... -o <dir>` opens each in
Adobe Acrobat (`--viewer` names another), maximizes the window and shows the document full screen (`ctrl+l`:
one page at a time, fitted to the monitor, on black); then each page is taken as it shows and the viewer paged on (`pagedown`):
one image a page, one PDF page each, no stitching. `--monitor N` maximizes the viewer on another monitor (0 the primary); a portrait one shows a page sharper. `--area mark` (default) asks you to mark the page once, on the first
PDF, from the area last confirmed; `--area view` finds the page against the viewer's backdrop on every page;
`L,T,W,H` names it. It stops at the PDF's own page count when the PDF opens here, else when paging on changes nothing;
a PDF already captured is kept (`--overwrite` takes it again); `--ocr` lays a text layer over each. A PDF that fails
is named at the end, and the run goes on to the next.

Any length: frames only move down, so every stitched row above the current view is final and is written at once --
PDF pages as they fill (each written to the file as it is cut), the PNG compressed as it grows -- and a capture holds about one view in
memory however long the page (`--page-height 0`, one page, is the exception: it is held whole). Both files are written
as `<name>.part` and renamed into place when the capture ends, however it ends, so a reader never sees half a file.
Everything runs in one thread, in order -- grab, scroll, stitch, write -- so nothing races. In Python:
`capture.session.capture(grab, scroll, sink)` takes any source and any sink (`Rows` keeps the image in memory;
`capture.export.PdfWriter`/`PngWriter` stream it) and returns a `Capture` (frames, height, why it stopped);
`capture.desktop.Source` is the desktop's source, on whichever OS `capture.desktop.system()` drives.

## Install

`pip install "document_lab @ git+https://github.com/DawnEver/document-lab.git"`; extras: `gpu` (marker-pdf for
`paper --tool marker`, never chosen by default: its OCR model, surya, needs a server -- Docker's `vllm/vllm-openai` on
an NVIDIA GPU, else a `llama-server` -- and the command refuses naming the one missing), `ai` (ai-lab), `capture`
(python-xlib on Linux; nothing beyond the base elsewhere), `formula` (torch, transformers, Pillow: `--formulas
latex`; Windows takes torch from PyTorch's CUDA index). Domain schemas live in the consumers.

`ocr` (and `capture --ocr`) runs the `tesseract` executable, 5.3 or later, which is yours to install -- it is never
bundled; a language is its `<lang>.traineddata` in Tesseract's `tessdata` folder.
It is looked for on PATH, then beside `TESSDATA_PREFIX`, then in the Windows installer's folder (for every user
or for one); a missing executable or language is refused, saying where it looked. Orientation detection needs
Tesseract's `osd` data besides your languages (every installer above ships it; `--orientation-confidence off` reads
pages as placed without it).

- Windows: the UB Mannheim installer (https://github.com/UB-Mannheim/tesseract/wiki), choosing the languages you
  read; then add its folder to PATH, or set `TESSDATA_PREFIX` to its `tessdata`.
- macOS: `brew install tesseract tesseract-lang`.
- Debian 12+ / Ubuntu 24.04+: `apt install tesseract-ocr tesseract-ocr-<lang>` (e.g. `tesseract-ocr-chi-sim`).
  Ubuntu 22.04's own package is 4.1 and is refused (5.3 is the first to write PAGE XML, which states each word's
  writing direction): add `ppa:alex-p/tesseract-ocr5` first, then the same `apt install`.
- Any system: `tesseract --version` says what `ocr` will find.

## Tests

No real PDF is committed. The `corpus` part reads real public PDFs -- CC BY 4.0 papers and US Government works only --
fetched from their original URLs and pinned by sha256; `tests/corpus/sources.py` lists each one's license and
attribution.
