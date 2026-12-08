"""The PDF writer compresses the streams it writes (P7a): capture and OCR hand it raw samples, never deflated bytes.

Under ``src/document_lab/capture`` and in ``ocr.py`` no module imports ``zlib`` and none spells a stream filter's
name (the lossless filters a writer would encode with): compressing a PDF stream is the crate's writer's
(``Writer.image_page``), at its measured level. ``png.py`` deflates a PNG's rows, a format of its own, and is not
scanned. The image codec names the reader reports (``DCTDecode``, ``CCITTFaxDecode``, ...) are what OCR dispatches
on, not filters it encodes with, and stay. The planted control: a module doing either is reported by the same scan.
"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / 'src' / 'document_lab'
#: The modules whose PDF streams the writer compresses.
SCANNED = (*sorted((PACKAGE / 'capture').rglob('*.py')), PACKAGE / 'ocr.py')
#: The lossless stream filters' names (ISO 32000-2 Table 6), full and abbreviated.
FILTERS = frozenset(
    {'FlateDecode', 'LZWDecode', 'ASCIIHexDecode', 'ASCII85Decode', 'RunLengthDecode'}  # spelling-ignore-line: PDF
    | {'Fl', 'LZW', 'AHx', 'A85', 'RL'}
)


def findings(source: str) -> list[str]:
    """What ``source`` does that the writer owns: a ``zlib`` import, a stream filter's name as a string."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [f'import {a.name}' for a in node.names if a.name.split('.')[0] == 'zlib']
        elif isinstance(node, ast.ImportFrom) and (node.module or '').split('.')[0] == 'zlib':
            found.append(f'from {node.module} import')
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.lstrip('/') in FILTERS:
            found.append(repr(node.value))
    return found


def test_capture_and_ocr_hand_the_writer_raw_samples():
    assert {str(p.relative_to(PACKAGE)): o for p in SCANNED if (o := findings(p.read_text(encoding='utf-8')))} == {}


def test_the_scan_reports_a_planted_zlib_import_and_filter_name():
    planted = "import zlib\nfrom zlib import compress\nFILTER = 'FlateDecode'\nshort = '/AHx'\n"  # spelling-ignore-line
    assert findings(planted) == ['import zlib', 'from zlib import', "'FlateDecode'", "'/AHx'"]  # spelling-ignore-line
