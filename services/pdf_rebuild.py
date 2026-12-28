"""Rebuild a PDF for viewing, and refuse a rebuilt copy that may have lost something.

A cut-off or damaged PDF often opens after silent repairs, with the right number of pages but missing text.
So a copy counts only if the file needed no repairs, every compressed part of it is whole, the copy has as many
pages, and each page can be read.
"""
import io
import logging
import zlib
from typing import Any, Callable

logger = logging.getLogger("meeting-analyzer")

ROTATE_REFUSED = (
    "This PDF looks damaged, cut off or locked, so its pages can't be turned safely. Nothing was changed."
)
_STEP = 1024 * 1024  # bytes unpacked at a time


class DamagedPdf(Exception):
    """The PDF can't be rebuilt without the risk of losing part of it."""


def _is_whole(compressed: bytes) -> bool:
    """Whether compressed data unpacks to its own end mark and checksum. Unpacks in steps to save memory."""
    if not compressed:
        return True  # some healthy files hold an empty part; there is nothing in it to lose
    unpacker = zlib.decompressobj()
    try:
        while compressed and not unpacker.eof:
            unpacker.decompress(compressed, _STEP)
            compressed = unpacker.unconsumed_tail
    except zlib.error:
        return False
    return unpacker.eof


def _check_compressed_parts(pdf: Any, stream_type: type, list_type: type) -> None:
    """Refuse a file with a compressed text, font or picture that stops early; the library says nothing about those."""
    for part in pdf.objects:
        if not isinstance(part, stream_type):
            continue
        packing = part.get("/Filter")
        if isinstance(packing, list_type):
            packing = packing[0] if len(packing) else None
        if str(packing) == "/FlateDecode" and not _is_whole(part.read_raw_bytes()):
            raise DamagedPdf("a compressed part stops early")


def _read_every_page(pdf: Any, list_type: type) -> None:
    """Unpack the contents of each page; a garbled page raises here and nowhere earlier."""
    for page in pdf.pages:
        contents = page.obj.get("/Contents")
        for part in contents if isinstance(contents, list_type) else [contents]:
            if part is not None:
                part.read_bytes()


def _rebuild(data: bytes, change: Callable[[Any], None]) -> bytes:
    """Return a copy that opens fast in a browser, with the change made. Raises DamagedPdf unless the copy is whole."""
    import pikepdf  # noqa: PLC0415
    try:
        with pikepdf.open(io.BytesIO(data)) as pdf:
            pages = len(pdf.pages)
            _check_compressed_parts(pdf, pikepdf.Stream, pikepdf.Array)
            change(pdf)
            out = io.BytesIO()
            pdf.save(out, linearize=True)
            repairs = pdf.get_warnings()  # all the library had to repair, from opening to saving
        if repairs:
            raise DamagedPdf(f"needed repairs: {repairs[0]}")
        out.seek(0)
        with pikepdf.open(out) as copy:
            if not pages or len(copy.pages) != pages:
                raise DamagedPdf(f"{pages} pages became {len(copy.pages)}")
            _read_every_page(copy, pikepdf.Array)
        return out.getvalue()
    except DamagedPdf:
        raise
    except Exception as exc:  # a damaged file can fail in any of the library's ways
        raise DamagedPdf(str(exc)) from exc


def linearize_pdf_sync(data: bytes) -> bytes:
    """Return a copy whose first page shows before the whole file has loaded. Raises DamagedPdf."""
    return _rebuild(data, lambda pdf: None)


def linearize_or_keep_sync(data: bytes) -> bytes:
    """Return the fast copy, or the same bytes when no safe copy can be made."""
    try:
        return linearize_pdf_sync(data)
    except DamagedPdf as exc:
        logger.warning("Fast view copy skipped: %s", exc)
        return data


def _is_landscape(page: Any) -> bool:
    """Whether the page looks wider than tall, counting a turn it already has."""
    left, bottom, right, top = (float(edge) for edge in page.MediaBox)
    width, height = right - left, top - bottom
    if int(page.get("/Rotate", 0)) % 360 in (90, 270):
        width, height = height, width
    return width > height


def rotate_pdf_pages_sync(
    data: bytes, degrees: int, landscape_only: bool = True, page_indices: list[int] | None = None,
) -> bytes:
    """Return a fast copy with pages turned clockwise. Raises DamagedPdf.

    landscape_only -- turn only pages that look wider than tall
    page_indices   -- pages to consider, counted from 0; None means all
    """
    def turn(pdf: Any) -> None:
        for index, page in enumerate(pdf.pages):
            wanted = page_indices is None or index in page_indices
            if wanted and (not landscape_only or _is_landscape(page)):
                page.rotate(degrees, relative=True)

    return _rebuild(data, turn)
