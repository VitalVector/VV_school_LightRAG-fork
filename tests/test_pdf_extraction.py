"""
Tests for the VV fork's PDF text extraction (document_routes._extract_pdf_text).

Covers:
1. pypdf (not PyPDF2) extracts text with per-page newline separators
2. The raised stream-parsing budget lets oversized content streams through,
   and is scoped to extraction only
3. PDF_STREAM_PARSING_WORK_MAX parsing never fails import and is clamped
4. Extraction runs off the event loop, one PDF at a time
5. Budget overruns carry a hint naming the env var
"""

import asyncio
import io
import sys
import time

import pypdf
import pytest
from pypdf.generic import DictionaryObject, NameObject, StreamObject

# lightrag.api.config parses sys.argv at import; hide pytest's arguments.
_argv, sys.argv = sys.argv, sys.argv[:1]
try:
    from lightrag.api.routers import document_routes as dr
finally:
    sys.argv = _argv

PYPDF_DEFAULT_BUDGET = 2_000_000


def _make_pdf(text: str, padding_ops: int = 0) -> bytes:
    """One-page PDF showing `text`, padded with no-op `cm` operators.

    Each padding line is 7 tokens, so ~300k lines exceed pypdf's 2M default
    parsing budget the same way scanned NCERT chapters (jesc104) do.
    """
    writer = pypdf.PdfWriter()
    page = writer.add_blank_page(200, 200)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    stream = StreamObject()
    stream.set_data(
        f"BT /F1 12 Tf 10 100 Td ({text}) Tj ET\n".encode()
        + b"1 0 0 1 0 0 cm\n" * padding_ops
    )
    page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


@pytest.mark.offline
class TestExtractPdfText:
    def test_extracts_text_with_page_separator(self):
        content = dr._extract_pdf_text(_make_pdf("Carbon and its Compounds"))
        assert "Carbon and its Compounds" in content
        assert content.endswith("\n")

    def test_raised_budget_parses_oversized_stream(self):
        pdf = _make_pdf("budget probe", padding_ops=300_000)
        # Guard the fixture: it must actually exceed pypdf's default budget.
        with pytest.raises(pypdf.errors.LimitReachedError):
            pypdf.PdfReader(io.BytesIO(pdf)).pages[0].extract_text()

        assert "budget probe" in dr._extract_pdf_text(pdf)

    def test_budget_is_scoped_to_extraction(self):
        dr._extract_pdf_text(_make_pdf("scoped"))
        assert (
            pypdf.get_configuration().stream_parsing_work_maximum_count
            == PYPDF_DEFAULT_BUDGET
        )


@pytest.mark.offline
class TestParsePdfWorkMax:
    @pytest.mark.parametrize(
        "raw, expected",
        [
            (None, 32_000_000),
            ("", 32_000_000),
            ("  ", 32_000_000),
            ("32M", 32_000_000),
            ("3.2e7", 32_000_000),
            ("50000000", 50_000_000),
            ("0", PYPDF_DEFAULT_BUDGET),
            ("-5", PYPDF_DEFAULT_BUDGET),
            ("1000000000000", 256_000_000),
        ],
    )
    def test_never_raises_and_clamps(self, raw, expected):
        assert dr._parse_pdf_work_max(raw) == expected


@pytest.mark.offline
class TestExtractPdfTextAsync:
    @pytest.fixture(autouse=True)
    def fresh_semaphore(self, monkeypatch):
        # The module semaphore binds to the first loop that waits on it;
        # give each test (function-scoped loop) its own.
        monkeypatch.setattr(dr, "_PDF_PARSE_SEMAPHORE", asyncio.Semaphore(1))

    async def test_does_not_block_event_loop(self, monkeypatch):
        monkeypatch.setattr(dr, "_extract_pdf_text", lambda f: time.sleep(0.5) or "x")
        ticks = 0

        async def heartbeat():
            nonlocal ticks
            for _ in range(10):
                await asyncio.sleep(0.05)
                ticks += 1

        await asyncio.gather(dr._extract_pdf_text_async(b""), heartbeat())
        assert ticks == 10  # heartbeat kept running during the 0.5s parse

    async def test_parses_one_pdf_at_a_time(self, monkeypatch):
        active = peak = 0

        def slow_parse(_):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            time.sleep(0.1)
            active -= 1
            return "x"

        monkeypatch.setattr(dr, "_extract_pdf_text", slow_parse)
        await asyncio.gather(*(dr._extract_pdf_text_async(b"") for _ in range(3)))
        assert peak == 1

    async def test_budget_error_names_env_var(self, monkeypatch):
        def over_budget(_):
            raise pypdf.errors.LimitReachedError(
                "Reached maximum number of tokens per stream."
            )

        monkeypatch.setattr(dr, "_extract_pdf_text", over_budget)
        with pytest.raises(ValueError, match="PDF_STREAM_PARSING_WORK_MAX"):
            await dr._extract_pdf_text_async(b"")

    async def test_other_errors_pass_through_unchanged(self, monkeypatch):
        def corrupt(_):
            raise pypdf.errors.PdfReadError("EOF marker not found")

        monkeypatch.setattr(dr, "_extract_pdf_text", corrupt)
        with pytest.raises(pypdf.errors.PdfReadError, match="EOF marker"):
            await dr._extract_pdf_text_async(b"")
