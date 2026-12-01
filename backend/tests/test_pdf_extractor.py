from pathlib import Path
import fitz
import pytest
from core.exceptions import PDFCorruptError, PDFPasswordProtectedError
from core.extractors.pdf_extractor import PDFExtractor

def test_missing_file_raises():
    extractor = PDFExtractor()
    with pytest.raises(FileNotFoundError):
        extractor.extract("this_file_does_not_exist.pdf")
    
def test_folder_raises(tmp_path):
    extractor = PDFExtractor()
    with pytest.raises(IsADirectoryError):
        extractor.extract(tmp_path)

def test_module_loads_when_tesseract_path_is_set(monkeypatch):
    import importlib
    import config
    import core.extractors.pdf_extractor as pdf_extractor

    monkeypatch.setattr(config.settings, "tesseract_path", "/fake/path/to/tesseract")
    importlib.reload(pdf_extractor)   # re-runs the top-of-file code

def test_corrupt_file_raises(tmp_path):
    bad_pdf = tmp_path / "bad.pdf"
    bad_pdf.write_text("this is not a real pdf")
    with pytest.raises(PDFCorruptError):
        PDFExtractor().extract(str(bad_pdf))


def test_password_protected_pdf_raises(tmp_path):
    locked = tmp_path / "locked.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "secret contents")
    doc.save(str(locked), encryption=fitz.PDF_ENCRYPT_AES_256,
             user_pw="pw123", owner_pw="pw123")
    doc.close()
    with pytest.raises(PDFPasswordProtectedError):
        PDFExtractor().extract(str(locked))

def test_normal_pdf_returns_text_and_metadata(tmp_path):
    pdf_path = tmp_path / "normal.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "Hello QueryMind page one")
    doc.new_page().insert_text((72, 72), "Second page here")
    doc.save(str(pdf_path))
    doc.close()

    result = PDFExtractor().extract(str(pdf_path))

    assert len(result.pages) == 2
    first, second = result.pages
    assert "Hello QueryMind page one" in first.text
    assert "Second page here" in second.text
    assert first.metadata.page == 0
    assert second.metadata.page == 1
    assert first.metadata.total_pages == 2
    assert first.metadata.source == "normal.pdf"
    assert first.metadata.file_type == "pdf"
    assert first.metadata.ocr_used is False
    assert first.metadata.warnings == []


# def test_blank_page_gives_warning_not_crash(tmp_path):
#     blank = tmp_path / "blank.pdf"
#     doc = fitz.open()
#     doc.new_page()          # a page with nothing on it
#     doc.save(str(blank))
#     doc.close()

#     result = PDFExtractor().extract(str(blank))

#     assert len(result.pages) == 1
#     assert result.pages[0].text == ""
#     assert len(result.pages[0].metadata.warnings) >= 1

class _Header:
    def __init__(self, names, external=False):
        self.names = names
        self.external = external


class _Table:
    def __init__(self, rows, names, external=False):
        self._rows = rows
        self.header = _Header(names, external)

    def extract(self):
        return self._rows


class _BrokenTable:
    @property
    def header(self):
        raise RuntimeError("broken")


def test_table_renders_as_markdown_without_tabulate():
    table = _Table([["Fund", "Load"], ["A | B", "1%"], [None, "2\nyears"]], ["Fund", "Load"])
    text = PDFExtractor()._render_table(table, [])
    assert "| Fund | Load |" in text
    assert "| A \\| B | 1% |" in text
    assert "|  | 2 years |" in text


def test_external_header_keeps_the_first_row():
    table = _Table([["x", "1"]], ["name", "value"], external=True)
    assert "| x | 1 |" in PDFExtractor()._render_table(table, [])


def test_broken_table_goes_to_warnings_not_page_text():
    warnings = []
    assert PDFExtractor()._render_table(_BrokenTable(), warnings) == ""
    assert warnings and "RuntimeError" in warnings[0]


def _block(*lines):
    return {"lines": [{"spans": [{"text": text, "size": size} for size, text in line]} for line in lines]}


def test_big_font_facts_stay_in_the_body_text():
    block = _block([(9.0, "23 Developed Markets"), (9.0, "I"), (9.0, "1,200+ constituents")])
    text, heading = PDFExtractor()._classify_text_block(block, 7.0, "Our offerings")
    assert "23 Developed Markets" in text and "1,200+ constituents" in text
    assert heading == "Our offerings"


def test_big_short_line_becomes_heading_and_is_kept():
    block = _block([(11.0, "Why Developed Markets?")], [(7.0, "Because of growth.")])
    text, heading = PDFExtractor()._classify_text_block(block, 7.0, None)
    assert heading == "Why Developed Markets?"
    assert "[[HEADING:Why Developed Markets?]]Why Developed Markets?" in text
    assert "[[HEADING:Why Developed Markets?]]Because of growth." in text


def test_heading_over_two_lines_is_joined():
    block = _block([(18.0, "Your Gateway To")], [(18.0, "Global Opportunities")])
    _, heading = PDFExtractor()._classify_text_block(block, 7.0, None)
    assert heading == "Your Gateway To Global Opportunities"


def test_mixed_size_line_is_body_not_heading():
    block = _block([(9.0, "Exit Load:"), (7.0, "2% before 1 year")])
    text, heading = PDFExtractor()._classify_text_block(block, 7.0, "Key Terms")
    assert heading == "Key Terms"
    assert "Exit Load: 2% before 1 year" in text


LEAFLET = Path(__file__).resolve().parent.parent / "eval" / "Leaflet - HDFC International Funds - GIFT Outbound Retail - Class B.pdf"


def test_page_text_is_unicode_normalised():
    text = "\n".join(page.text for page in PDFExtractor().extract(str(LEAFLET)).pages)
    assert "\ufb01" not in text
    assert "Benefit from global growth" in text


def test_leaflet_key_facts_reach_the_page_text():
    text = "\n".join(page.text for page in PDFExtractor().extract(str(LEAFLET)).pages)
    for fact in ["23 Developed Markets", "1,200+ constituents", "24 Emerging Markets", "1,100+ constituents"]:
        assert fact in text
