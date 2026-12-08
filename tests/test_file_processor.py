import unittest
from io import BytesIO
from types import SimpleNamespace

import pymupdf
from docx import Document

from file_processor import MAX_FILE_SIZE, MAX_TEXT_LENGTH, extract_text


def upload(name, data):
    return SimpleNamespace(name=name, getvalue=lambda: data)


class FileProcessorTests(unittest.TestCase):
    def test_extracts_utf8_text(self):
        self.assertEqual(extract_text(upload("lesson.txt", bytes.fromhex("EFBBBF") + b"Python")), "Python")

    def test_extracts_selectable_pdf_text(self):
        with pymupdf.open() as document:
            document.new_page().insert_text((72, 72), "Python")
            self.assertEqual(extract_text(upload("lesson.pdf", document.tobytes())), "Python")

    def test_image_only_pdf_explains_selectable_text_requirement(self):
        with pymupdf.open() as document:
            page = document.new_page()
            image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
            image.clear_with(255)
            page.insert_image(pymupdf.Rect(0, 0, 20, 20), pixmap=image)
            with self.assertRaisesRegex(ValueError, "no selectable text.*OCR"):
                extract_text(upload("scanned.pdf", document.tobytes()))

    def test_keeps_paragraphs_and_tables_in_document_order(self):
        document = Document()
        document.add_paragraph("Introduction")
        document.add_table(rows=1, cols=1).cell(0, 0).text = "Reference table"
        document.add_paragraph("Conclusion")
        data = BytesIO()
        document.save(data)
        self.assertEqual(
            extract_text(upload("lesson.docx", data.getvalue())).splitlines(),
            ["Introduction", "Reference table", "Conclusion"],
        )

    def test_rejects_invalid_uploads(self):
        for name, data, error in [
            ("empty.txt", b" ", "No readable text"),
            ("encoding.txt", bytes([255]), "UTF-8"),
            ("unsupported.csv", b"some,data", "Unsupported"),
            ("large.txt", b"x" * (MAX_FILE_SIZE + 1), "10 MB"),
            ("long.txt", b"x" * (MAX_TEXT_LENGTH + 1), "too long"),
        ]:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, error):
                extract_text(upload(name, data))


if __name__ == "__main__":
    unittest.main()
