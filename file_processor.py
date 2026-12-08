
from io import BytesIO

import pymupdf
from docx import Document
from docx.table import Table

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_TEXT_LENGTH = 30000


def extract_text(uploaded_file):
    """
    Extract readable text from PDF, DOCX, or TXT.
    """

    if uploaded_file is None:
        raise ValueError("Please upload a file.")

    filename = uploaded_file.name.lower()
    file_bytes = uploaded_file.getvalue()

    if len(file_bytes) > MAX_FILE_SIZE:
        raise ValueError("File must be 10 MB or smaller.")

    if filename.endswith(".pdf"):
        with pymupdf.open(
            stream=file_bytes,
            filetype="pdf"
        ) as pdf:
            text = "\n".join(
                page.get_text("text")
                for page in pdf
            )

    elif filename.endswith(".docx"):
        document = Document(BytesIO(file_bytes))

        blocks = []
        for block in document.iter_inner_content():
            if isinstance(block, Table):
                blocks.extend(cell.text for row in block.rows for cell in row.cells)
            else:
                blocks.append(block.text)
        text = "\n".join(blocks)

    elif filename.endswith(".txt"):
        try:
            text = file_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError(
                "TXT file must use UTF-8 encoding."
            )

    else:
        raise ValueError(
            "Unsupported file type. Use PDF, DOCX, or TXT."
        )

    text = text.strip()

    if not text:
        if filename.endswith(".pdf"):
            raise ValueError(
                "This PDF has no selectable text. Apply OCR or upload a DOCX or TXT version."
            )
        raise ValueError(
            "No readable text found in the file."
        )

    if len(text) > MAX_TEXT_LENGTH:
        raise ValueError(
            "Lesson is too long. Use a shorter file "
            "or divide it into smaller sections."
        )

    return text
