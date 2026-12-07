
from pathlib import Path
import csv
import json

import pymupdf
from docx import Document
from openpyxl import load_workbook
from pptx import Presentation
from bs4 import BeautifulSoup


def load_document(file_path):
    """
    Extract text from supported document formats.

    Returns:
        List of dictionaries containing text and metadata.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = path.suffix.lower()
    records = []

    def add_record(text, location=None):
        text = str(text).strip()

        if text:
            metadata = {
                "source": path.name,
                "file_type": extension.lstrip(".")
            }

            if location is not None:
                metadata["location"] = str(location)

            records.append({
                "text": text,
                "metadata": metadata
            })

    # PDF
    if extension == ".pdf":
        with pymupdf.open(path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                add_record(
                    page.get_text(),
                    f"Page {page_number}"
                )

    # TXT and Markdown
    elif extension in [".txt", ".md"]:
        content = path.read_text(encoding="utf-8", errors="replace")
        add_record(content)

    # Word
    elif extension == ".docx":
        document = Document(path)

        paragraphs = [
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        for table in document.tables:
            for row in table.rows:
                paragraphs.append(
                    " | ".join(cell.text for cell in row.cells)
                )

        add_record("\n".join(paragraphs))

    # Excel
    elif extension == ".xlsx":
        workbook = load_workbook(
            path,
            read_only=True,
            data_only=True
        )

        try:
            for sheet in workbook.worksheets:
                rows = []

                for row in sheet.iter_rows(values_only=True):
                    values = [
                        str(value)
                        for value in row
                        if value is not None
                    ]

                    if values:
                        rows.append(" | ".join(values))

                add_record(
                    "\n".join(rows),
                    f"Sheet: {sheet.title}"
                )
        finally:
            workbook.close()

    # PowerPoint
    elif extension == ".pptx":
        presentation = Presentation(path)

        for slide_number, slide in enumerate(
            presentation.slides,
            start=1
        ):
            slide_text = []

            for shape in slide.shapes:
                if shape.has_text_frame:
                    slide_text.append(shape.text)

                if shape.has_table:
                    for row in shape.table.rows:
                        slide_text.append(
                            " | ".join(
                                cell.text for cell in row.cells
                            )
                        )

            add_record(
                "\n".join(slide_text),
                f"Slide {slide_number}"
            )

    # CSV
    elif extension == ".csv":
        with open(
            path,
            "r",
            encoding="utf-8-sig",
            errors="replace",
            newline=""
        ) as file:
            reader = csv.reader(file)
            rows = [
                " | ".join(row)
                for row in reader
            ]

        add_record("\n".join(rows))

    # HTML
    elif extension in [".html", ".htm"]:
        content = path.read_text(
            encoding="utf-8",
            errors="replace"
        )

        soup = BeautifulSoup(content, "html.parser")

        for element in soup([
            "script", "style", "noscript"
        ]):
            element.decompose()

        add_record(soup.get_text(separator="\n"))

    # JSON
    elif extension == ".json":
        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:
            content = json.load(file)

        add_record(
            json.dumps(content, ensure_ascii=False, indent=2)
        )

    else:
        raise ValueError(
            f"Unsupported document format: {extension}"
        )

    return records
