"""
Document Parser and Semantic Chunker for Educational Study Material.
Supports PDF (pypdf), DOCX (python-docx), TXT, and Markdown files.
"""

import csv
import io
import re
from pathlib import Path
from typing import List, Dict, Any, Optional
try:
    import pypdf
except ImportError:
    pypdf = None

try:
    import docx
except ImportError:
    docx = None

try:
    from pptx import Presentation
except ImportError:
    Presentation = None

try:
    import openpyxl
except ImportError:
    openpyxl = None

try:
    import pandas as pd
except ImportError:
    pd = None

from app.pipeline.components import Document


class DocumentParser:
    """Parses arbitrary study documents and chunks them into indexable passages."""

    def __init__(self, chunk_size_words: int = 150, overlap_words: int = 30):
        self.chunk_size_words = chunk_size_words
        self.overlap_words = overlap_words

    def parse_pdf(self, file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
        if pypdf is None:
            return []
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        pages_data = []
        for idx, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                pages_data.append({
                    "page_num": idx + 1,
                    "text": text,
                    "source": filename
                })
        return pages_data

    def parse_docx(self, file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
        if docx is None:
            return []
        doc = docx.Document(io.BytesIO(file_bytes))
        paragraphs = []
        current_heading = "General"
        section_idx = 1

        for p in doc.paragraphs:
            text = p.text.strip()
            if not text:
                continue
            if p.style and "heading" in p.style.name.lower():
                current_heading = text
            else:
                paragraphs.append({
                    "section_num": section_idx,
                    "section_title": current_heading,
                    "text": text,
                    "source": filename
                })
                section_idx += 1
        return paragraphs

    def parse_pptx(self, file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
        if not Presentation:
            return []
        prs = Presentation(io.BytesIO(file_bytes))
        slides_data = []
        for idx, slide in enumerate(prs.slides):
            slide_texts = []
            title = f"Slide {idx + 1}"
            for shape in slide.shapes:
                if shape.has_text_frame:
                    t = shape.text.strip()
                    if t:
                        slide_texts.append(t)
            combined_text = "\n".join(slide_texts).strip()
            if combined_text:
                slides_data.append({
                    "section_num": idx + 1,
                    "section_title": title,
                    "text": combined_text,
                    "source": filename
                })
        return slides_data

    def parse_excel(self, file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
        ext = Path(filename).suffix.lower()
        sections = []
        if ext == ".csv":
            if pd is not None:
                df = pd.read_csv(io.BytesIO(file_bytes))
                text_summary = df.to_string(index=False)
                sections.append({"section_num": 1, "section_title": "CSV Dataset", "text": text_summary, "source": filename})
            else:
                text = file_bytes.decode("utf-8", errors="ignore")
                reader = list(csv.reader(io.StringIO(text)))
                if len(reader) >= 2:
                    headers = reader[0]
                    lines = ["CSV Dataset"]
                    for r_idx, row in enumerate(reader[1:], start=1):
                        row_items = [f"{headers[i]}: {val}" for i, val in enumerate(row) if i < len(headers) and str(val).strip()]
                        if row_items:
                            lines.append(f"Row {r_idx} contains " + ", ".join(row_items) + ".")
                    sections.append({"section_num": 1, "section_title": "CSV Dataset", "text": "\n".join(lines), "source": filename})
                else:
                    sections.extend(self.parse_text(text, filename))
        else:
            if pd is not None:
                excel_file = pd.ExcelFile(io.BytesIO(file_bytes))
                for s_idx, sheet_name in enumerate(excel_file.sheet_names):
                    df = pd.read_excel(excel_file, sheet_name=sheet_name)
                    lines = [f"Table Sheet: {sheet_name}"]
                    for r_idx, row in df.iterrows():
                        row_items = [f"{col}: {val}" for col, val in row.items() if pd.notna(val)]
                        if row_items:
                            lines.append(f"Row {r_idx + 1} contains " + ", ".join(row_items) + ".")
                    content = "\n".join(lines)
                    if len(content.strip()) > 15:
                        sections.append({
                            "section_num": s_idx + 1,
                            "section_title": f"Sheet {sheet_name}",
                            "text": content,
                            "source": filename
                        })
            elif openpyxl is not None:
                wb = openpyxl.load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
                for s_idx, sheet_name in enumerate(wb.sheetnames):
                    ws = wb[sheet_name]
                    rows = list(ws.iter_rows(values_only=True))
                    if not rows:
                        continue
                    headers = [str(h) if h is not None else f"Col{i+1}" for i, h in enumerate(rows[0])]
                    lines = [f"Table Sheet: {sheet_name}"]
                    for r_idx, row in enumerate(rows[1:], start=1):
                        row_items = [f"{headers[i]}: {val}" for i, val in enumerate(row) if i < len(headers) and val is not None and str(val).strip()]
                        if row_items:
                            lines.append(f"Row {r_idx} contains " + ", ".join(row_items) + ".")
                    content = "\n".join(lines)
                    if len(content.strip()) > 15:
                        sections.append({
                            "section_num": s_idx + 1,
                            "section_title": f"Sheet {sheet_name}",
                            "text": content,
                            "source": filename
                        })
        return sections

    def parse_text(self, text_content: str, filename: str = "notes.txt") -> List[Dict[str, Any]]:
        # Split by double line breaks / paragraphs
        paragraphs = [p.strip() for p in text_content.split("\n\n") if len(p.strip()) > 15]
        return [
            {"section_num": idx + 1, "text": p, "source": filename}
            for idx, p in enumerate(paragraphs)
        ]

    def chunk_text(self, text: str, meta: Dict[str, Any], doc_id_prefix: str = "chunk") -> List[Document]:
        words = text.split()
        if len(words) <= self.chunk_size_words:
            return [Document(
                id=f"{doc_id_prefix}_001",
                title=f"{meta.get('source', 'Document')} - Section {meta.get('page_num', meta.get('section_num', 1))}",
                content=text,
                meta=meta
            )]

        chunks: List[Document] = []
        idx = 0
        chunk_num = 1
        while idx < len(words):
            chunk_words = words[idx : idx + self.chunk_size_words]
            chunk_str = " ".join(chunk_words)
            chunks.append(Document(
                id=f"{doc_id_prefix}_{chunk_num:03d}",
                title=f"{meta.get('source', 'Document')} (Part {chunk_num})",
                content=chunk_str,
                meta={**meta, "chunk_index": chunk_num}
            ))
            chunk_num += 1
            idx += (self.chunk_size_words - self.overlap_words)

        return chunks

    def process_file_bytes(self, file_bytes: bytes, filename: str, subject: str = "General") -> List[Document]:
        ext = Path(filename).suffix.lower()
        extracted_sections: List[Dict[str, Any]] = []

        if ext == ".pdf":
            extracted_sections = self.parse_pdf(file_bytes, filename)
        elif ext in [".docx", ".doc"]:
            extracted_sections = self.parse_docx(file_bytes, filename)
        elif ext in [".pptx", ".ppt"]:
            extracted_sections = self.parse_pptx(file_bytes, filename)
        elif ext in [".xlsx", ".xls", ".csv"]:
            extracted_sections = self.parse_excel(file_bytes, filename)
        else:
            # Fallback to UTF-8 text
            text = file_bytes.decode("utf-8", errors="ignore")
            extracted_sections = self.parse_text(text, filename)

        all_documents: List[Document] = []
        for i, sec in enumerate(extracted_sections):
            meta = {
                "source": filename,
                "subject": subject,
                "page": sec.get("page_num", sec.get("section_num", i + 1)),
                "section_title": sec.get("section_title", f"Section {i + 1}")
            }
            chunks = self.chunk_text(
                sec["text"],
                meta=meta,
                doc_id_prefix=f"doc_{Path(filename).stem[:8]}_{i+1}"
            )
            all_documents.extend(chunks)

        return all_documents
