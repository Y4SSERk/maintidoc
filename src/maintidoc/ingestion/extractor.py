"""PDF document parser extracting text, tables, and figures with PyMuPDF."""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image

from maintidoc.domain.models import ElementType, ExtractedChunk


def ensure_unique_element_ids(chunks: list[ExtractedChunk]) -> list[ExtractedChunk]:
    """Guarantee element_id uniqueness within a revision.

    Element IDs key both PostgreSQL rows and deterministic Qdrant point IDs, so a collision
    would silently overwrite a vector. Duplicates get a page prefix, then a numeric suffix.
    """
    seen: set[str] = set()
    for chunk in chunks:
        candidate = chunk.element_id
        if candidate in seen:
            candidate = f"P{chunk.page_number:02d}-{chunk.element_id}"
            n = 2
            while candidate in seen:
                candidate = f"P{chunk.page_number:02d}-{chunk.element_id}-{n}"
                n += 1
            chunk.structured_data.setdefault("original_element_id", chunk.element_id)
            chunk.element_id = candidate
        seen.add(candidate)
    return chunks


class PDFExtractor:
    """Extracts structured text paragraphs, table rows, and figures from PDF technical manuals."""

    def __init__(self, low_text_threshold: int = 50) -> None:
        self.low_text_threshold = low_text_threshold

    def extract(self, pdf_path: str | Path) -> list[ExtractedChunk]:
        """Extract all searchable elements from the PDF file.

        Returns an ordered list of ExtractedChunk objects with provenance metadata.
        """
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")

        doc = pymupdf.open(str(path))
        chunks: list[ExtractedChunk] = []

        try:
            for page_idx in range(len(doc)):
                page_number = page_idx + 1
                page = doc[page_idx]

                page_chunks = self._process_page(page, page_number)
                chunks.extend(page_chunks)
        finally:
            doc.close()

        return ensure_unique_element_ids(chunks)

    def _process_page(self, page: pymupdf.Page, page_number: int) -> list[ExtractedChunk]:
        """Process a single PDF page extracting tables, text blocks, and figures."""
        page_chunks: list[ExtractedChunk] = []
        raw_text = page.get_text().strip()

        # Check for scanned or low-text page
        if len(raw_text) < self.low_text_threshold:
            ocr_chunk = self._handle_scanned_page(page, page_number)
            return [ocr_chunk]

        # 1. Extract tables first and record their bounding boxes
        table_rects: list[pymupdf.Rect] = []
        tables = page.find_tables()
        for tab_idx, table in enumerate(tables.tables, start=1):
            table_rects.append(pymupdf.Rect(table.bbox))
            table_chunks = self._extract_table_rows(table, page_number, tab_idx)
            page_chunks.extend(table_chunks)

        # 2. Extract embedded figures
        fig_chunks = self._extract_figures(page, page_number)
        page_chunks.extend(fig_chunks)

        # 3. Extract text paragraphs outside table areas
        para_chunks = self._extract_paragraphs(page, page_number, table_rects)
        page_chunks.extend(para_chunks)

        return page_chunks

    def _extract_table_rows(
        self, table: Any, page_number: int, tab_idx: int
    ) -> list[ExtractedChunk]:
        """Extract individual rows from a table as searchable elements."""
        rows_chunks: list[ExtractedChunk] = []
        extracted_data = table.extract()
        if not extracted_data or len(extracted_data) < 2:
            return rows_chunks

        headers = [
            str(h).strip() if h is not None else f"Col_{i}" for i, h in enumerate(extracted_data[0])
        ]

        for row_idx, row in enumerate(extracted_data[1:], start=1):
            row_dict: dict[str, Any] = {}
            row_text_parts: list[str] = []

            for h, cell in zip(headers, row, strict=False):
                val = str(cell).strip() if cell is not None else ""
                row_dict[h] = val
                if val:
                    row_text_parts.append(f"{h}: {val}")

            row_content = " | ".join(row_text_parts)
            if not row_content.strip():
                continue

            element_id = f"P{page_number:02d}-TAB{tab_idx:02d}-R{row_idx:02d}"
            content_hash = hashlib.sha256(row_content.encode("utf-8")).hexdigest()

            rows_chunks.append(
                ExtractedChunk(
                    element_id=element_id,
                    element_type=ElementType.TABLE_ROW,
                    page_number=page_number,
                    content_text=row_content,
                    structured_data={
                        "headers": headers,
                        "row_data": row_dict,
                        "table_index": tab_idx,
                        "row_index": row_idx,
                    },
                    content_hash_sha256=content_hash,
                )
            )

        return rows_chunks

    def _extract_figures(self, page: pymupdf.Page, page_number: int) -> list[ExtractedChunk]:
        """Extract embedded images, figure IDs (e.g. FIG-01), and captions."""
        fig_chunks: list[ExtractedChunk] = []
        images = page.get_images()
        if not images:
            return fig_chunks

        page_text = page.get_text()

        # Prefer the label *defined* on this page ("FIG-04 : caption"), not one merely mentioned.
        defined = re.findall(r"^\s*(FIG-\d+)\s*[:\-\u2013]", page_text, re.MULTILINE)
        fig_refs = defined or re.findall(r"FIG-\d+", page_text)
        is_technical = bool(fig_refs)
        default_fig_id = fig_refs[0] if is_technical else f"FIG-P{page_number:02d}"

        # Find caption line
        caption = ""
        for line in page_text.splitlines():
            line_s = line.strip()
            if default_fig_id in line_s:
                caption = line_s
                break

        image_kind = (
            "technical_diagram"
            if is_technical
            else ("cover_illustration" if page_number == 1 else "illustration")
        )

        for img_idx, img_info in enumerate(images, start=1):
            xref = img_info[0]
            base_image = page.parent.extract_image(xref)
            image_bytes = base_image.get("image")

            if not image_bytes:
                continue

            # Standardize image to PNG
            png_bytes = self._convert_to_png(image_bytes)
            img_hash = hashlib.sha256(png_bytes).hexdigest()

            fig_id = default_fig_id if img_idx == 1 else f"{default_fig_id}_{img_idx}"
            content_text = f"Figure {fig_id}: {caption}" if caption else f"Figure {fig_id}"

            fig_chunks.append(
                ExtractedChunk(
                    element_id=fig_id,
                    element_type=ElementType.FIGURE,
                    page_number=page_number,
                    content_text=content_text,
                    structured_data={
                        "figure_id": fig_id,
                        "caption": caption,
                        "image_format": "png",
                        "width": base_image.get("width"),
                        "height": base_image.get("height"),
                        "is_technical_diagram": is_technical,
                        "image_kind": image_kind,
                    },
                    content_hash_sha256=img_hash,
                    image_bytes=png_bytes,
                    image_format="png",
                    caption=caption,
                )
            )

        return fig_chunks

    def _extract_paragraphs(
        self, page: pymupdf.Page, page_number: int, table_rects: list[pymupdf.Rect]
    ) -> list[ExtractedChunk]:
        """Extract text paragraphs, excluding regions covered by tables and headers/footers."""
        para_chunks: list[ExtractedChunk] = []
        blocks = page.get_text("blocks")
        para_idx = 1

        for block in blocks:
            # block format: (x0, y0, x1, y1, text, block_no, block_type)
            if len(block) < 5 or block[6] != 0:  # 0 indicates text block
                continue

            rect = pymupdf.Rect(block[:4])
            text = block[4].strip()

            # Skip header / footer lines
            if self._is_header_or_footer(text, page_number):
                continue

            # Skip if text block overlaps significantly with any extracted table
            if any(rect.intersects(t_rect) for t_rect in table_rects):
                continue

            # Skip pure figure caption lines already captured with figures
            if re.match(r"^FIG-\d+\s*:", text):
                continue

            if len(text) < 15:  # Skip tiny fragments
                continue

            element_id = f"P{page_number:02d}-PARA-{para_idx:02d}"
            content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

            para_chunks.append(
                ExtractedChunk(
                    element_id=element_id,
                    element_type=ElementType.TEXT_PARA,
                    page_number=page_number,
                    content_text=text,
                    structured_data={"block_rect": [rect.x0, rect.y0, rect.x1, rect.y1]},
                    content_hash_sha256=content_hash,
                )
            )
            para_idx += 1

        return para_chunks

    def _handle_scanned_page(self, page: pymupdf.Page, page_number: int) -> ExtractedChunk:
        """Handle a page with low text content via selective fallback."""
        pix = page.get_pixmap(dpi=150)
        png_bytes = pix.tobytes("png")
        img_hash = hashlib.sha256(png_bytes).hexdigest()
        element_id = f"P{page_number:02d}-OCR-01"

        raw_text = page.get_text().strip()
        text_content = (
            f"[SCANNED_PAGE] {raw_text}"
            if raw_text
            else f"[UNREADABLE_SCANNED_PAGE] Page {page_number}"
        )

        return ExtractedChunk(
            element_id=element_id,
            element_type=ElementType.OCR_PAGE,
            page_number=page_number,
            content_text=text_content,
            structured_data={"is_scanned": True, "raw_length": len(raw_text)},
            content_hash_sha256=img_hash,
            image_bytes=png_bytes,
            image_format="png",
        )

    def _convert_to_png(self, img_bytes: bytes) -> bytes:
        """Convert arbitrary image bytes into normalized PNG bytes."""
        try:
            with Image.open(io.BytesIO(img_bytes)) as img:
                out = io.BytesIO()
                img.save(out, format="PNG")
                return out.getvalue()
        except Exception:
            return img_bytes

    def _is_header_or_footer(self, text: str, page_number: int) -> bool:
        """Check if a text block is a running header or footer."""
        normalized = text.replace(" ", "").lower()
        if (f"page{page_number}" in normalized or f"page:{page_number}" in normalized) and (
            "san-man-001" in normalized or "maintidoc" in normalized
        ):
            return True
        return normalized in (f"page{page_number}", str(page_number))
