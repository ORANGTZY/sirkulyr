#!/usr/bin/env python3
"""Parse SOP PDFs, chunk with section-aware metadata, embed locally (all-MiniLM-L6-v2, 384-d),
and index into PostgreSQL `sop_document_chunks` via pgvector.

Usage:
    python rag/ingest_sops.py              # generates PDFs if missing, then ingests into pgvector
    python rag/ingest_sops.py --regenerate # forces PDF regeneration before ingestion
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pgvector.psycopg2 import register_vector
from psycopg2.extras import execute_values
from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag import config as cfg  # noqa: E402
from rag.generate_sop_pdfs import SOP_CATALOG, generate_all  # noqa: E402

SECTION_RE = re.compile(r"\[Section\s+(\d+\.\d+)\]\s+([^\n(]+)")
SOP_ID_RE = re.compile(r"(SOP-CDU-\d{3})")


def parse_and_chunk_pdfs(sop_dir: Path = cfg.SOP_DIR, chunk_size: int = 620,
                         chunk_overlap: int = 90) -> list[dict]:
    """Extract text page-by-page, preserve `[Section X.Y]` headers, and split into chunks."""
    catalog_by_file = {d.filename: d for d in SOP_CATALOG}
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n[Section ", "\n\n", "\n", ". ", " "],
    )

    pdf_files = sorted(sop_dir.glob("SOP-CDU-*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No SOP PDFs found in {sop_dir}. Run rag/generate_sop_pdfs.py first.")

    records: list[dict] = []
    for pdf_path in pdf_files:
        meta_doc = catalog_by_file.get(pdf_path.name)
        m_id = SOP_ID_RE.search(pdf_path.name)
        sop_id = meta_doc.sop_id if meta_doc else (m_id.group(1) if m_id else pdf_path.stem)
        title = meta_doc.title if meta_doc else pdf_path.stem

        reader = PdfReader(str(pdf_path))
        chunk_idx = 0
        last_section = "1.0"
        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = (page.extract_text() or "").strip()
            if not raw_text:
                continue
            # Ensure section headers start on clean boundaries for the splitter
            normalised = re.sub(r"\s*(\[Section\s+\d+\.\d+\])", r"\n\1", raw_text).strip()
            for piece in splitter.split_text(normalised):
                piece_clean = re.sub(r"\s+", " ", piece).strip()
                if len(piece_clean) < 40:
                    continue
                sec_match = SECTION_RE.search(piece_clean)
                if sec_match:
                    last_section = f"{sec_match.group(1)} {sec_match.group(2).strip()}"
                sec_code = last_section.split()[0]
                chunk_id = f"{sop_id}-P{page_num}-C{chunk_idx:02d}"
                records.append(
                    {
                        "chunk_id": chunk_id,
                        "sop_id": sop_id,
                        "doc_filename": pdf_path.name,
                        "title": title,
                        "section": last_section,
                        "section_code": sec_code,
                        "page_number": page_num,
                        "chunk_index": chunk_idx,
                        "content": piece_clean,
                        "metadata": {
                            "sop_id": sop_id,
                            "section_code": sec_code,
                            "page_number": page_num,
                            "doc_filename": pdf_path.name,
                        },
                    }
                )
                chunk_idx += 1
    return records


def ingest_to_pgvector(records: list[dict]) -> int:
    """Embed chunks with local HuggingFace model and upsert into `sop_document_chunks`."""
    embedder = cfg.get_embeddings()
    texts = [
        f"{r['sop_id']} | {r['title']} | Section {r['section']}\n{r['content']}"
        for r in records
    ]
    vectors = embedder.embed_documents(texts)
    if not vectors or len(vectors[0]) != cfg.EMBEDDING_DIM:
        raise ValueError(f"Expected {cfg.EMBEDDING_DIM}-d embeddings, got {len(vectors[0]) if vectors else 0}")

    conn = cfg.admin_conn()
    try:
        with conn, conn.cursor() as cur:
            # Ensure schema (extension + sop_document_chunks + read-only grants) exists idempotently
            cur.execute((cfg.ROOT / "data" / "schema.sql").read_text(encoding="utf-8"))
            register_vector(conn)
            cur.execute("TRUNCATE TABLE sop_document_chunks")
            rows = [
                (
                    r["chunk_id"],
                    r["sop_id"],
                    r["doc_filename"],
                    r["title"],
                    r["section"],
                    r["page_number"],
                    r["chunk_index"],
                    r["content"],
                    json.dumps(r["metadata"]),
                    vec,
                )
                for r, vec in zip(records, vectors)
            ]
            execute_values(
                cur,
                """
                INSERT INTO sop_document_chunks (
                    chunk_id, sop_id, doc_filename, title, section,
                    page_number, chunk_index, content, metadata, embedding
                ) VALUES %s
                """,
                rows,
            )
            cur.execute("ANALYZE sop_document_chunks")
            cur.execute("SELECT COUNT(*), COUNT(DISTINCT sop_id) FROM sop_document_chunks")
            n_chunks, n_docs = cur.fetchone()
        print(f"Indexed {n_chunks} chunks across {n_docs} SOP documents into PostgreSQL pgvector.")
        return int(n_chunks)
    finally:
        conn.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--regenerate", action="store_true", help="Regenerate SOP PDFs before indexing")
    ap.add_argument("--no-db", action="store_true", help="Only parse and chunk PDFs without DB write")
    args = ap.parse_args()

    if args.regenerate or not list(cfg.SOP_DIR.glob("SOP-CDU-*.pdf")):
        generate_all(cfg.SOP_DIR)
    records = parse_and_chunk_pdfs(cfg.SOP_DIR)
    print(f"Parsed {len(records)} chunks from {cfg.SOP_DIR}")
    if not args.no_db:
        ingest_to_pgvector(records)


if __name__ == "__main__":
    main()
