from __future__ import annotations

import logging

from .config import settings
from .rag import build_faiss_store, chunk_documents, load_pdf_documents, load_tabular_documents

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s - %(message)s")


def run_ingest() -> None:
    logging.info("Looking for PDFs in %s", settings.data_dir)
    pdf_docs = load_pdf_documents(settings.data_dir)
    logging.info("Looking for CSV/Excel files in %s", settings.tabular_dir)
    tabular_docs = load_tabular_documents(settings.tabular_dir)

    documents = pdf_docs + tabular_docs
    if not documents:
        logging.warning(
            "No documents found. Add PDFs to %s or CSV/Excel files to %s and re-run.",
            settings.data_dir,
            settings.tabular_dir,
        )
        return

    logging.info("Splitting %d documents into chunks", len(documents))
    chunks = chunk_documents(documents, settings=settings)
    logging.info("Created %d chunks. Building FAISS index...", len(chunks))
    index_path = build_faiss_store(chunks, settings=settings)
    logging.info("Vector store stored at %s", index_path)


if __name__ == "__main__":
    run_ingest()

