"""Document keys of the evaluation questions, matched to the corpus.

The question file spells a few file names in a different Unicode form than documents.csv (for example
full-width and half-width brackets), so keys are compared after NFKC normalisation.
"""
from __future__ import annotations

import unicodedata


def norm_key(key: str) -> str:
    return unicodedata.normalize("NFKC", key)


def gold_page(domain: str, file_name: str, page) -> tuple[str, int]:
    """(normalised document key, page) of a question's labelled answer page."""
    return norm_key(f"{domain}/{file_name}"), int(page)


def page_of(doc_key: str, page) -> tuple[str, int]:
    """(normalised document key, page) of a retrieved passage, comparable with gold_page()."""
    return norm_key(doc_key), int(page)
