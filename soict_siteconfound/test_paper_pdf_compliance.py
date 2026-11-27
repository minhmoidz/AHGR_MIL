"""SoICT venue-compliance tests for the compiled manuscript.

The page limit is 12 pages *excluding references* (Springer CCIS/LNCS format).
A test that merely checks that the string "Conclusion" appears somewhere on
page 12 is not enough: the whole of the conclusion, and the Disclosure of
Interests that follows it, must sit inside the permitted main content.  These
tests therefore locate the first page on which the reference list begins and
assert that no main-text material survives past the limit.
"""
from __future__ import annotations

from pathlib import Path

import pytest

pypdf = pytest.importorskip("pypdf")

PDF = Path(__file__).resolve().parent / "manuscript" / "paper.pdf"
PAGE_LIMIT_EXCL_REFERENCES = 12


@pytest.fixture(scope="module")
def pages() -> list[str]:
    if not PDF.exists():
        pytest.skip(f"{PDF} not built; run tectonic paper.tex first")
    reader = pypdf.PdfReader(str(PDF))
    return [p.extract_text() or "" for p in reader.pages]


def _reference_start(pages: list[str]) -> int:
    """1-based index of the page on which the reference list begins."""
    for i, text in enumerate(pages):
        if "References" in text:
            return i + 1
    raise AssertionError("no page containing 'References' found in paper.pdf")


def test_content_ends_within_page_limit(pages):
    """All main content must end on or before page 12."""
    ref_page = _reference_start(pages)
    # Main content may share the reference page only if the references start it.
    if ref_page <= PAGE_LIMIT_EXCL_REFERENCES:
        return
    assert ref_page == PAGE_LIMIT_EXCL_REFERENCES + 1, (
        f"references begin on page {ref_page}; main content therefore occupies "
        f"{ref_page - 1} pages, over the {PAGE_LIMIT_EXCL_REFERENCES}-page limit"
    )
    page_lines = [l.strip() for l in pages[ref_page - 1].splitlines() if l.strip()]
    first_body_line = page_lines[0]
    # In Springer LNCS with running heads, the first line is the running head + page number
    if len(page_lines) > 1 and (
        "Patient-Disjoint" in first_body_line
        or "Anonymous" in first_body_line
        or first_body_line.endswith(str(ref_page))
        or first_body_line.startswith(str(ref_page))
    ):
        first_body_line = page_lines[1]
    assert first_body_line.startswith("References"), (
        f"page {ref_page} does not begin with the reference list, so main "
        "content spills past the page limit"
    )


def test_conclusion_and_disclosure_are_inside_the_limit(pages):
    """The *entire* conclusion and the disclosure must be within the limit.

    Checking only that the word 'Conclusion' appears by page 12 would pass even
    if the section body ran onto page 13.
    """
    last_content_page = max(
        i + 1
        for i, text in enumerate(pages)
        if "Conclusion" in text or "Disclosure of Interests" in text
    )
    assert last_content_page <= PAGE_LIMIT_EXCL_REFERENCES, (
        f"conclusion/disclosure material reaches page {last_content_page}, "
        f"past the {PAGE_LIMIT_EXCL_REFERENCES}-page main-content limit"
    )

    disclosure_pages = [
        i + 1 for i, text in enumerate(pages) if "Disclosure of Interests" in text
    ]
    assert disclosure_pages, "Disclosure of Interests statement not found"
    assert max(disclosure_pages) <= PAGE_LIMIT_EXCL_REFERENCES


def test_no_undefined_references(pages):
    """'??' marks an unresolved \\ref or \\cite."""
    offenders = [i + 1 for i, text in enumerate(pages) if "??" in text]
    assert not offenders, f"undefined references ('??') on pages {offenders}"
