"""Shared test fixture: a tiny generated PDF, so no test ever needs the real book."""
import pytest
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


@pytest.fixture
def tiny_pdf(tmp_path):
    """A 6-page PDF with a running header, a page number footer, and two chapter bookmarks."""
    path = tmp_path / "tiny.pdf"
    c = canvas.Canvas(str(path), pagesize=letter)
    for page in range(1, 7):
        c.setFont("Helvetica", 9)
        c.drawString(72, 750, "Algorithms - Jeff Erickson")          # running header, identical on every page
        c.setFont("Helvetica", 11)
        c.drawString(72, 700, f"Body text of page {page}. " + "A heap supports insert in logarithmic time. " * 6)
        c.drawString(72, 40, str(page))                              # page number footer
        if page == 1:
            c.bookmarkPage("ch1")
            c.addOutlineEntry("Chapter 1: Recursion", "ch1", level=0)
        if page == 4:
            c.bookmarkPage("ch2")
            c.addOutlineEntry("Chapter 2: Sorting", "ch2", level=0)
        c.showPage()
    c.save()
    return path
