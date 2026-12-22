from pathlib import Path

from pptx import Presentation


ROOT = Path(__file__).resolve().parents[1]


def test_presentation_exists_and_has_expected_sections():
    presentation = ROOT / "presentation.pptx"
    assert presentation.is_file()
    assert presentation.stat().st_size > 100_000

    deck = Presentation(presentation)
    assert len(deck.slides) >= 17

    text = "\n".join(
        shape.text
        for slide in deck.slides
        for shape in slide.shapes
        if hasattr(shape, "text")
    )
    assert "WiFi CSI-Based Human Fall Detection" in text
    assert "LOPO" in text
    assert "Approximate RBF" in text
    assert "Limitations" in text


def test_phase10_support_documents_exist():
    assert (ROOT / "presentation_guide.md").is_file()
    assert (ROOT / "submission_checklist.md").is_file()
