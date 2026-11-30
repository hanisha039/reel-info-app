"""
tests/test_photo_link.py
Unit tests for Photo (analyze_image) and Link (analyze_link) input modes.
"""

from unittest.mock import MagicMock
import numpy as np
from PIL import Image

from src.pipeline import analyze_image, analyze_link, _parse_html_page
from src.manipulation import extract_image_provenance


def test_extract_image_provenance_missing_exif(tmp_path):
    img_path = tmp_path / "plain.png"
    Image.new("RGB", (120, 80), color=(10, 20, 30)).save(img_path)

    prov = extract_image_provenance(str(img_path))
    assert prov["has_provenance"] is False
    assert "No provenance data found" in prov["note"]
    assert prov["video_stream"]["resolution"] == "120x80"
    assert len(prov["missing_fields"]) == 4


def test_analyze_image_with_mocks(tmp_path, monkeypatch):
    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (200, 150), color=(255, 0, 0)).save(img_path)

    mock_ocr = MagicMock()
    mock_ocr.readtext.return_value = [
        ([[0, 0], [50, 0], [50, 20], [0, 20]], "Inception 2010", 0.95)
    ]

    monkeypatch.setattr("src.manipulation.score_frame_synthetic", lambda crop: 0.12)
    monkeypatch.setattr("src.identify.load_library", lambda: (_ for _ in ()).throw(FileNotFoundError()))
    monkeypatch.setattr("src.pipeline.verify_transcript_claims", lambda **kw: {"claims": [], "claims_verification": []})

    res = analyze_image(
        str(img_path),
        ocr_reader=mock_ocr,
        identify_library=None,
        verifier_mode="local",
    )

    data = res["data"]
    assert len(res["frames"]) == 1
    assert data["video_info"]["media_type"] == "photo"
    assert data["video_info"]["width"] == 200
    assert "Inception 2010" in data["ocr"]["lines"]
    assert data["manipulation"]["synthetic"]["average_score"] == 0.12


def test_parse_html_page():
    html = """
    <html>
      <head>
        <title>Fallback Title</title>
        <meta property="og:title" content="Water Facts" />
        <meta property="og:description" content="Water boils at 100 C at sea level." />
      </head>
      <body><p>Scientific explanation here.</p><script>ignore_me();</script></body>
    </html>
    """
    parsed = _parse_html_page(html)
    assert parsed["og_title"] == "Water Facts"
    assert "100 C" in parsed["og_description"]
    assert "ignore_me" not in parsed["body_text"]


def test_analyze_link_invalid_url():
    res = analyze_link("not-a-valid-url")
    assert "link" in res["data"]["errors"]
    assert res["frames"] == []


def test_analyze_link_html_mocked(monkeypatch):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"Content-Type": "text/html; charset=utf-8"}
    mock_resp.text = "<html><head><title>Solo Leveling</title></head><body><p>A popular manhwa.</p></body></html>"

    monkeypatch.setattr("requests.get", lambda *a, **kw: mock_resp)
    monkeypatch.setattr("src.pipeline.verify_transcript_claims", lambda **kw: {"claims": [], "claims_verification": []})

    res = analyze_link("https://example.com/article", verifier_mode="local")
    assert res["data"]["video_info"]["media_type"] == "link"
    assert "Solo Leveling" in res["data"]["ocr"]["lines"]
    assert res["data"]["errors"] == {}
