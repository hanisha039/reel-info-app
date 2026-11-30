"""
tests/test_manipulation.py
Unit tests for Task 9: Manipulation check (synthetic media, provenance metadata, context helper).

As required by Task 9: the classifier is mocked in all tests.
"""

import numpy as np
import pytest
from unittest.mock import patch, MagicMock
from PIL import Image

from src.manipulation import (
    detect_faces,
    get_analysis_crop,
    score_frame_synthetic,
    analyze_keyframes_synthetic,
    extract_provenance,
    check_video_manipulation,
)


def test_detect_faces_empty_frame():
    assert detect_faces(None) == []
    assert detect_faces(np.array([], dtype=np.uint8)) == []


def test_detect_faces_mocked():
    fake_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    with patch("src.manipulation.get_face_cascade") as mock_get_cascade:
        mock_cascade = MagicMock()
        mock_cascade.detectMultiScale.return_value = [[10, 10, 40, 40]]
        mock_get_cascade.return_value = mock_cascade

        faces = detect_faces(fake_frame)
        assert len(faces) == 1
        assert faces[0] == (10, 10, 40, 40)


def test_get_analysis_crop_face_found():
    fake_frame = np.zeros((200, 200, 3), dtype=np.uint8)
    fake_faces = [(20, 20, 50, 50)]

    crop, face_detected = get_analysis_crop(fake_frame, fake_faces, margin_ratio=0.1)
    assert face_detected is True
    assert isinstance(crop, Image.Image)
    # Cropped width should be larger than 50 due to margin
    assert crop.width >= 50
    assert crop.height >= 50


def test_get_analysis_crop_no_face():
    fake_frame = np.zeros((100, 150, 3), dtype=np.uint8)
    crop, face_detected = get_analysis_crop(fake_frame, [])
    assert face_detected is False
    assert isinstance(crop, Image.Image)
    assert crop.size == (150, 100)


def test_score_frame_synthetic_mocked():
    fake_image = Image.new("RGB", (224, 224), color="blue")

    mock_processor = MagicMock()
    mock_processor.return_value = {"pixel_values": MagicMock()}

    mock_model = MagicMock()
    # Mock logits: class 0 (Real) = 1.0, class 1 (Fake) = 3.0 -> Fake probability is high (~0.88)
    import torch
    mock_model.return_value.logits = torch.tensor([[1.0, 3.0]])
    mock_model.config.id2label = {0: "Real", 1: "Fake"}

    with patch("src.manipulation._load_deepfake_classifier", return_value=(mock_processor, mock_model)):
        score = score_frame_synthetic(fake_image)
        assert 0.80 <= score <= 0.95


def test_analyze_keyframes_synthetic_mocked():
    frame1 = (0.5, np.zeros((100, 100, 3), dtype=np.uint8))
    frame2 = (1.5, np.zeros((100, 100, 3), dtype=np.uint8))

    with patch("src.manipulation.detect_faces", return_value=[]):
        with patch("src.manipulation.score_frame_synthetic", side_effect=[0.40, 0.60]):
            res = analyze_keyframes_synthetic([frame1, frame2])
            assert res["status"] == "ok"
            assert res["average_score"] == 0.50
            assert "possible synthetic-media signal: 0.50" in res["summary_label"]
            assert len(res["frame_results"]) == 2
            assert res["frame_results"][0]["synthetic_score"] == 0.40
            assert res["frame_results"][1]["synthetic_score"] == 0.60


def test_extract_provenance_missing_metadata(tmp_path):
    fake_video = tmp_path / "fake.mp4"
    fake_video.write_bytes(b"mock video data")

    with patch("av.open") as mock_av_open:
        mock_container = MagicMock()
        mock_container.metadata = {}  # No provenance data
        mock_stream = MagicMock()
        mock_stream.type = "video"
        mock_stream.width = 720
        mock_stream.height = 1280
        mock_stream.average_rate = 30.0
        mock_stream.codec_context.name = "h264"
        mock_stream.metadata = {}
        mock_container.streams = [mock_stream]
        mock_av_open.return_value = mock_container

        prov = extract_provenance(str(fake_video))
        assert prov["has_provenance"] is False
        assert prov["note"] == "No provenance data found. This does not mean the video is fake."
        assert "Creation timestamp / original recording date" in prov["missing_fields"]
        assert prov["video_stream"]["resolution"] == "720x1280"


def test_extract_provenance_with_camera_data(tmp_path):
    fake_video = tmp_path / "camera.mp4"
    fake_video.write_bytes(b"mock video data")

    with patch("av.open") as mock_av_open:
        mock_container = MagicMock()
        mock_container.metadata = {"creation_time": "2024-05-01T12:00:00Z", "model": "Sony A7S III"}
        mock_stream = MagicMock()
        mock_stream.type = "video"
        mock_stream.width = 1920
        mock_stream.height = 1080
        mock_stream.average_rate = 60.0
        mock_stream.codec_context.name = "hevc"
        mock_stream.metadata = {}
        mock_container.streams = [mock_stream]
        mock_av_open.return_value = mock_container

        prov = extract_provenance(str(fake_video))
        assert prov["has_provenance"] is True
        assert "provenance tags were found" in prov["note"]


def test_check_video_manipulation_end_to_end(tmp_path):
    fake_video = tmp_path / "sample.mp4"
    fake_video.write_bytes(b"data")
    frames = [(0.0, np.zeros((100, 100, 3), dtype=np.uint8))]

    with patch("src.manipulation.analyze_keyframes_synthetic") as mock_synth:
        with patch("src.manipulation.extract_provenance") as mock_prov:
            mock_synth.return_value = {"average_score": 0.25, "status": "ok"}
            mock_prov.return_value = {"has_provenance": False, "note": "No provenance data found. This does not mean the video is fake."}

            res = check_video_manipulation(str(fake_video), frames)
            assert "synthetic" in res
            assert "provenance" in res
            assert res["synthetic"]["average_score"] == 0.25
            assert res["provenance"]["has_provenance"] is False
