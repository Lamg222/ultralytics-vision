"""Tests for the ObjectDetector class."""

import pytest

from ultralytics_vision.core.detector import ObjectDetector


class TestObjectDetector:
    """Tests for ObjectDetector initialization and properties."""

    def test_init_default_model(self) -> None:
        """Test detector initializes with default model."""
        detector = ObjectDetector()
        assert detector.model_name == "yolov8n"
        assert detector.confidence == 0.5

    def test_init_custom_model(self) -> None:
        """Test detector initializes with custom model."""
        detector = ObjectDetector(model="yolov8s", confidence=0.7)
        assert detector.model_name == "yolov8s"
        assert detector.confidence == 0.7

    def test_init_invalid_model(self) -> None:
        """Test detector raises error for invalid model."""
        with pytest.raises(ValueError, match="Model must be one of"):
            ObjectDetector(model="invalid_model")

    def test_available_models(self) -> None:
        """Test available models list."""
        expected = ["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"]
        assert ObjectDetector.AVAILABLE_MODELS == expected

    def test_class_names_not_empty(self) -> None:
        """Test detector has class names loaded."""
        detector = ObjectDetector()
        assert len(detector.class_names) > 0
        assert "person" in detector.class_names
