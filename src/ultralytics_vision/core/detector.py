"""Object detection using YOLOv8 and YOLO-World (open vocabulary)."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from ultralytics import YOLO


# Default classes for YOLO-World open vocabulary detection
DEFAULT_WORLD_CLASSES = [
    # People
    "person", "face", "hand",
    # Vehicles
    "bicycle", "car", "motorcycle", "bus", "truck", "boat", "airplane",
    # Animals
    "dog", "cat", "bird", "horse", "cow", "sheep", "fish",
    # Electronics
    "laptop", "computer", "keyboard", "mouse", "cell phone", "phone",
    "monitor", "screen", "tv", "tablet", "headphones", "earbuds",
    "camera", "speaker", "charger", "cable", "usb",
    # Accessories
    "watch", "wristwatch", "glasses", "sunglasses", "hat", "cap",
    "backpack", "bag", "handbag", "wallet", "umbrella",
    # Food & Drink
    "pizza", "sandwich", "burger", "apple", "banana", "orange",
    "cake", "donut", "coffee", "cup", "bottle", "glass", "plate",
    "bowl", "fork", "knife", "spoon",
    # Furniture & Home
    "chair", "table", "desk", "couch", "bed", "lamp", "door",
    "window", "shelf", "pillow", "clock",
    # Office
    "book", "pen", "pencil", "notebook", "paper",
    # Clothing
    "shoe", "sneaker", "shirt", "jacket",
    # Sports
    "ball", "tennis racket", "skateboard",
    # Other
    "key", "scissors", "remote control", "toy", "plant", "flower", "vase",
    "box", "sign", "flag", "mirror",
]


class DetectionResult:
    """Container for detection results."""

    def __init__(self, results: Any) -> None:
        self._results = results
        self._result = results[0] if results else None

    @property
    def boxes(self) -> list[dict[str, Any]]:
        """Get detected bounding boxes with class info."""
        if self._result is None or self._result.boxes is None:
            return []

        detections = []
        boxes = self._result.boxes
        names = self._result.names

        for box in boxes:
            cls_id = int(box.cls[0])
            detections.append({
                "class_id": cls_id,
                "class_name": names[cls_id],
                "confidence": float(box.conf[0]),
                "bbox": box.xyxy[0].tolist(),
            })

        return detections

    @property
    def names(self) -> list[str]:
        """Get list of detected class names."""
        return [d["class_name"] for d in self.boxes]

    @property
    def count(self) -> int:
        """Get number of detections."""
        return len(self.boxes)

    @property
    def annotated_image(self) -> NDArray[np.uint8]:
        """Get image with bounding boxes drawn."""
        if self._result is None:
            raise ValueError("No detection results available")
        return self._result.plot()

    def summary(self) -> dict[str, int]:
        """Get count of each detected class."""
        counts: dict[str, int] = {}
        for detection in self.boxes:
            name = detection["class_name"]
            counts[name] = counts.get(name, 0) + 1
        return counts


class ObjectDetector:
    """YOLOv8 / YOLO-World object detector."""

    AVAILABLE_MODELS = ["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"]
    WORLD_MODELS = [
        "yolov8s-worldv2",
        "yolov8m-worldv2",
        "yolov8l-worldv2",
        "yolov8x-worldv2",
    ]
    ALL_MODELS = AVAILABLE_MODELS + WORLD_MODELS

    def __init__(
        self,
        model: str = "yolov8x-worldv2",
        confidence: float = 0.15,
        imgsz: int = 640,
        classes: list[str] | None = None,
    ) -> None:
        if model not in self.ALL_MODELS:
            raise ValueError(
                f"Model must be one of {self.ALL_MODELS}, got '{model}'"
            )

        self.model_name = model
        self.confidence = confidence
        self.imgsz = imgsz
        self.is_world = "world" in model
        self._model = YOLO(f"{model}.pt")

        # Set custom classes for YOLO-World
        if self.is_world:
            self._classes = classes or DEFAULT_WORLD_CLASSES
            self._model.set_classes(self._classes)
        else:
            self._classes = list(self._model.names.values())

    def set_classes(self, classes: list[str]) -> None:
        """Set custom detection classes (YOLO-World only)."""
        if not self.is_world:
            return
        self._classes = classes
        self._model.set_classes(classes)

    def detect_image(
        self, image: str | Path | NDArray[np.uint8] | Image.Image
    ) -> DetectionResult:
        """Detect objects in an image."""
        results = self._model(
            image,
            conf=self.confidence,
            imgsz=self.imgsz,
        )
        return DetectionResult(results)

    def detect_webcam(
        self,
        camera_id: int = 0,
        window_name: str = "YOLO Detection",
        blur_background: bool = False,
        bg_opacity: float = 0.3,
        blur_strength: int = 45,
    ) -> None:
        """Run real-time detection on webcam feed.

        Args:
            camera_id: Camera device ID
            window_name: OpenCV window name
            blur_background: Enable background blur/dimming
            bg_opacity: Background darkness (0.0=black, 1.0=normal)
            blur_strength: Blur intensity (odd number, higher=more blur)

        Press 'q' to quit, 'b' to toggle background blur.
        """
        cap = cv2.VideoCapture(camera_id)

        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera {camera_id}")

        # Initialize MediaPipe selfie segmentation if blur enabled
        segmentor = None
        if blur_background:
            segmentor = _create_segmentor()

        print(f"Starting webcam detection with {self.model_name}...")
        print("Controls: 'q'=quit | 'b'=toggle background blur")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to grab frame")
                    break

                # Apply background blur if active
                display_frame = frame.copy()
                if segmentor is not None:
                    display_frame = _apply_background_effect(
                        display_frame, segmentor, bg_opacity, blur_strength
                    )

                # Run detection on original frame (better accuracy)
                results = self._model(
                    frame,
                    conf=self.confidence,
                    imgsz=self.imgsz,
                    verbose=False,
                )

                # Draw detections on the blurred frame
                annotated_frame = results[0].plot(img=display_frame)

                # Show FPS
                cv2.imshow(window_name, annotated_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("b"):
                    # Toggle background blur
                    if segmentor is None:
                        segmentor = _create_segmentor()
                        print("Background blur: ON")
                    else:
                        segmentor = None
                        print("Background blur: OFF")

        finally:
            cap.release()
            cv2.destroyAllWindows()

    def save_annotated(
        self,
        image: str | Path | NDArray[np.uint8] | Image.Image,
        output_path: str | Path,
    ) -> Path:
        """Detect objects and save annotated image."""
        result = self.detect_image(image)
        output_path = Path(output_path)

        annotated = result.annotated_image
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        Image.fromarray(annotated_rgb).save(output_path)

        return output_path

    @property
    def class_names(self) -> list[str]:
        """Get list of all detectable class names."""
        return self._classes


def _create_segmentor() -> YOLO:
    """Create YOLO segmentation model for person detection."""
    return YOLO("yolov8n-seg.pt")


def _apply_background_effect(
    frame: NDArray[np.uint8],
    segmentor: YOLO,
    opacity: float = 0.3,
    blur_strength: int = 45,
) -> NDArray[np.uint8]:
    """Apply background blur and dimming effect using YOLO segmentation.

    Args:
        frame: Input BGR frame
        segmentor: YOLO segmentation model
        opacity: Background darkness (0.0=fully dark, 1.0=normal)
        blur_strength: Gaussian blur kernel size (odd number)

    Returns:
        Frame with blurred/dimmed background, person in focus
    """
    if blur_strength % 2 == 0:
        blur_strength += 1

    h, w = frame.shape[:2]

    # Run person segmentation (class 0 = person)
    results = segmentor(frame, classes=[0], conf=0.3, verbose=False)

    # Build person mask from segmentation results
    mask = np.zeros((h, w), dtype=np.float32)

    if results[0].masks is not None:
        for seg_mask in results[0].masks.data:
            # Resize mask to frame size
            m = seg_mask.cpu().numpy()
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            mask = np.maximum(mask, m)

    # Smooth edges
    mask = cv2.GaussianBlur(mask, (15, 15), 5)
    mask_3ch = np.stack([mask] * 3, axis=-1)

    # Create blurred + darkened background
    blurred = cv2.GaussianBlur(frame, (blur_strength, blur_strength), 0)
    darkened_bg = (blurred.astype(np.float32) * opacity).astype(np.uint8)

    # Blend: person (original) + background (blurred & dark)
    output = (
        frame.astype(np.float32) * mask_3ch
        + darkened_bg.astype(np.float32) * (1.0 - mask_3ch)
    ).astype(np.uint8)

    return output
