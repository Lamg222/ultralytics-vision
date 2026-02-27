"""Object detection using Grounding DINO (state-of-the-art open vocabulary)."""

from typing import Any

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

# Colors for drawing bounding boxes (BGR for OpenCV, but we use PIL so RGB)
BOX_COLORS = [
    (255, 107, 107), (78, 205, 196), (69, 183, 209), (150, 206, 180),
    (155, 89, 182), (243, 156, 18), (26, 188, 156), (233, 30, 99),
    (230, 126, 34), (46, 204, 113), (52, 152, 219), (241, 196, 15),
]


class GroundingResult:
    """Container for Grounding DINO detection results."""

    def __init__(
        self,
        detections: list[dict[str, Any]],
        original_image: Image.Image,
    ) -> None:
        self._detections = detections
        self._original_image = original_image
        self._annotated: NDArray[np.uint8] | None = None

    @property
    def boxes(self) -> list[dict[str, Any]]:
        return self._detections

    @property
    def names(self) -> list[str]:
        return [d["class_name"] for d in self._detections]

    @property
    def count(self) -> int:
        return len(self._detections)

    @property
    def annotated_image(self) -> NDArray[np.uint8]:
        """Get image with bounding boxes drawn."""
        if self._annotated is not None:
            return self._annotated

        img = self._original_image.copy().convert("RGB")
        draw = ImageDraw.Draw(img)

        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        except OSError:
            try:
                font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
            except OSError:
                font = ImageFont.load_default()

        for i, det in enumerate(self._detections):
            bbox = det["bbox"]
            label = det["class_name"]
            conf = det["confidence"]
            color = BOX_COLORS[i % len(BOX_COLORS)]

            # Draw box
            x1, y1, x2, y2 = bbox
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

            # Draw label background
            text = f"{label} {conf:.0%}"
            text_bbox = draw.textbbox((x1, y1), text, font=font)
            text_w = text_bbox[2] - text_bbox[0]
            text_h = text_bbox[3] - text_bbox[1]
            draw.rectangle([x1, y1 - text_h - 6, x1 + text_w + 6, y1], fill=color)
            draw.text((x1 + 3, y1 - text_h - 3), text, fill="white", font=font)

        # Convert to BGR numpy array (to match YOLO's output format)
        self._annotated = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        return self._annotated

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for det in self._detections:
            name = det["class_name"]
            counts[name] = counts.get(name, 0) + 1
        return counts


class GroundingDINODetector:
    """Grounding DINO zero-shot object detector via HuggingFace Transformers."""

    AVAILABLE_MODELS = {
        "grounding-dino-tiny": "IDEA-Research/grounding-dino-tiny",
        "grounding-dino-base": "IDEA-Research/grounding-dino-base",
    }

    def __init__(
        self,
        model: str = "grounding-dino-base",
        confidence: float = 0.20,
        classes: list[str] | None = None,
    ) -> None:
        self.model_name = model
        self.confidence = confidence
        self.imgsz = 0  # Not used, but keeps interface compatible

        model_id = self.AVAILABLE_MODELS.get(model, model)

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._processor = AutoProcessor.from_pretrained(model_id)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id
        ).to(self._device)

        self._classes = classes or [
            "headphones", "earbuds", "earphones", "headset",
            "watch", "wristwatch", "glasses", "sunglasses",
            "person", "face", "hand",
            "laptop", "computer", "keyboard", "mouse", "phone", "cell phone",
            "monitor", "screen", "tablet", "camera", "speaker",
            "charger", "cable",
            "dog", "cat", "bird", "fish",
            "car", "bicycle", "motorcycle", "bus", "truck",
            "chair", "table", "desk", "couch", "bed", "lamp",
            "cup", "bottle", "plate", "bowl", "fork", "knife",
            "book", "pen", "notebook", "bag", "backpack",
            "shoe", "hat", "shirt", "jacket",
            "pizza", "sandwich", "apple", "banana", "cake",
            "plant", "flower", "vase", "clock", "mirror",
            "key", "scissors", "toy", "box", "sign",
            "remote control", "pillow", "door", "window",
        ]

    @property
    def class_names(self) -> list[str]:
        return self._classes

    def set_classes(self, classes: list[str]) -> None:
        """Set classes to detect."""
        self._classes = classes

    def _build_prompt(self) -> str:
        """Build the text prompt from classes."""
        return ". ".join(self._classes) + "."

    def detect_image(
        self,
        image: str | Image.Image | NDArray[np.uint8],
    ) -> GroundingResult:
        """Detect objects in an image."""
        # Convert to PIL Image
        if isinstance(image, str):
            pil_image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            pil_image = image.convert("RGB")

        prompt = self._build_prompt()

        inputs = self._processor(
            images=pil_image,
            text=prompt,
            return_tensors="pt",
        ).to(self._device)

        with torch.no_grad():
            outputs = self._model(**inputs)

        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=self.confidence,
            target_sizes=[pil_image.size[::-1]],  # (height, width)
        )[0]

        detections = []
        for score, label, box in zip(
            results["scores"], results["labels"], results["boxes"]
        ):
            detections.append({
                "class_id": 0,
                "class_name": label.strip(),
                "confidence": float(score),
                "bbox": box.tolist(),
            })

        return GroundingResult(detections, pil_image)

    def detect_webcam(self, camera_id: int = 0, window_name: str = "Grounding DINO") -> None:
        """Run real-time detection on webcam feed. Press 'q' to quit."""
        cap = cv2.VideoCapture(camera_id)

        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera {camera_id}")

        print(f"Starting webcam detection with {self.model_name}...")
        print("Press 'q' to quit")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                result = self.detect_image(frame)
                annotated_frame = result.annotated_image
                cv2.imshow(window_name, annotated_frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
