"""Command-line interface for object detection."""

import argparse
import sys
from pathlib import Path

from ultralytics_vision.core.detector import ObjectDetector


ALL_MODELS = ObjectDetector.ALL_MODELS


def webcam(args: argparse.Namespace | None = None) -> None:
    """Run webcam detection."""
    parser = argparse.ArgumentParser(description="Real-time webcam object detection")
    parser.add_argument(
        "--model", "-m",
        choices=ALL_MODELS,
        default="yolov8x-worldv2",
        help="YOLO model to use (default: yolov8x-worldv2)",
    )
    parser.add_argument(
        "--confidence", "-c",
        type=float,
        default=0.15,
        help="Confidence threshold (default: 0.15)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device ID (default: 0)",
    )
    parser.add_argument(
        "--blur", "-b",
        action="store_true",
        help="Enable background blur (makes background dark/blurry)",
    )
    parser.add_argument(
        "--opacity",
        type=float,
        default=0.3,
        help="Background opacity: 0.0=full black, 1.0=normal (default: 0.3)",
    )
    parser.add_argument(
        "--blur-strength",
        type=int,
        default=45,
        help="Blur intensity, higher=more blur (default: 45)",
    )

    parsed = parser.parse_args(args.args if args else None)

    detector = ObjectDetector(model=parsed.model, confidence=parsed.confidence)
    detector.detect_webcam(
        camera_id=parsed.camera,
        blur_background=parsed.blur,
        bg_opacity=parsed.opacity,
        blur_strength=parsed.blur_strength,
    )


def image(args: list[str] | None = None) -> None:
    """Detect objects in an image."""
    parser = argparse.ArgumentParser(description="Detect objects in an image")
    parser.add_argument("image", type=Path, help="Path to input image")
    parser.add_argument(
        "--model", "-m",
        choices=ALL_MODELS,
        default="yolov8x-worldv2",
        help="YOLO model to use (default: yolov8x-worldv2)",
    )
    parser.add_argument(
        "--confidence", "-c",
        type=float,
        default=0.15,
        help="Confidence threshold (default: 0.15)",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        help="Output path for annotated image (default: input_detected.jpg)",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save annotated image, only print results",
    )

    parsed = parser.parse_args(args)

    if not parsed.image.exists():
        print(f"Error: Image not found: {parsed.image}")
        sys.exit(1)

    detector = ObjectDetector(model=parsed.model, confidence=parsed.confidence)
    result = detector.detect_image(str(parsed.image))

    # Print results
    print(f"\nDetection Results for: {parsed.image.name}")
    print(f"  Model: {parsed.model}")
    print(f"  Confidence: {parsed.confidence}")
    print(f"  Objects found: {result.count}")
    print()

    if result.count > 0:
        print("Detections:")
        for i, det in enumerate(result.boxes, 1):
            print(f"  {i}. {det['class_name']:15} ({det['confidence']:.1%})")

        print("\nSummary:")
        for name, count in result.summary().items():
            print(f"  - {name}: {count}")
    else:
        print("No objects detected.")

    # Save annotated image
    if not parsed.no_save:
        if parsed.output:
            output_path = parsed.output
        else:
            output_path = parsed.image.with_stem(f"{parsed.image.stem}_detected")

        detector.save_annotated(str(parsed.image), output_path)
        print(f"\nAnnotated image saved to: {output_path}")


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Ultralytics Vision - Object Detection CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s webcam                  # Webcam with best model
  %(prog)s webcam --blur           # Webcam with background blur
  %(prog)s webcam --blur --opacity 0.1   # Darker background
  %(prog)s image photo.jpg         # Detect objects in image
  %(prog)s image photo.jpg -m yolov8x    # Use specific model
        """,
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Webcam subcommand
    webcam_parser = subparsers.add_parser("webcam", help="Real-time webcam detection")
    webcam_parser.add_argument(
        "--model", "-m",
        choices=ALL_MODELS,
        default="yolov8x-worldv2",
    )
    webcam_parser.add_argument("--confidence", "-c", type=float, default=0.15)
    webcam_parser.add_argument("--camera", type=int, default=0)
    webcam_parser.add_argument("--blur", "-b", action="store_true",
                               help="Enable background blur")
    webcam_parser.add_argument("--opacity", type=float, default=0.3,
                               help="Background opacity (0.0-1.0)")
    webcam_parser.add_argument("--blur-strength", type=int, default=45,
                               help="Blur intensity")

    # Image subcommand
    image_parser = subparsers.add_parser("image", help="Detect objects in image")
    image_parser.add_argument("image_path", type=Path)
    image_parser.add_argument(
        "--model", "-m",
        choices=ALL_MODELS,
        default="yolov8x-worldv2",
    )
    image_parser.add_argument("--confidence", "-c", type=float, default=0.15)
    image_parser.add_argument("--output", "-o", type=Path)
    image_parser.add_argument("--no-save", action="store_true")

    args = parser.parse_args()

    if args.command == "webcam":
        detector = ObjectDetector(model=args.model, confidence=args.confidence)
        detector.detect_webcam(
            camera_id=args.camera,
            blur_background=args.blur,
            bg_opacity=args.opacity,
            blur_strength=args.blur_strength,
        )
    elif args.command == "image":
        if not args.image_path.exists():
            print(f"Error: Image not found: {args.image_path}")
            sys.exit(1)
        cmd = [str(args.image_path), "-m", args.model, "-c", str(args.confidence)]
        if args.output:
            cmd += ["-o", str(args.output)]
        if args.no_save:
            cmd += ["--no-save"]
        image(cmd)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
