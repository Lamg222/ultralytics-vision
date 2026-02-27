"""Streamlit web interface for object detection with enhanced visualization."""

import tempfile
from pathlib import Path

import cv2
import streamlit as st
from PIL import Image

from ultralytics_vision.core.detector import DEFAULT_WORLD_CLASSES, ObjectDetector
from ultralytics_vision.core.grounding import GroundingDINODetector

# Category colors for visualization
CATEGORY_COLORS = {
    "person": "#FF6B6B",
    "vehicle": "#4ECDC4",
    "animal": "#45B7D1",
    "food": "#96CEB4",
    "electronics": "#9B59B6",
    "furniture": "#F39C12",
    "sports": "#1ABC9C",
    "accessories": "#E67E22",
    "clothing": "#E91E63",
    "other": "#95A5A6",
}

# Map classes to categories (expanded for YOLO-World)
CLASS_CATEGORIES = {
    # People
    "person": "person", "face": "person", "hand": "person",
    # Vehicles
    "bicycle": "vehicle", "car": "vehicle", "motorcycle": "vehicle",
    "airplane": "vehicle", "bus": "vehicle", "train": "vehicle",
    "truck": "vehicle", "boat": "vehicle",
    # Animals
    "bird": "animal", "cat": "animal", "dog": "animal", "horse": "animal",
    "sheep": "animal", "cow": "animal", "elephant": "animal", "bear": "animal",
    "zebra": "animal", "giraffe": "animal", "fish": "animal",
    # Food
    "banana": "food", "apple": "food", "sandwich": "food", "orange": "food",
    "broccoli": "food", "carrot": "food", "hot dog": "food", "pizza": "food",
    "donut": "food", "cake": "food", "bowl": "food", "burger": "food",
    "coffee": "food", "cup": "food", "bottle": "food", "glass": "food",
    "plate": "food", "fork": "food", "knife": "food", "spoon": "food",
    # Electronics
    "tv": "electronics", "laptop": "electronics", "computer": "electronics",
    "mouse": "electronics", "remote": "electronics", "remote control": "electronics",
    "keyboard": "electronics", "cell phone": "electronics", "phone": "electronics",
    "monitor": "electronics", "screen": "electronics", "tablet": "electronics",
    "headphones": "electronics", "earbuds": "electronics", "camera": "electronics",
    "speaker": "electronics", "charger": "electronics", "cable": "electronics",
    "usb": "electronics",
    # Furniture
    "chair": "furniture", "couch": "furniture", "bed": "furniture",
    "dining table": "furniture", "table": "furniture", "desk": "furniture",
    "toilet": "furniture", "lamp": "furniture", "door": "furniture",
    "window": "furniture", "shelf": "furniture", "pillow": "furniture",
    "clock": "furniture", "mirror": "furniture",
    # Accessories
    "watch": "accessories", "wristwatch": "accessories", "glasses": "accessories",
    "sunglasses": "accessories", "hat": "accessories", "cap": "accessories",
    "backpack": "accessories", "bag": "accessories", "handbag": "accessories",
    "wallet": "accessories", "umbrella": "accessories", "key": "accessories",
    # Sports
    "frisbee": "sports", "skis": "sports", "snowboard": "sports",
    "sports ball": "sports", "ball": "sports", "kite": "sports",
    "baseball bat": "sports", "baseball glove": "sports",
    "skateboard": "sports", "surfboard": "sports", "tennis racket": "sports",
    # Clothing
    "shoe": "clothing", "sneaker": "clothing", "shirt": "clothing",
    "jacket": "clothing",
}


def get_category(class_name: str) -> str:
    """Get category for a class name."""
    return CLASS_CATEGORIES.get(class_name.lower(), "other")


def get_category_color(class_name: str) -> str:
    """Get color for a class based on its category."""
    category = get_category(class_name)
    return CATEGORY_COLORS.get(category, CATEGORY_COLORS["other"])


def render_confidence_bar(confidence: float, class_name: str) -> str:
    """Render an HTML confidence bar."""
    color = get_category_color(class_name)
    percentage = confidence * 100
    return f"""
    <div style="display: flex; align-items: center; margin: 4px 0;">
        <span style="width: 140px; font-weight: 500;">{class_name}</span>
        <div style="flex: 1; background: #e0e0e0; border-radius: 4px; height: 20px; margin: 0 10px;">
            <div style="width: {percentage}%; background: {color}; height: 100%; border-radius: 4px;
                        display: flex; align-items: center; justify-content: flex-end; padding-right: 5px;">
                <span style="color: white; font-size: 11px; font-weight: bold;">{percentage:.0f}%</span>
            </div>
        </div>
    </div>
    """


def render_detection_card(detections: list, title: str = "Detections") -> None:
    """Render a styled detection results card."""
    if not detections:
        st.info("No objects detected. Try lowering the confidence threshold or adding custom classes.")
        return

    # Group by category
    by_category: dict[str, list] = {}
    for det in detections:
        cat = get_category(det["class_name"])
        if cat not in by_category:
            by_category[cat] = []
        by_category[cat].append(det)

    # Summary metrics
    st.markdown(f"### {title}")

    # Total count with big number
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(
            f"""
            <div style="text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                        border-radius: 10px; color: white;">
                <div style="font-size: 48px; font-weight: bold;">{len(detections)}</div>
                <div style="font-size: 14px; opacity: 0.9;">Objects Detected</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Category breakdown
    st.markdown("#### By Category")
    num_cols = min(len(by_category), 4)
    cols = st.columns(num_cols)
    for i, (category, items) in enumerate(sorted(by_category.items())):
        with cols[i % num_cols]:
            color = CATEGORY_COLORS.get(category, "#95A5A6")
            unique_names = sorted({d["class_name"] for d in items})
            names_str = ", ".join(unique_names)
            st.markdown(
                f"""
                <div style="text-align: center; padding: 15px; background: {color}20;
                            border-left: 4px solid {color}; border-radius: 5px; margin: 5px 0;">
                    <div style="font-size: 24px; font-weight: bold; color: {color};">{len(items)}</div>
                    <div style="font-size: 12px; text-transform: uppercase; color: #666;">{category}</div>
                    <div style="font-size: 10px; color: #999; margin-top: 4px;">{names_str}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # Detailed detections with confidence bars
    st.markdown("#### Detection Details")

    sorted_detections = sorted(detections, key=lambda x: x["confidence"], reverse=True)

    html_bars = "".join(
        render_confidence_bar(det["confidence"], det["class_name"])
        for det in sorted_detections
    )

    st.markdown(
        f'<div style="background: #f8f9fa; padding: 15px; border-radius: 8px;">{html_bars}</div>',
        unsafe_allow_html=True,
    )


def get_sample_images() -> dict[str, list[Path]]:
    """Get sample images from img/ directory."""
    possible_paths = [
        Path(__file__).parent.parent.parent / "img",
        Path.cwd() / "img",
        Path("img"),
    ]

    img_dir = None
    for p in possible_paths:
        if p.exists():
            img_dir = p
            break

    if not img_dir or not img_dir.exists():
        return {}

    samples: dict[str, list[Path]] = {}
    for category_dir in img_dir.iterdir():
        if category_dir.is_dir() and not category_dir.name.startswith("."):
            images = list(category_dir.glob("*.jpg")) + list(category_dir.glob("*.png"))
            if images:
                samples[category_dir.name] = sorted(images)

    return samples


def process_and_display(detector: ObjectDetector, image: Image.Image, source_name: str = "image") -> None:
    """Process an image and display results."""
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Original")
        st.image(image, use_container_width=True)

    with st.spinner("Analyzing..."):
        result = detector.detect_image(image)

    with col2:
        st.markdown("#### Detection Result")
        annotated = result.annotated_image
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        st.image(annotated_rgb, use_container_width=True)

    render_detection_card(result.boxes, "Analysis Results")

    # Download button
    st.markdown("---")
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        Image.fromarray(annotated_rgb).save(tmp_path)
        with open(tmp_path, "rb") as f:
            st.download_button(
                label="Download Result",
                data=f,
                file_name=f"detected_{source_name}.jpg",
                mime="image/jpeg",
            )


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(
        page_title="Ultralytics Vision - Object Detection",
        page_icon="🔍",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Custom CSS
    st.markdown(
        """
        <style>
        .main-header {
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            border-radius: 10px;
            color: white;
            margin-bottom: 20px;
        }
        .main-header h1 { margin: 0; font-size: 2.5rem; }
        .main-header p { margin: 5px 0 0 0; opacity: 0.9; }
        .stTabs [data-baseweb="tab-list"] { gap: 8px; }
        .stTabs [data-baseweb="tab"] { padding: 10px 20px; border-radius: 5px; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Header
    st.markdown(
        """
        <div class="main-header">
            <h1>🔍 Ultralytics Vision</h1>
            <p>Open-vocabulary object detection powered by YOLO-World</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar configuration
    with st.sidebar:
        st.markdown("## Settings")

        # Model type selection
        model_type = st.radio(
            "Detection Mode",
            options=[
                "Grounding DINO (best accuracy)",
                "YOLO-World (fast, any object)",
                "YOLOv8 (fastest, 80 classes)",
            ],
            index=0,
            help=(
                "Grounding DINO: best at detecting unusual objects (headphones, watches, etc). "
                "YOLO-World: faster, good for common objects. "
                "YOLOv8: fastest but limited to 80 COCO classes."
            ),
        )

        is_grounding = model_type.startswith("Grounding")
        is_world = model_type.startswith("YOLO-World")

        if is_grounding:
            model_name = st.selectbox(
                "Model Size",
                options=list(GroundingDINODetector.AVAILABLE_MODELS.keys()),
                index=1,  # base
                format_func=lambda x: {
                    "grounding-dino-tiny": "Tiny - Faster",
                    "grounding-dino-base": "Base - Most Accurate (Recommended)",
                }.get(x, x),
            )
        elif is_world:
            model_name = st.selectbox(
                "Model Size",
                options=ObjectDetector.WORLD_MODELS,
                index=2,
                format_func=lambda x: {
                    "yolov8s-worldv2": "Small  - Fast",
                    "yolov8m-worldv2": "Medium - Balanced",
                    "yolov8l-worldv2": "Large  - Accurate (Recommended)",
                    "yolov8x-worldv2": "XLarge - Most Accurate",
                }.get(x, x),
            )
        else:
            model_name = st.selectbox(
                "Model Size",
                options=ObjectDetector.AVAILABLE_MODELS,
                index=2,
                format_func=lambda x: {
                    "yolov8n": "Nano   - Fastest",
                    "yolov8s": "Small  - Fast",
                    "yolov8m": "Medium - Balanced",
                    "yolov8l": "Large  - Accurate",
                    "yolov8x": "XLarge - Most Accurate",
                }.get(x, x),
            )

        confidence = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=1.0,
            value=0.20 if is_grounding else 0.15,
            step=0.05,
        )

        if not is_grounding:
            imgsz = st.select_slider(
                "Image Size",
                options=[320, 480, 640, 800, 1024, 1280],
                value=640,
                help="Larger = more accurate but slower",
            )

        # Custom classes for open-vocabulary models
        custom_classes: list[str] | None = None
        if is_grounding or is_world:
            st.markdown("---")
            st.markdown("### Custom Classes")
            st.caption("Type objects to detect (comma-separated)")

            custom_input = st.text_area(
                "Objects to detect",
                placeholder="e.g. headphones, watch, glasses, ring, pen, water bottle",
                help="Leave empty to use all defaults, or specify exactly what to look for",
                label_visibility="collapsed",
            )

            if custom_input.strip():
                custom_classes = [c.strip() for c in custom_input.split(",") if c.strip()]
                st.success(f"Detecting: {', '.join(custom_classes)}")

            if is_world:
                with st.expander("Default classes"):
                    st.caption(", ".join(DEFAULT_WORLD_CLASSES))

        st.markdown("---")

        # Legend
        st.markdown("### Category Colors")
        for cat, color in CATEGORY_COLORS.items():
            st.markdown(
                f'<span style="color: {color}; font-weight: bold;">●</span> {cat.title()}',
                unsafe_allow_html=True,
            )

    # Initialize detector (cached by model name)
    @st.cache_resource
    def get_yolo_detector(model: str) -> ObjectDetector:
        return ObjectDetector(model=model)

    @st.cache_resource
    def get_grounding_detector(model: str) -> GroundingDINODetector:
        return GroundingDINODetector(model=model)

    if is_grounding:
        detector = get_grounding_detector(model_name)
        detector.confidence = confidence
        if custom_classes:
            detector.set_classes(custom_classes)
    else:
        detector = get_yolo_detector(model_name)
        detector.confidence = confidence
        detector.imgsz = imgsz
        if is_world and custom_classes:
            detector.set_classes(custom_classes)
        elif is_world:
            detector.set_classes(DEFAULT_WORLD_CLASSES)

    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["Upload Image", "Sample Gallery", "Camera"])

    # Tab 1: Image Upload
    with tab1:
        st.markdown("### Upload an image to detect objects")

        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=["jpg", "jpeg", "png", "webp"],
            help="Supported formats: JPG, PNG, WebP",
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            process_and_display(detector, image, uploaded_file.name)

    # Tab 2: Sample Gallery
    with tab2:
        st.markdown("### Test with sample images")

        samples = get_sample_images()

        if not samples:
            st.warning(
                "No sample images found. Run this command to download samples:\n\n"
                "```\nuv run python scripts/download_samples.py\n```"
            )
        else:
            categories = list(samples.keys())
            selected_category = st.selectbox(
                "Select category",
                options=categories,
                format_func=lambda x: f"{x.title()} ({len(samples[x])} images)",
            )

            if selected_category:
                images = samples[selected_category]

                cols = st.columns(min(len(images), 3))
                selected_image = None

                for i, img_path in enumerate(images):
                    with cols[i % 3]:
                        img = Image.open(img_path)
                        st.image(img, caption=img_path.name, use_container_width=True)
                        if st.button("Analyze", key=f"btn_{img_path}"):
                            selected_image = img_path

                if selected_image:
                    st.markdown("---")
                    image = Image.open(selected_image)
                    process_and_display(detector, image, selected_image.stem)

    # Tab 3: Camera
    with tab3:
        st.markdown("### Take a photo with your camera")

        camera_image = st.camera_input("Capture")

        if camera_image is not None:
            image = Image.open(camera_image)
            process_and_display(detector, image, "camera_capture")

    # Footer
    st.markdown("---")
    if is_grounding:
        mode = "Grounding DINO (open vocabulary)"
    elif is_world:
        mode = "YOLO-World (open vocabulary)"
    else:
        mode = "YOLOv8 (COCO)"
    st.markdown(
        f"""
        <div style="text-align: center; color: #888; font-size: 12px;">
            Mode: {mode} &bull;
            Powered by <a href="https://github.com/ultralytics/ultralytics">Ultralytics</a>
            &amp; <a href="https://github.com/IDEA-Research/GroundingDINO">Grounding DINO</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
