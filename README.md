# Ultralytics Vision

> Real-time object detection using YOLOv8 with webcam streaming, image upload, and sample gallery.

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-ultralytics-purple.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## Features

- **Real-time Webcam Detection**: Live object detection using your webcam
- **Image Upload Detection**: Upload images and detect objects with bounding boxes
- **Sample Image Gallery**: Pre-loaded test images organized by category
- **Multiple YOLO Models**: Support for YOLOv8n, YOLOv8s, YOLOv8m, YOLOv8l, YOLOv8x
- **Beautiful Web Interface**: Streamlit dashboard with visual confidence bars
- **80+ Object Classes**: Detects people, vehicles, animals, food, electronics, and more
- **Category Visualization**: Color-coded results by object type

---

## Quick Start

### Prerequisites

- **Python 3.11+**
- **[uv](https://github.com/astral-sh/uv)** - Fast Python package manager (recommended)
- **Webcam** (optional, for real-time detection)

### Installation

```bash
# Clone the repository
git clone https://github.com/USERNAME/ultralytics-vision.git
cd ultralytics-vision

# Install dependencies
uv sync
```

### Run the App

**Linux / macOS:**

```bash
make app
```

**Windows (PowerShell):**

```powershell
uv run python -m streamlit run src/ultralytics_vision/app.py
```

Open **http://localhost:8501** in your browser.

---

## Usage Guide

### Option 1: Web Interface (Recommended)

The web app has 3 tabs:

| Tab                           | Description                         |
| ----------------------------- | ----------------------------------- |
| **📤 Upload Image**     | Upload any image from your computer |
| **🖼️ Sample Gallery** | Test with pre-loaded sample images  |
| **📷 Camera**           | Take a photo with your webcam       |

#### Running the Web App

<details>
<summary><b>🐧 Linux / macOS</b></summary>

```bash
# Using make
make app

# Or directly
uv run streamlit run src/ultralytics_vision/app.py
```

</details>

<details>
<summary><b>🪟 Windows (PowerShell)</b></summary>

```powershell
# Run Streamlit
uv run python -m streamlit run src/ultralytics_vision/app.py
```

> **Note:** If you get "Access denied" error, try running PowerShell as Administrator or add the `.venv` folder to Windows Defender exclusions.

</details>

---

### Option 2: Command Line (CLI)

#### Webcam Detection (Real-time)

<details>
<summary><b>🐧 Linux / macOS</b></summary>

```bash
make webcam

# Or with options
uv run python -m ultralytics_vision webcam --model yolov8s --confidence 0.6
```

</details>

<details>
<summary><b>🪟 Windows (PowerShell)</b></summary>

```powershell
uv run python -m ultralytics_vision webcam

# With options
uv run python -m ultralytics_vision webcam --model yolov8s --confidence 0.6
```

</details>

Press **`q`** to quit webcam detection.

#### Image Detection

```bash
# Detect objects in an image
uv run python -m ultralytics_vision image path/to/photo.jpg

# Use a more accurate model
uv run python -m ultralytics_vision image photo.jpg --model yolov8m

# Specify output file
uv run python -m ultralytics_vision image photo.jpg --output result.jpg

# Only print results (no save)
uv run python -m ultralytics_vision image photo.jpg --no-save
```

---

### Option 3: Python API

```python
from ultralytics_vision import ObjectDetector

# Initialize detector
detector = ObjectDetector(model="yolov8n", confidence=0.5)

# Detect objects in an image
result = detector.detect_image("path/to/image.jpg")

# Get detected object names
print(result.names)  # ['person', 'car', 'dog']

# Get detailed detections
for det in result.boxes:
    print(f"{det['class_name']}: {det['confidence']:.1%}")

# Get summary counts
print(result.summary())  # {'person': 2, 'car': 1}

# Save annotated image
detector.save_annotated("input.jpg", "output.jpg")

# Real-time webcam detection
detector.detect_webcam()  # Press 'q' to quit
```

---

## Sample Images

The project includes a gallery of sample images for testing. Download them with:

<details>
<summary><b>🐧 Linux / macOS</b></summary>

```bash
uv run python scripts/download_samples.py
```

</details>

<details>
<summary><b>🪟 Windows (PowerShell)</b></summary>

```powershell
uv run python scripts/download_samples.py
```

</details>

### Sample Categories

Images are organized in the `img/` folder:

```
img/
├── food/        # 🍕 Pizza, salad, pancakes
├── animals/     # 🐕 Dogs, cats, birds
├── vehicles/    # 🚗 Cars, motorcycles, buses
├── places/      # 🏢 Restaurants, offices, cafes
└── objects/     # 💻 Laptops, phones, watches
```

You can also add your own images to these folders!

---

## Available Models

| Model       | Speed      | Accuracy   | Parameters | Best For                 |
| ----------- | ---------- | ---------- | ---------- | ------------------------ |
| `yolov8n` | ⚡⚡⚡⚡⚡ | ★★☆☆☆ | ~3.2M      | Real-time, low resources |
| `yolov8s` | ⚡⚡⚡⚡   | ★★★☆☆ | ~11.2M     | Good balance             |
| `yolov8m` | ⚡⚡⚡     | ★★★★☆ | ~25.9M     | General use              |
| `yolov8l` | ⚡⚡       | ★★★★☆ | ~43.7M     | High accuracy            |
| `yolov8x` | ⚡         | ★★★★★ | ~68.2M     | Maximum accuracy         |

**Tip:** Start with `yolov8n` for testing, use `yolov8m` or higher for production.

---

## Development

### Commands Reference

| Task         | Linux/macOS     | Windows (PowerShell)                                             |
| ------------ | --------------- | ---------------------------------------------------------------- |
| Install deps | `make dev`    | `uv sync`                                                      |
| Run app      | `make app`    | `uv run python -m streamlit run src/ultralytics_vision/app.py` |
| Webcam       | `make webcam` | `uv run python -m ultralytics_vision webcam`                   |
| Run tests    | `make test`   | `uv run pytest`                                                |
| Run linter   | `make lint`   | `uv run ruff check src tests`                                  |
| Format code  | `make format` | `uv run ruff format src tests`                                 |
| Clean cache  | `make clean`  | Remove `.venv`, `__pycache__`, `.pytest_cache` manually    |

### Running Tests

```bash
# Run all tests
uv run pytest

# Run with coverage report
uv run pytest --cov=src/ultralytics_vision --cov-report=html

# Run specific test file
uv run pytest tests/unit/test_detector.py

# Run tests verbosely
uv run pytest -v
```

### Code Quality

```bash
# Check linting
uv run ruff check src tests

# Auto-fix lint issues
uv run ruff check --fix src tests

# Format code
uv run ruff format src tests

# Type checking
uv run mypy src
```

---

## Project Structure

```
ultralytics-vision/
├── src/ultralytics_vision/
│   ├── core/
│   │   └── detector.py    # ObjectDetector class
│   ├── app.py             # Streamlit web interface
│   ├── cli.py             # Command-line interface
│   └── __init__.py
├── tests/
│   ├── unit/
│   │   └── test_detector.py
│   └── integration/
├── scripts/
│   └── download_samples.py  # Download sample images
├── img/                     # Sample images by category
│   ├── food/
│   ├── animals/
│   ├── vehicles/
│   ├── places/
│   └── objects/
├── assets/                  # Demo screenshots
├── .github/workflows/       # CI/CD
├── pyproject.toml          # Dependencies & config
├── Makefile                # Linux/macOS commands
└── README.md
```

---

## Supported Object Classes

YOLOv8 detects **80 object classes** from the COCO dataset:

<details>
<summary><b>View all classes</b></summary>

| Category              | Classes                                                                                                         |
| --------------------- | --------------------------------------------------------------------------------------------------------------- |
| **People**      | person                                                                                                          |
| **Vehicles**    | bicycle, car, motorcycle, airplane, bus, train, truck, boat                                                     |
| **Animals**     | bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe                                               |
| **Accessories** | backpack, umbrella, handbag, tie, suitcase                                                                      |
| **Sports**      | frisbee, skis, snowboard, sports ball, kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket |
| **Kitchen**     | bottle, wine glass, cup, fork, knife, spoon, bowl                                                               |
| **Food**        | banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake                                  |
| **Furniture**   | chair, couch, potted plant, bed, dining table, toilet                                                           |
| **Electronics** | tv, laptop, mouse, remote, keyboard, cell phone                                                                 |
| **Appliances**  | microwave, oven, toaster, sink, refrigerator                                                                    |
| **Other**       | book, clock, vase, scissors, teddy bear, hair drier, toothbrush                                                 |

</details>

---

## Troubleshooting

### Windows: "Access denied" error

If Streamlit fails with "Access denied":

1. **Run as Administrator**: Right-click PowerShell → "Run as administrator"
2. **Add exclusion**: Add the project's `.venv` folder to Windows Defender
3. **Use python -m**: `uv run python -m streamlit run ...`

### Webcam not working

1. Check if another app is using the camera
2. Try a different camera ID: `--camera 1`
3. Ensure camera permissions are granted

### Model download slow

The first run downloads YOLO weights (~6-140MB depending on model). This only happens once.

---

## Tech Stack

| Component                 | Technology                                                    |
| ------------------------- | ------------------------------------------------------------- |
| **Deep Learning**   | [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) |
| **Computer Vision** | OpenCV                                                        |
| **Web Framework**   | Streamlit                                                     |
| **Package Manager** | uv                                                            |
| **Linting**         | Ruff                                                          |
| **Testing**         | pytest                                                        |

---

## License

MIT License - see [LICENSE](LICENSE) for details.

---

## Acknowledgments

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLOv8
- [COCO Dataset](https://cocodataset.org/) for training data
- [Streamlit](https://streamlit.io/) for the web framework

---

## Author

**Your Name**

- GitHub: [@](https://github.com/username)Lamg222
- LinkedIn: www.linkedin.com/in/mendezgasca
- Correo: alberto_22295@hotmail.com
