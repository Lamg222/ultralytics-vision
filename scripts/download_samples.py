"""Download sample images for testing object detection."""

import urllib.request
from pathlib import Path

# Sample images from Unsplash (free to use)
SAMPLE_IMAGES = {
    "food": [
        ("https://images.unsplash.com/photo-1546069901-ba9599a7e63c?w=640", "salad.jpg"),
        ("https://images.unsplash.com/photo-1565299624946-b28f40a0ae38?w=640", "pizza.jpg"),
        ("https://images.unsplash.com/photo-1567620905732-2d1ec7ab7445?w=640", "pancakes.jpg"),
    ],
    "animals": [
        ("https://images.unsplash.com/photo-1587300003388-59208cc962cb?w=640", "dog.jpg"),
        ("https://images.unsplash.com/photo-1514888286974-6c03e2ca1dba?w=640", "cat.jpg"),
        ("https://images.unsplash.com/photo-1474511320723-9a56873571b7?w=640", "bird.jpg"),
    ],
    "vehicles": [
        ("https://images.unsplash.com/photo-1494976388531-d1058494cdd8?w=640", "car.jpg"),
        ("https://images.unsplash.com/photo-1558618666-fcd25c85cd64?w=640", "motorcycle.jpg"),
        ("https://images.unsplash.com/photo-1544620347-c4fd4a3d5957?w=640", "bus.jpg"),
    ],
    "places": [
        ("https://images.unsplash.com/photo-1517248135467-4c7edcad34c4?w=640", "restaurant.jpg"),
        ("https://images.unsplash.com/photo-1497366216548-37526070297c?w=640", "office.jpg"),
        ("https://images.unsplash.com/photo-1555396273-367ea4eb4db5?w=640", "cafe.jpg"),
    ],
    "objects": [
        ("https://images.unsplash.com/photo-1496181133206-80ce9b88a853?w=640", "laptop.jpg"),
        ("https://images.unsplash.com/photo-1585298723682-7115561c51b7?w=640", "phone.jpg"),
        ("https://images.unsplash.com/photo-1523275335684-37898b6baf30?w=640", "watch.jpg"),
    ],
}


def download_images(base_dir: Path) -> None:
    """Download all sample images."""
    img_dir = base_dir / "img"

    for category, images in SAMPLE_IMAGES.items():
        category_dir = img_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)

        for url, filename in images:
            filepath = category_dir / filename
            if filepath.exists():
                print(f"  ✓ {category}/{filename} (already exists)")
                continue

            print(f"  ↓ Downloading {category}/{filename}...")
            try:
                urllib.request.urlretrieve(url, filepath)
                print(f"  ✓ {category}/{filename}")
            except Exception as e:
                print(f"  ✗ {category}/{filename}: {e}")


def main() -> None:
    """Main entry point."""
    # Find project root
    script_dir = Path(__file__).parent
    project_dir = script_dir.parent

    print("Downloading sample images for object detection testing...\n")
    download_images(project_dir)
    print("\nDone! Images saved to img/ directory.")
    print("\nRun the app to test:")
    print("  uv run python -m streamlit run src/ultralytics_vision/app.py")


if __name__ == "__main__":
    main()
