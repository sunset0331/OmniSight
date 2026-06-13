#!/usr/bin/env python3
import os
import sys
import zipfile
from pathlib import Path
import requests
from tqdm import tqdm

def download_file(url: str, dest_path: Path, desc: str):
    """Downloads a file with a tqdm progress bar."""
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
    response = requests.get(url, stream=True, headers=headers)
    response.raise_for_status()
    total_size = int(response.headers.get('content-length', 0))
    
    with open(dest_path, 'wb') as file, tqdm(
        desc=desc,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as progress_bar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            progress_bar.update(size)

def main():
    base_dir = Path("./data/coco")
    images_dir = base_dir / "val2017"
    annotations_file = base_dir / "annotations" / "instances_val2017.json"

    # Check if data is already present
    if images_dir.exists() and annotations_file.exists():
        # Verify image count
        image_count = len(list(images_dir.glob("*.jpg")))
        if image_count == 5000:
            print(f"Data already present, skipping download.")
            print(f"Images: {images_dir.absolute()} ({image_count} images)")
            print(f"Annotations: {annotations_file.absolute()}")
            sys.exit(0)
        else:
            print(f"Found {image_count} images instead of 5000. Redownloading...")

    base_dir.mkdir(parents=True, exist_ok=True)

    images_zip = base_dir / "val2017.zip"
    annotations_zip = base_dir / "annotations_trainval2017.zip"

    # URLs
    images_url = "http://images.cocodataset.org/zips/val2017.zip"
    annotations_url = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

    try:
        # Download images if not extracted or missing
        if not images_dir.exists() or len(list(images_dir.glob("*.jpg"))) != 5000:
            if not images_zip.exists():
                download_file(images_url, images_zip, "Downloading val2017.zip")
            print("Extracting val2017.zip...")
            with zipfile.ZipFile(images_zip, 'r') as zip_ref:
                zip_ref.extractall(base_dir)
            images_zip.unlink() # Clean up zip

        # Download annotations if missing
        if not annotations_file.exists():
            if not annotations_zip.exists():
                download_file(annotations_url, annotations_zip, "Downloading annotations zip")
            print("Extracting annotations...")
            with zipfile.ZipFile(annotations_zip, 'r') as zip_ref:
                zip_ref.extractall(base_dir)
            annotations_zip.unlink() # Clean up zip

    except Exception as e:
        print(f"\nError during setup: {e}")
        sys.exit(1)

    # Verification
    if not images_dir.exists():
        print("Error: images directory not found after extraction.")
        sys.exit(1)
        
    image_count = len(list(images_dir.glob("*.jpg")))
    if image_count != 5000:
        print(f"Error: Expected 5000 images, but found {image_count}.")
        sys.exit(1)
        
    if not annotations_file.exists():
        print("Error: annotations file not found after extraction.")
        sys.exit(1)

    print("\n✅ Setup complete! COCO val2017 data is ready.")
    print(f"Images path: {images_dir.absolute()} ({image_count} images)")
    print(f"Annotations path: {annotations_file.absolute()}")

if __name__ == "__main__":
    main()
