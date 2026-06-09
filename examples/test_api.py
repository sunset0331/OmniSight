import argparse
import base64
import time
from pathlib import Path

import requests


def main():
    parser = argparse.ArgumentParser(description="Test the FastAPI Backend")
    parser.add_argument("--image", type=str, required=True, help="Path to test image")
    parser.add_argument("--query", type=str, required=True, help="Text query to detect")
    parser.add_argument("--url", type=str, default="http://localhost:8000", help="API URL")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Error: {image_path} does not exist.")
        return

    print(f"📡 Testing health endpoint: {args.url}/health")
    try:
        health = requests.get(f"{args.url}/health").json()
        print(f"✅ Health OK: {health['status']} (Device: {health['device_info']['device']})")
    except Exception as e:
        print(f"❌ Cannot connect to API. Is the server running? ({e})")
        return

    print(f"\n📤 Sending {image_path.name} to /segment with query '{args.query}'...")
    
    t0 = time.time()
    with open(image_path, "rb") as f:
        # We send the image as a file, and query as form data
        files = {"image": (image_path.name, f, "image/jpeg")}
        data = {"query": args.query}
        
        response = requests.post(f"{args.url}/segment", files=files, data=data)
    
    elapsed = time.time() - t0

    if response.status_code != 200:
        print(f"❌ API Error {response.status_code}: {response.text}")
        return

    result = response.json()
    print(f"✅ API Response in {elapsed:.2f}s (Server processing time: {result['processing_time_ms']/1000:.2f}s)")
    print(f"   Detected {result['num_detections']} instances of '{args.query}'!")

    # Save the annotated base64 image back to disk to verify it works
    b64_img = result.get("annotated_image_b64")
    if b64_img:
        output_path = "api_test_output.jpg"
        with open(output_path, "wb") as f:
            f.write(base64.b64decode(b64_img))
        print(f"📸 Saved API annotated image to {output_path}")

if __name__ == "__main__":
    main()
