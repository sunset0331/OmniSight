import base64
import requests
import sys

def test_pipeline(query, negative_query=None):
    url = "http://localhost:8080/segment"
    files = {"image": ("construction_workers.jpg", open("test_images/construction_workers.jpg", "rb"), "image/jpeg")}
    data = {"query": query}
    if negative_query:
        data["negative_query"] = negative_query

    print(f"\n--- Testing Query: '{query}' | Negative: '{negative_query}' ---")
    response = requests.post(url, files=files, data=data)

    if response.status_code == 200:
        resp_data = response.json()
        print(f"Success! Detected {resp_data['num_detections']} instances.")
        for i, inst in enumerate(resp_data['instances']):
            print(f"  [{i+1}] {inst['label']} | CLIP: {inst['clip_score']:.3f} | BBox: {inst['bbox']}")
        
        filename = f"test_out_{query.replace(' ', '_')}.jpg"
        with open(filename, "wb") as f:
            f.write(base64.b64decode(resp_data['annotated_image_b64']))
        print(f"Saved image -> {filename}")
    else:
        print(f"Error {response.status_code}: {response.text}")

if __name__ == "__main__":
    # Test without negative prompt
    test_pipeline("hard hat", None)
    
    # Test with negative prompt
    test_pipeline("hard hat", "baseball cap, visor, head")
    
    # Test aspect ratio dynamically changing
    test_pipeline("human", "background, sky, ground")
