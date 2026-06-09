"""
setup.py — makes 'clip_sam' importable as a package.
Install with: pip install -e .
"""
from setuptools import setup, find_packages

setup(
    name="clip_sam",
    version="0.1.0",
    description="Open-Vocabulary Instance Segmentation using CLIP + SAM3",
    author="Utkarsh Gaur",
    python_requires=">=3.10",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    install_requires=[
        "torch>=2.2.0",
        "torchvision>=0.17.0",
        "transformers>=4.46.0",
        "huggingface_hub>=0.25.0",
        "fastapi>=0.111.0",
        "uvicorn[standard]>=0.29.0",
        "python-multipart>=0.0.9",
        "opencv-python>=4.9.0",
        "Pillow>=10.3.0",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "scikit-learn>=1.4.0",
        "mlflow>=2.13.0",
        "requests>=2.31.0",
        "tqdm>=4.66.0",
        "pycocotools>=2.0.7",
    ],
    extras_require={
        "dev": ["pytest>=8.2.0", "pytest-asyncio>=0.23.0", "httpx>=0.27.0"],
    },
    entry_points={
        "console_scripts": [
            "clip-sam-api=clip_sam.api.main:run",
            "clip-sam-download=clip_sam.data.downloader:main",
        ]
    },
)
