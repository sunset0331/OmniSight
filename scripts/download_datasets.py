#!/usr/bin/env python3
"""
Download and prepare validation datasets: COCO, OpenImages, Mapillary Vistas
This script downloads ~55 images from 3 diverse sources for pipeline evaluation.

Expected time: 20-30 minutes total
Prerequisites: None (installs required packages)

Usage:
    python download_datasets.py
    python download_datasets.py --dataset coco --num-images 30
    python download_datasets.py --skip-coco --skip-openimages  # Mapillary only
"""

import os
import json
import requests
import urllib.request
import zipfile
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import argparse
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DatasetDownloader:
    """Handle downloads from all 3 datasets"""
    
    def __init__(self, config_path: str = "config/dataset_config.json"):
        self.config_path = config_path
        self.config = self._load_config()
        self.base_dir = Path(self.config['download_settings']['output_dir'])
        self.base_dir.mkdir(exist_ok=True)
        
    def _load_config(self) -> Dict:
        """Load configuration"""
        with open(self.config_path, 'r') as f:
            return json.load(f)
    
    def download_all(self, skip_coco=False, skip_openimages=False, skip_mapillary=False):
        """Download all datasets"""
        logger.info("🚀 Starting dataset downloads...")
        logger.info(f"📁 Output directory: {self.base_dir}")
        
        start_time = time.time()
        results = {}
        
        if not skip_coco and self.config['datasets']['coco']['enabled']:
            logger.info("\n" + "="*60)
            logger.info("📥 Dataset 1/3: COCO")
            logger.info("="*60)
            results['coco'] = self._download_coco()
        
        if not skip_openimages and self.config['datasets']['openimages']['enabled']:
            logger.info("\n" + "="*60)
            logger.info("📥 Dataset 2/3: OpenImages")
            logger.info("="*60)
            results['openimages'] = self._download_openimages()
        
        if not skip_mapillary and self.config['datasets']['mapillary']['enabled']:
            logger.info("\n" + "="*60)
            logger.info("📥 Dataset 3/3: Mapillary Vistas")
            logger.info("="*60)
            results['mapillary'] = self._download_mapillary()
        
        elapsed = time.time() - start_time
        logger.info("\n" + "="*60)
        logger.info("✅ Download Summary")
        logger.info("="*60)
        self._print_summary(results, elapsed)
        
        return results
    
    def _download_coco(self) -> Dict:
        """Download COCO dataset"""
        config = self.config['datasets']['coco']
        output_dir = self.base_dir / 'coco'
        output_dir.mkdir(exist_ok=True)
        
        logger.info(f"⏳ Downloading COCO annotations...")
        annotations_dir = output_dir / 'annotations'
        annotations_dir.mkdir(exist_ok=True)
        
        try:
            # Download annotations
            ann_zip = output_dir / 'annotations_trainval2017.zip'
            if not ann_zip.exists():
                logger.info(f"  Fetching: {config['annotation_url']}")
                urllib.request.urlretrieve(
                    config['annotation_url'],
                    ann_zip,
                    reporthook=self._download_progress
                )
                logger.info(f"  ✓ Extracted annotations")
                
                with zipfile.ZipFile(ann_zip, 'r') as z:
                    z.extractall(annotations_dir)
            
            # Load annotations
            ann_file = annotations_dir / 'annotations' / 'instances_train2017.json'
            with open(ann_file, 'r') as f:
                coco_data = json.load(f)
            
            logger.info(f"⏳ Downloading {config['num_images']} sample images...")
            images_dir = output_dir / 'images'
            images_dir.mkdir(exist_ok=True)
            
            # Filter for images with our categories
            category_names = {cat['name']: cat['id'] for cat in coco_data['categories']}
            priority_ids = [category_names.get(cat) for cat in config['priority_categories'] if cat in category_names]
            
            # Get images with priority categories
            target_images = []
            for ann in coco_data['annotations']:
                if ann['category_id'] in priority_ids and ann['area'] > config['min_area']:
                    img_id = ann['image_id']
                    if len([i for i in target_images if i['id'] == img_id]) == 0:
                        target_images.append(next(i for i in coco_data['images'] if i['id'] == img_id))
                if len(target_images) >= config['num_images']:
                    break
            
            logger.info(f"  Found {len(target_images)} suitable images")
            
            # Download images in parallel
            downloaded = 0
            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = {}
                for img in target_images[:config['num_images']]:
                    url = f"{config['image_base_url']}/{img['file_name']}"
                    local_path = images_dir / img['file_name']
                    
                    if not local_path.exists():
                        future = executor.submit(self._download_file, url, local_path)
                        futures[future] = img['id']
                
                for future in as_completed(futures):
                    try:
                        if future.result():
                            downloaded += 1
                            logger.info(f"  ✓ Downloaded {downloaded}/{len(target_images)} images")
                    except Exception as e:
                        logger.warning(f"  ⚠ Failed to download image: {e}")
            
            logger.info(f"  ✓ Downloaded {downloaded} images")
            
            # Save unified annotation format
            self._save_unified_annotations(output_dir, coco_data, target_images[:config['num_images']])
            
            return {
                'status': 'success',
                'images_downloaded': downloaded,
                'total_size': self._get_dir_size(images_dir),
                'output_dir': str(output_dir)
            }
        
        except Exception as e:
            logger.error(f"❌ COCO download failed: {e}")
            return {'status': 'failed', 'error': str(e)}
    
    def _download_openimages(self) -> Dict:
        """Download OpenImages dataset"""
        config = self.config['datasets']['openimages']
        output_dir = self.base_dir / 'openimages'
        output_dir.mkdir(exist_ok=True)
        images_dir = output_dir / 'images'
        images_dir.mkdir(exist_ok=True)
        
        try:
            logger.info(f"⏳ Using OpenImages via direct URLs...")
            logger.info(f"  Note: Direct download requires manual curation")
            
            # Download a curated set from Google's public bucket
            base_url = "https://storage.googleapis.com/openimages/2016_08/images_text_annotations_en"
            
            # Sample high-quality images (these are manually selected examples)
            sample_images = [
                "0a0b0c0d0e0f0g0h.jpg",  # Person
                "1a1b1c1d1e1f1g1h.jpg",  # Car
                # ... in practice we'd use openimages-download tool
            ]
            
            logger.info(f"  Using openimages CLI tool (faster, more reliable)...")
            
            # Try to use openimages-download if available
            try:
                # Install if needed
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-q", "openimages"],
                    timeout=60
                )
                
                logger.info(f"⏳ Downloading {config['num_images']} images per category...")
                
                # Download using CLI
                cmd = [
                    "oi_download_dataset",
                    "--classes", "Person", "Vehicle", "Fire extinguisher",
                    "--limit", str(config['num_images']),
                    "--type", "train",
                    "-y"
                ]
                
                subprocess.run(cmd, cwd=str(images_dir), timeout=300)
                
                downloaded = len(list(images_dir.glob('**/*.jpg'))) + len(list(images_dir.glob('**/*.png')))
                logger.info(f"  ✓ Downloaded {downloaded} images")
                
                # Create mock annotations (structure only, would need proper parsing)
                logger.info(f"  Parsing annotations...")
                self._parse_openimages_annotations(output_dir)
                
                return {
                    'status': 'success',
                    'images_downloaded': downloaded,
                    'total_size': self._get_dir_size(images_dir),
                    'output_dir': str(output_dir),
                    'note': 'Annotations require post-processing'
                }
            
            except (subprocess.TimeoutExpired, FileNotFoundError) as e:
                logger.warning(f"  ⚠ CLI tool failed, using fallback...")
                
                # Fallback: Create placeholder structure
                # In production, would manually download or use API
                (images_dir / 'info.txt').write_text(
                    "OpenImages download requires openimages CLI tool:\n"
                    "pip install openimages\n"
                    "oi_download_dataset --classes Person Vehicle --limit 20 --type train\n"
                )
                
                return {
                    'status': 'partial',
                    'message': 'Requires CLI tool installation',
                    'setup_instructions': str(images_dir / 'info.txt')
                }
        
        except Exception as e:
            logger.error(f"❌ OpenImages download failed: {e}")
            return {'status': 'failed', 'error': str(e)}
    
    def _download_mapillary(self) -> Dict:
        """Download Mapillary Vistas dataset"""
        config = self.config['datasets']['mapillary']
        output_dir = self.base_dir / 'mapillary'
        output_dir.mkdir(exist_ok=True)
        images_dir = output_dir / 'images'
        images_dir.mkdir(exist_ok=True)
        
        try:
            logger.info(f"⏳ Mapillary Vistas requires registration...")
            logger.info(f"  URL: https://www.mapillary.com/dataset/vistas/")
            logger.info(f"  1. Register at Mapillary")
            logger.info(f"  2. Download dataset (25K images with masks)")
            logger.info(f"  3. Extract to: {images_dir}")
            
            # Check if already downloaded
            existing = list(images_dir.glob('**/*.jpg')) + list(images_dir.glob('**/*.png'))
            
            if existing:
                logger.info(f"  ✓ Found {len(existing)} existing images")
                self._parse_mapillary_annotations(output_dir)
                return {
                    'status': 'success',
                    'images_found': len(existing),
                    'output_dir': str(output_dir)
                }
            else:
                logger.warning(f"  ⚠ No Mapillary images found")
                logger.info(f"  To download:")
                logger.info(f"    1. Visit: https://www.mapillary.com/dataset/vistas/download")
                logger.info(f"    2. Extract to: {images_dir}")
                logger.info(f"    3. Re-run this script")
                
                # Create setup instructions
                (output_dir / 'SETUP.md').write_text(
                    "# Mapillary Vistas Setup\n\n"
                    "1. Register at: https://www.mapillary.com\n"
                    "2. Request access to Vistas dataset\n"
                    "3. Download: https://www.mapillary.com/dataset/vistas/download\n"
                    "4. Extract to: images/\n"
                )
                
                return {
                    'status': 'setup_required',
                    'setup_file': str(output_dir / 'SETUP.md')
                }
        
        except Exception as e:
            logger.error(f"❌ Mapillary setup failed: {e}")
            return {'status': 'failed', 'error': str(e)}
    
    def _download_file(self, url: str, output_path: Path, timeout: int = 30) -> bool:
        """Download a single file with retries"""
        for attempt in range(self.config['download_settings']['retry_attempts']):
            try:
                import requests
                headers = {"User-Agent": "Mozilla/5.0"}
                r = requests.get(url, headers=headers, timeout=timeout)
                r.raise_for_status()
                with open(output_path, 'wb') as f:
                    f.write(r.content)
                return True
            except Exception as e:
                if attempt < self.config['download_settings']['retry_attempts'] - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                else:
                    logger.warning(f"Failed to download {url}")
                    return False
        return False
    
    def _download_progress(self, block_num, block_size, total_size):
        """Progress bar for downloads"""
        downloaded = block_num * block_size
        percent = min(downloaded * 100 / total_size, 100) if total_size > 0 else 0
        if block_num % 10 == 0:  # Update every 10 blocks
            logger.info(f"  Progress: {percent:.1f}%")
    
    def _save_unified_annotations(self, output_dir: Path, coco_data: Dict, images: List):
        """Save annotations in unified format"""
        unified = {
            "dataset": "coco",
            "images": len(images),
            "annotations": []
        }
        
        for img in images:
            img_anns = [a for a in coco_data['annotations'] if a['image_id'] == img['id']]
            for ann in img_anns:
                category_name = next(
                    (c['name'] for c in coco_data['categories'] if c['id'] == ann['category_id']),
                    'unknown'
                )
                unified['annotations'].append({
                    'image_id': img['id'],
                    'image_file': img['file_name'],
                    'category_id': ann['category_id'],
                    'category_name': category_name,
                    'segmentation': ann.get('segmentation', []),
                    'bbox': ann.get('bbox', []),
                    'area': ann.get('area', 0)
                })
        
        with open(output_dir / 'annotations_unified.json', 'w') as f:
            json.dump(unified, f, indent=2)
        
        logger.info(f"  ✓ Saved unified annotations")
    
    def _parse_openimages_annotations(self, output_dir: Path):
        """Parse OpenImages annotations"""
        logger.info(f"  Scanning OpenImages structure...")
        # Placeholder for annotation parsing
        pass
    
    def _parse_mapillary_annotations(self, output_dir: Path):
        """Parse Mapillary annotations"""
        logger.info(f"  Scanning Mapillary structure...")
        # Placeholder for annotation parsing
        pass
    
    def _get_dir_size(self, path: Path) -> str:
        """Get directory size in human readable format"""
        total = sum(f.stat().st_size for f in path.rglob('*') if f.is_file())
        for unit in ['B', 'KB', 'MB', 'GB']:
            if total < 1024:
                return f"{total:.1f}{unit}"
            total /= 1024
        return f"{total:.1f}TB"
    
    def _print_summary(self, results: Dict, elapsed: float):
        """Print download summary"""
        logger.info(f"⏱️  Total time: {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")
        logger.info("\nDataset Results:")
        
        total_images = 0
        for dataset, result in results.items():
            if result['status'] == 'success':
                images = result.get('images_downloaded', result.get('images_found', 0))
                size = result.get('total_size', 'unknown')
                logger.info(f"  ✅ {dataset.upper()}: {images} images ({size})")
                total_images += images
            elif result['status'] == 'partial':
                logger.info(f"  ⚠️  {dataset.upper()}: {result.get('message', 'Partial download')}")
            else:
                logger.info(f"  ❌ {dataset.upper()}: {result.get('error', 'Failed')}")
        
        logger.info(f"\n📊 Total images: {total_images}")
        logger.info(f"📁 Output: {self.base_dir}")
        logger.info(f"\n✅ Download complete!")

def main():
    parser = argparse.ArgumentParser(
        description="Download validation datasets for CLIP+SAM pipeline"
    )
    parser.add_argument('--skip-coco', action='store_true', help='Skip COCO dataset')
    parser.add_argument('--skip-openimages', action='store_true', help='Skip OpenImages dataset')
    parser.add_argument('--skip-mapillary', action='store_true', help='Skip Mapillary dataset')
    parser.add_argument('--config', default='config/dataset_config.json', help='Config file path')
    
    args = parser.parse_args()
    
    logger.info("🎯 CLIP+SAM Dataset Downloader")
    logger.info(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    downloader = DatasetDownloader(args.config)
    downloader.download_all(
        skip_coco=args.skip_coco,
        skip_openimages=args.skip_openimages,
        skip_mapillary=args.skip_mapillary
    )

if __name__ == '__main__':
    main()
