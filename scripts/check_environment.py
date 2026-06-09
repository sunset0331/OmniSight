#!/usr/bin/env python3
"""
Environment check before dataset downloads
Verifies: Python version, disk space, internet connectivity, required packages
"""

import os
import sys
import subprocess
from pathlib import Path
import shutil

def check_python_version():
    """Check Python 3.8+"""
    if sys.version_info < (3, 8):
        print(f"❌ Python 3.8+ required (found {sys.version_info.major}.{sys.version_info.minor})")
        return False
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor}")
    return True

def check_disk_space():
    """Check ~200MB free space (conservative estimate)"""
    stat = shutil.disk_usage('/')
    free_gb = stat.free / (1024**3)
    
    if free_gb < 0.2:  # Less than 200MB
        print(f"❌ Insufficient disk space ({free_gb:.1f}GB free, need ~0.2GB)")
        return False
    print(f"✅ Disk space: {free_gb:.1f}GB available")
    return True

def check_network():
    """Check internet connectivity"""
    import urllib.request
    urls = [
        'https://images.cocodataset.org',
        'https://storage.googleapis.com',
        'https://www.mapillary.com'
    ]
    
    failed = []
    for url in urls:
        try:
            urllib.request.urlopen(url, timeout=3)
            print(f"✅ {url}")
        except:
            failed.append(url)
    
    if failed:
        print(f"⚠️  Could not reach: {', '.join(failed)}")
        print(f"   (May retry during download)")
        return len(failed) < 2  # OK if only 1 fails
    return True

def check_packages():
    """Check required packages"""
    packages = ['requests', 'urllib3']
    
    for pkg in packages:
        try:
            __import__(pkg)
            print(f"✅ {pkg}")
        except ImportError:
            print(f"❌ {pkg} not found")
            print(f"   Install with: pip install {pkg}")
            return False
    return True

def main():
    print("🔍 Environment Check for Dataset Downloads")
    print("=" * 50)
    print()
    
    checks = [
        ("Python Version", check_python_version),
        ("Disk Space", check_disk_space),
        ("Network Connectivity", check_network),
        ("Required Packages", check_packages),
    ]
    
    passed = 0
    for name, check_func in checks:
        print(f"\n{name}:")
        if check_func():
            passed += 1
        else:
            print()
    
    print()
    print("=" * 50)
    if passed == len(checks):
        print(f"✅ All checks passed! Ready to download.")
        print()
        print("Run: python scripts/download_datasets.py")
        return 0
    else:
        print(f"❌ {len(checks) - passed} check(s) failed. Please fix above issues.")
        return 1

if __name__ == '__main__':
    sys.exit(main())
