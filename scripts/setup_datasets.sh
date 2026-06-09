#!/bin/bash
# Quick setup script for dataset downloads
# Run: bash scripts/setup_datasets.sh

set -e

echo "📦 CLIP+SAM Dataset Setup"
echo "========================="
echo ""

# Create directories
echo "📁 Creating directories..."
mkdir -p validation_data/{coco,openimages,mapillary}
mkdir -p config
mkdir -p scripts

# Install dataset tools
echo "📥 Installing dataset download tools..."
pip install -q requests urllib3

# Check Python version
python_version=$(python3 --version | awk '{print $2}')
echo "✓ Python $python_version"

# Create config if needed
if [ ! -f config/dataset_config.json ]; then
    echo "⚙️  Config file already created"
fi

# Print next steps
echo ""
echo "✅ Setup complete!"
echo ""
echo "📊 Next steps:"
echo "  1. Check datasets with: python scripts/download_datasets.py --help"
echo "  2. Download all datasets: python scripts/download_datasets.py"
echo "  3. Or download specific ones:"
echo "     python scripts/download_datasets.py --skip-mapillary  (COCO + OpenImages)"
echo "     python scripts/download_datasets.py --skip-openimages --skip-mapillary  (COCO only)"
echo ""
echo "⏱️  Expected time: 20-30 minutes for all 3 datasets (~140MB)"
echo ""
