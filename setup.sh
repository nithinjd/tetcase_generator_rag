#!/bin/bash
# Setup script for Test Case Generator

echo "🧪 Test Case Generator - Setup Script"
echo "======================================"

# Check Python version
python_version=$(python3 --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)
echo "📌 Python version: $python_version"

if [[ $(echo "$python_version < 3.9" | bc -l) -eq 1 ]]; then
    echo "❌ Python 3.9 or higher is required"
    exit 1
fi

# Create virtual environment
echo ""
echo "📦 Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "⬆️ Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo ""
echo "📥 Installing dependencies..."
pip install -r requirements.txt

# Create directories
echo ""
echo "📁 Creating directories..."
mkdir -p data/pdfs
mkdir -p db

# Success message
echo ""
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "  1. Place your PDF test documentation in: data/pdfs/"
echo "  2. Activate the virtual environment: source venv/bin/activate"
echo "  3. Index your documents: python src/main.py ingest"
echo "  4. Generate test cases: python src/main.py generate \"your query\""
echo ""
echo "Or start the web UI:"
echo "  streamlit run src/app.py"
