#!/bin/bash
# INSTALLATION SCRIPT
# This script sets up the emotion detection system on macOS/Linux

set -e  # Exit on error

echo ""
echo "╔════════════════════════════════════════════════════════════════════════════╗"
echo "║                    EMOTION DETECTION SYSTEM INSTALLER                      ║"
echo "║                      Multi-Modal Emotion Analysis                          ║"
echo "╚════════════════════════════════════════════════════════════════════════════╝"
echo ""

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Step 1: Check Python version
echo -e "${BLUE}[1/5]${NC} Checking Python version..."
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
REQUIRED_VERSION="3.8"

if python3 -c "import sys; sys.exit(0 if sys.version_info >= (3,8) else 1)"; then
    echo -e "${GREEN}✓${NC} Python ${PYTHON_VERSION} detected (required: ${REQUIRED_VERSION}+)"
else
    echo -e "${RED}✗${NC} Python 3.8+ required. You have ${PYTHON_VERSION}"
    echo "  Please install Python 3.8 or higher"
    exit 1
fi

echo ""

# Step 2: Create virtual environment
echo -e "${BLUE}[2/5]${NC} Setting up virtual environment..."
if [ -d "venv" ]; then
    echo -e "${YELLOW}⚠${NC}  Virtual environment already exists. Skipping..."
else
    python3 -m venv venv
    echo -e "${GREEN}✓${NC} Virtual environment created at ./venv"
fi

# Activate virtual environment
source venv/bin/activate
echo -e "${GREEN}✓${NC} Virtual environment activated"

echo ""

# Step 3: Install dependencies
echo -e "${BLUE}[3/5]${NC} Installing dependencies..."
echo "  This may take 2-5 minutes..."
pip install --upgrade pip setuptools wheel > /dev/null 2>&1
pip install -r requirements.txt

echo -e "${GREEN}✓${NC} Dependencies installed successfully"

echo ""

# Step 4: Verify installation
echo -e "${BLUE}[4/5]${NC} Verifying installation..."

PACKAGES=("librosa" "whisper" "transformers" "torch" "numpy")
all_installed=true

for package in "${PACKAGES[@]}"; do
    if python3 -c "import $package" 2>/dev/null; then
        echo -e "  ${GREEN}✓${NC} $package"
    else
        echo -e "  ${RED}✗${NC} $package"
        all_installed=false
    fi
done

if [ "$all_installed" = false ]; then
    echo -e "${RED}✗${NC} Some packages failed to install"
    exit 1
fi

echo -e "${GREEN}✓${NC} All packages verified"

echo ""

# Step 5: Show next steps
echo -e "${BLUE}[5/5]${NC} Installation complete!"
echo ""
echo -e "${GREEN}✓ SUCCESS!${NC} Emotion Detection System is ready to use"
echo ""
echo "═══════════════════════════════════════════════════════════════════════════"
echo ""
echo -e "${YELLOW}📍 NEXT STEPS:${NC}"
echo ""
echo "1. Activate the virtual environment:"
echo -e "   ${BLUE}source venv/bin/activate${NC}"
echo ""
echo "2. Run the system:"
echo -e "   ${BLUE}python main.py data/sample_audio.wav${NC}"
echo ""
echo "3. View documentation:"
echo -e "   ${BLUE}cat README.md${NC}"
echo ""
echo "4. Try the quick start guide:"
echo -e "   ${BLUE}python quickstart.py${NC}"
echo ""
echo "5. Run tests:"
echo -e "   ${BLUE}python test_system.py${NC}"
echo ""
echo "═══════════════════════════════════════════════════════════════════════════"
echo ""
echo -e "${YELLOW}💡 TIPS:${NC}"
echo "  • First run will download AI models (~2GB total)"
echo "  • Subsequent runs will be faster (models cached)"
echo "  • See README.md for detailed documentation"
echo "  • See ADVANCED_USAGE.md for integration examples"
echo ""
echo -e "${YELLOW}🔐 PRIVACY:${NC}"
echo "  • All processing is local (no external APIs used)"
echo "  • No internet required after first model download"
echo "  • Your audio data never leaves your machine"
echo ""
echo "═══════════════════════════════════════════════════════════════════════════"
echo ""
