#!/usr/bin/env bash
# setup_venv.sh — Create virtual environment and install all dependencies
set -e

PYTHON=${PYTHON:-python3}
VENV_DIR="venv"

echo "==> Checking Python version..."
$PYTHON --version

echo "==> Creating virtual environment in ./${VENV_DIR}/"
$PYTHON -m venv $VENV_DIR

echo "==> Activating virtual environment..."
source $VENV_DIR/bin/activate

echo "==> Upgrading pip..."
pip install --upgrade pip

echo "==> Installing dependencies from requirements.txt..."
pip install -r requirements.txt

echo "==> Installing project in editable mode..."
pip install -e .

echo "==> Registering Jupyter kernel..."
python -m ipykernel install --user --name browser_analytics --display-name "Browser Analytics"

echo ""
echo "✓ Setup complete!"
echo ""
echo "To activate the environment:"
echo "  source venv/bin/activate"
echo ""
echo "To launch Jupyter:"
echo "  jupyter notebook notebooks/"
echo ""
echo "To run tests:"
echo "  pytest tests/ -v --cov=src"
