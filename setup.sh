#!/bin/bash
# ─────────────────────────────────────────────────────────────
# setup.sh — One-shot setup for Day 24 HardwareTA on macOS M4
# Run this ONCE before running day24_rag.py
#
# What it does:
#   1. Creates a Python virtual environment (venv)
#   2. Activates it
#   3. Installs all required packages inside the venv
#   4. Reminds you to start Ollama and pull the model
# ─────────────────────────────────────────────────────────────

set -e  # Exit immediately if any command fails

echo ""
echo "╔══════════════════════════════════════════╗"
echo "║    Day 24 HardwareTA — Setup Script      ║"
echo "╚══════════════════════════════════════════╝"
echo ""

# ── Step 1: Create virtual environment ──────────────────────
# A venv is an isolated Python environment.
# Packages installed here don't affect your system Python.
echo "📦 Creating virtual environment: venv/"
python3 -m venv venv
echo "✅ venv created"
echo ""

# ── Step 2: Activate venv ───────────────────────────────────
# This makes the venv's Python/pip the active ones
echo "🔌 Activating venv..."
source venv/bin/activate
echo "✅ venv active: $(which python)"
echo ""

# ── Step 3: Upgrade pip ─────────────────────────────────────
echo "⬆️  Upgrading pip..."
pip install --upgrade pip --quiet
echo ""

# ── Step 4: Install dependencies ────────────────────────────
# PyMuPDF    → reads PDF files (fitz)
# chromadb   → local vector database
# sentence-transformers → text → vector embeddings
# Note: mediapipe is NOT needed for this project.
#       But if you need it for other days: pip install mediapipe==0.10.33
echo "📥 Installing packages (this may take 2-3 minutes)..."
echo "   Installing PyMuPDF..."
pip install PyMuPDF --quiet

echo "   Installing chromadb (>=0.4 required)..."
pip install "chromadb>=0.4" --quiet

echo "   Installing sentence-transformers (~90 MB model download later)..."
pip install sentence-transformers --quiet

echo ""
echo "✅ All packages installed!"
echo ""

# ── Step 5: Remind about Ollama ─────────────────────────────
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  NEXT STEPS:"
echo ""
echo "  1. Install Ollama (if not already):"
echo "     https://ollama.com/download"
echo ""
echo "  2. In a NEW terminal, start Ollama:"
echo "     ollama serve"
echo ""
echo "  3. Pull the model (one time only, ~2 GB):"
echo "     ollama pull qwen2.5:3b"
echo ""
echo "  4. Put PDF datasheets in: datasheets/"
echo "     (Or run without them — a demo PDF is auto-created)"
echo ""
echo "  5. Activate venv and run the agent:"
echo "     source venv/bin/activate"
echo "     python main.py"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""