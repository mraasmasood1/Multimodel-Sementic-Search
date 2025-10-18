# Multi-Modal Semantic Search — Ready-to-run

This repository contains a ready-to-run multi-modal (text + image) semantic search demo implemented in Python.
It creates a synthetic product dataset (images + metadata), generates embeddings (text + image), builds FAISS indexes,
and provides a simple interactive Streamlit UI and CLI for testing text, image, and hybrid search.

## Quick start

1. Create a virtual environment and install deps:
   ```bash
   python -m venv venv
   source venv/bin/activate   # on Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Generate synthetic dataset (default 600 products):
   ```bash
   python src/create_synthetic_dataset.py --n 600
   ```

3. Generate embeddings (may download models first time):
   ```bash
   python src/generate_embeddings.py
   ```

4. Build FAISS indexes:
   ```bash
   python src/build_indexes.py
   ```

5. Run Streamlit UI (optional):
   ```bash
   streamlit run src/ui_streamlit.py
   ```

6. Try CLI queries:
   ```bash
   python src/cli_demo.py --text "red running shoes under $100" --topk 5
   python src/cli_demo.py --image data/images/0001.jpg --topk 5
   python src/cli_demo.py --text "leather jacket" --image data/images/0002.jpg --topk 5
   ```

## Notes
- The code uses CPU-only models (SentenceTransformers + CLIP via `transformers`).
- Models will download from Hugging Face the first time (internet required for initial download).
- Synthetic images are simple colored rectangles with text — good enough to test image embeddings.
