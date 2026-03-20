# Content Recognition

Computer vision system for automatic identification and classification of content types in architectural and construction drawings. Uses YOLO11 object detection with RAG-based document understanding for extracting floor plans, sections, structural details, and annotations from blueprint PDFs.

## Architecture

- **Object Detection** (`app.py`) - YOLO11 fine-tuned model for detecting and classifying drawing content blocks (floor plans, sections, elevations, details)
- **Document Processing** (`app2.py`) - PDF-to-image conversion with PyMuPDF, multi-page blueprint handling
- **RAG Pipeline** (`prompt.py`) - LangChain + OpenAI + Cohere reranking for semantic Q&A over detected drawing regions
- **Hybrid Search** - FAISS vector search combined with BM25 keyword matching for accurate document retrieval

## Stack

Python / Ultralytics YOLO11 / OpenCV / LangChain / OpenAI / Cohere / FAISS / BM25 / PyMuPDF

## Usage

```bash
pip install -r requirements.txt
python app.py --input data/blueprint.pdf
```

Pre-trained weights included (`best_small_yolo11_block_extraction.pt`) for immediate inference on architectural drawings.
