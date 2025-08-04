# Router FCC ID Matching

Entity resolution between WiFi router data (Wikipedia) and FCC records using BM25 → Hybrid/FAISS/Ensemble reranking.

## Setup

1. Clone the repository
2. Download required files:
   - `embeddings.pkl` (147MB) - [Download link] or generate with `router_utils.py`
   - Place in repository root

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Set up environment:
   ```bash
   cp .env.example .env
   # Edit .env with your ES_PASSWORD and PERPLEXITY_API_KEY
   ```

## Quick Start

See CLAUDE.md for detailed workflow documentation.

## Large Files

This repository uses Git LFS for large files. After cloning:
```bash
git lfs pull
```

If embeddings.pkl is missing, it will be regenerated automatically when running the pipeline.