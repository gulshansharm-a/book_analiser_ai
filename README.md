# book_analiser_ai

Local book/PDF structuring tools (Ollama + Gemma vision/text).

## Components
- `pdf_structurer/pdf_structurer.py` - main parser/CLI (PDF/DOC/DOCX, TOC/heading extraction, validation, academic/book modes).
- `pdf_structurer/academic.py` - per-page vision classification for academic pages.
- `pdf_structurer/book_pipeline.py` - 20-page chunk book analysis with rolling memory, TOC/topics, page summaries.
- `pdf_structurer/test_structure.py` - pytest tests.
- `pdf-ui/app.py` - upload UI with live progress, stop, page-wise results.
- `pdf_structurer/pdf-structure` - CLI wrapper.

## Run
```bash
python3 pdf-ui/app.py
# or
python3 pdf_structurer/pdf_structurer.py input.pdf --backend ollama --model gemma4:q4 --book -o out/
```

Requires local Ollama and a vision-capable model (e.g. `gemma4:12b-vision-q4`).
