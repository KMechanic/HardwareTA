# Day 24 — HardwareTA: Local RAG Agent for Datasheet Q&A

> Ask hardware engineering questions. Get answers with exact page citations. Runs 100% locally.

## What Is This?

**RAG = Retrieval Augmented Generation**

Instead of asking an LLM to guess from memory, we:
1. Chunk your PDF datasheets into small text pieces
2. Convert each piece into a vector (a list of numbers representing meaning)
3. Store all vectors in a local database (ChromaDB)
4. When you ask a question → find the most relevant pieces → feed them to the LLM
5. LLM answers citing exact page numbers

This is the same architecture used in AI-assisted hardware design tools like Flux.ai.

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| `PyMuPDF (fitz)` | Extract text from PDFs (handles complex layouts) |
| `sentence-transformers` | Convert text → 384-dim vectors (all-MiniLM-L6-v2) |
| `chromadb` | Local vector database for similarity search |
| `ollama + qwen2.5:3b` | Local LLM for answer generation |

---

## Setup (macOS M4)

### 1. Install Ollama
```bash
# Download from https://ollama.com/download
# Then in a separate terminal:
ollama serve
ollama pull qwen2.5:3b
```

### 2. Set Up Python Environment
```bash
# Clone or download this project, then:
chmod +x setup.sh
./setup.sh
```

This creates a `venv/` virtual environment and installs all packages.

> **Note on mediapipe:** If you need mediapipe for other projects, install it inside venv:
> `pip install mediapipe==0.10.33`
> It is NOT used in this project.

### 3. Add Datasheets (Optional)
Put any PDF datasheets in the `datasheets/` folder:

```
datasheets/
  esp32_datasheet.pdf
  stm32f103_datasheet.pdf
  mpu6050_datasheet.pdf
```

**Free datasheets:**
- ESP32: https://www.espressif.com/sites/default/files/documentation/esp32_datasheet_en.pdf
- STM32: https://www.st.com/resource/en/datasheet/stm32f103c8.pdf
- MPU6050: https://invensense.tdk.com/wp-content/uploads/2015/02/MPU-6000-Datasheet1.pdf

If you leave the folder empty, a synthetic demo datasheet is auto-created.

### 4. Run
```bash
source venv/bin/activate
python day24_rag.py
```

---

## How to Use

The agent starts with an automatic cross-document demo question, then opens an interactive Q&A loop:

```
Q: What is the maximum GPIO current?
Q: Explain the ADC attenuation settings
Q: What are the I2C pull-up resistor recommendations?
Q: What is the difference between deep-sleep and hibernation power modes?
Q: quit
```

Every answer includes:
- The answer with specific values from the datasheet
- `📎 Source: filename.pdf, Page N` citation
- Retrieval and generation timing

---

## Cross-Document Questions (TODO #2)

Once you have 2+ PDFs indexed, try questions that span multiple datasheets:

```
"Which component has a higher maximum operating temperature?"
"Compare the ADC resolution across all indexed components."
"What is the I2C pull-up recommendation and does each chip have built-in pull-ups?"
"Which component consumes less power in deep-sleep mode?"
```

These work because the retriever finds relevant chunks from **any** indexed document, not just one.

---

## Tuning Chunk Size (TODO #1)

In `main.py`, find:
```python
CHUNK_SIZE    = 500   # Characters per chunk
CHUNK_OVERLAP = 100   # Overlap between chunks
```

| Value | Effect |
|-------|--------|
| 300 | Precise retrieval, less context per chunk |
| 500 | Good default for datasheets ✓ |
| 800 | More context, slightly less precise |

Datasheets have register maps and tables — larger chunks keep related specs together.

---

## Project Structure

```
day24_hardwareTA/
├── main.py        ← Main agent (all logic with beginner comments)
├── setup.sh            ← One-shot setup script
├── README.md           ← This file
├── datasheets/         ← Put your PDFs here
│   └── (auto-created synthetic PDF if empty)
└── chroma_db/          ← Auto-created vector database (local, private)
```

---

## Ship Checklist

- [x] At least one PDF chunked and indexed
- [x] Question asked and answered with relevant passage
- [x] Page number citation included in answer
- [ ] 60-second screen recording
- [ ] README filled in (this file!)
- [ ] Posted to GitHub before 11:59 AM May 2nd

---

## Common Fixes

**`sentence-transformers` download slow** → ~90 MB model, wait it out. It caches after first run.

**`chromadb` version conflict** → `pip install "chromadb>=0.4"`

**PDF text empty** → Make sure you're using `fitz` (PyMuPDF), not `pypdf`. Complex layouts need fitz.

**Ollama timeout** → Make sure `ollama serve` is running in a separate terminal.

**No model found** → Run `ollama pull qwen2.5:3b` and wait for the ~2 GB download.