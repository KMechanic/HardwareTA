"""
╔══════════════════════════════════════════════════════════════╗
║       BUILDCORED — Day 24: HardwareTA RAG Agent              ║
║       Local AI that answers hardware questions from PDFs     ║
╚══════════════════════════════════════════════════════════════╝

WHAT THIS PROGRAM DOES (plain English):
  1. Reads PDF datasheets from a folder
  2. Splits them into small text chunks (like cutting a book into flashcards)
  3. Converts every chunk into a vector (a list of numbers that capture meaning)
  4. Stores all vectors in a local database (ChromaDB)
  5. When you ask a question → converts your question into a vector too
  6. Finds the chunks whose vectors are CLOSEST to your question vector
  7. Feeds those chunks + your question to a local LLM (Ollama)
  8. LLM answers citing exact page numbers from the datasheets

This is called RAG = Retrieval Augmented Generation.
It's the same pattern used in AI-assisted hardware design tools like Flux.ai.
"""

# ─────────────────────────────────────────────────────────────
# SECTION 1: IMPORTS
# Each import brings in an external tool we need.
# ─────────────────────────────────────────────────────────────

import os           # For file paths, folder creation
import sys          # For exiting the program with error messages
import subprocess   # For calling "ollama" as a shell command
import time         # For measuring how long retrieval/generation takes
import textwrap     # For wrapping long text nicely in the terminal

# ─────────────────────────────────────────────────────────────
# SECTION 2: DEPENDENCY CHECK
# Before doing anything, make sure all required libraries are installed.
# If any are missing, we print a helpful fix message and exit.
# ─────────────────────────────────────────────────────────────

missing = []

try:
    import fitz  # PyMuPDF — reads PDF files page by page
except ImportError:
    missing.append("PyMuPDF")

try:
    import chromadb  # Vector database — stores and searches embeddings
except ImportError:
    missing.append("chromadb>=0.4")

try:
    from sentence_transformers import SentenceTransformer
    # sentence-transformers — converts text to numerical vectors (embeddings)
except ImportError:
    missing.append("sentence-transformers")

if missing:
    print(f"\n❌ Missing packages: {', '.join(missing)}")
    print(f"   Fix: pip install {' '.join(missing)}")
    print("   Then re-run this script.")
    sys.exit(1)

# Safe to import now that we've confirmed they exist
import fitz
import chromadb
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────────────────────────
# SECTION 3: CHECK OLLAMA IS RUNNING
# Ollama is a local server that runs LLM models (like qwen2.5:3b).
# It must be running before we try to generate answers.
# ─────────────────────────────────────────────────────────────

def check_ollama():
    """
    Verify that ollama is running AND the required model is downloaded.
    If ollama isn't running:  run `ollama serve` in a separate terminal.
    If the model is missing:  run `ollama pull qwen2.5:3b`.
    """
    try:
        # Run `ollama list` shell command; capture its output as text
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            timeout=5
        )
        # Check if qwen2.5 appears in the list of downloaded models
        if "qwen2.5" not in result.stdout.lower():
            print("❌ Model not found. Run: ollama pull qwen2.5:3b")
            sys.exit(1)
        print("✅ Ollama is running and qwen2.5:3b is available")
    except FileNotFoundError:
        print("❌ Ollama not found. Install from: https://ollama.com")
        sys.exit(1)
    except subprocess.TimeoutExpired:
        print("❌ Ollama not responding. Run: ollama serve")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Ollama error: {e}")
        sys.exit(1)

check_ollama()

# The model name used for all LLM calls
MODEL = "qwen2.5:3b"

# ─────────────────────────────────────────────────────────────
# SECTION 4: DATASHEET FOLDER SETUP
# We look for PDFs in a folder called "datasheets/".
# If it's empty, we create a synthetic demo PDF automatically.
# ─────────────────────────────────────────────────────────────

DATASHEET_DIR = "datasheets"
os.makedirs(DATASHEET_DIR, exist_ok=True)  # Create folder if it doesn't exist


def get_datasheets():
    """
    Return a list of PDF paths from the datasheets/ folder.
    If no real PDFs exist, generate a synthetic demo datasheet.

    To use real datasheets, put any .pdf files in the datasheets/ folder.
    Good free sources:
      ESP32:   https://www.espressif.com/sites/default/files/documentation/esp32_datasheet_en.pdf
      STM32:   https://www.st.com/resource/en/datasheet/stm32f103c8.pdf
      MPU6050: https://invensense.tdk.com/wp-content/uploads/2015/02/MPU-6000-Datasheet1.pdf
    """
    pdfs = [f for f in os.listdir(DATASHEET_DIR) if f.lower().endswith(".pdf")]

    if pdfs:
        print(f"✅ Found {len(pdfs)} PDF(s): {', '.join(pdfs)}")
        return [os.path.join(DATASHEET_DIR, p) for p in sorted(pdfs)]

    # No real PDFs found — create a synthetic one for demonstration
    print("⚠️  No PDFs in datasheets/. Creating synthetic demo datasheet...")
    path = create_synthetic_datasheet()
    return [path]


def create_synthetic_datasheet():
    """
    Build a fake but realistic microcontroller datasheet using PyMuPDF.
    This lets you run the full pipeline even without a real PDF.
    Each tuple below becomes one page of the PDF.
    """
    doc = fitz.open()  # Create a new empty PDF document

    # List of (page title, page content) tuples
    pages_content = [
        (
            "Page 1 — ORCAS-MCU32 Overview",
            """ORCAS-MCU32 Microcontroller — Overview

The ORCAS-MCU32 is a dual-core 32-bit microcontroller based on the Xtensa LX6
architecture. Core clock: up to 240 MHz. SRAM: 520 KB. Flash: 4 MB embedded.

Wireless: WiFi 802.11 b/g/n (2.4 GHz) and Bluetooth 4.2/BLE.
Operating voltage: 2.3 V to 3.6 V. Typical: 3.3 V.
Operating temperature: -40°C to 85°C (commercial), -40°C to 125°C (industrial).
Package: QFN48. Dimensions: 5 mm × 5 mm.
"""
        ),
        (
            "Page 2 — GPIO and PWM",
            """GPIO Configuration

34 programmable GPIO pins total.
GPIO 6–11: reserved for SPI flash — DO NOT USE for general I/O.
Max current per GPIO pin: 40 mA. Total chip GPIO current: 1200 mA.
Logic levels: LOW < 0.8 V, HIGH > 2.0 V (at 3.3 V supply).
Internal pull-up: ~45 kΩ. Internal pull-down: ~45 kΩ.

PWM (Pulse Width Modulation)

16 independent PWM channels via LED controller (LEDC).
Frequency range: 1 Hz to 40 MHz. Duty resolution: up to 16-bit.
Use cases: LED dimming (0–100%), servo motor control (50 Hz, 1–2 ms pulses).
2 hardware timer groups; each group has 2 × 64-bit general-purpose timers.
"""
        ),
        (
            "Page 3 — I2C and SPI Interfaces",
            """I2C Interface

2 I2C controllers (I2C0, I2C1). Both support master and slave modes.
Standard mode: 100 kHz. Fast mode: 400 kHz. Fast-plus mode: 1 MHz.
Address formats: 7-bit and 10-bit. ACK/NACK per I2C spec (NXP UM10204).
Recommended external pull-up resistors: 4.7 kΩ to 3.3 V for fast mode,
or 2.2 kΩ for fast-plus mode. Internal pull-ups insufficient above 100 kHz.

SPI Interface

4 SPI peripherals: SPI0 and SPI1 for internal flash; SPI2 and SPI3 for user.
Max clock frequency: 80 MHz (SPI2/SPI3). Supports full-duplex and half-duplex.
Modes: CPOL/CPHA = 0,0 | 0,1 | 1,0 | 1,1. DMA support for transfers >32 bytes.
"""
        ),
        (
            "Page 4 — ADC Specifications",
            """Analog-to-Digital Converter (ADC)

Two SAR ADC modules: ADC1 (8 channels), ADC2 (10 channels, shared with WiFi).
Resolution: 12-bit (output range 0–4095). Internal reference: 1.1 V ±5%.

Attenuation settings (extends input range):
  0  dB attenuation: 0 V – 1.1 V input range
  2.5 dB attenuation: 0 V – 1.5 V input range
  6  dB attenuation: 0 V – 2.2 V input range
  11 dB attenuation: 0 V – 3.3 V input range (recommended for most sensors)

Max sampling rate: 100 KSPS (thousand samples per second).
Note: ADC2 cannot be used while WiFi is active. Use ADC1 for reliable readings.
DNL: ±1 LSB typical. INL: ±2 LSB typical.
"""
        ),
        (
            "Page 5 — Power Consumption",
            """Power Modes and Consumption

Active mode (both cores running, WiFi TX):   240 mA peak
Active mode (both cores running, no WiFi):    80 mA typical
Modem-sleep (CPU on, WiFi off):               20 mA typical
Light-sleep (CPU paused, RAM retained):        0.8 mA
Deep-sleep (only ULP co-processor active):    10 µA
Hibernation (RTC timer only):                  5 µA

Wake-up sources for deep-sleep:
  - RTC timer (time-based wake)
  - External GPIO touch sensor
  - ULP (Ultra Low Power) co-processor result
  - UART input (any edge)

Battery life tip: duty-cycling with deep-sleep at 10 µA vs always-on at 80 mA
extends a 1000 mAh battery from ~12 hours to ~8000 hours.
"""
        ),
    ]

    # Build the PDF: one page per item in pages_content
    for title, body in pages_content:
        page = doc.new_page(width=595, height=842)  # A4 size in points

        # Write the page title in larger bold-looking font
        page.insert_text((50, 60), title, fontsize=14, color=(0, 0, 0.6))

        # Write a separator line (drawn as a rectangle)
        page.draw_line((50, 75), (545, 75), color=(0.5, 0.5, 0.5), width=1)

        # Write the main body text
        page.insert_text((50, 95), body.strip(), fontsize=9.5, color=(0, 0, 0))

    # Save the PDF to the datasheets folder
    output_path = os.path.join(DATASHEET_DIR, "ORCAS-MCU32-synthetic-datasheet.pdf")
    doc.save(output_path)
    doc.close()

    print(f"✅ Synthetic datasheet created: {output_path}")
    return output_path


# ─────────────────────────────────────────────────────────────
# SECTION 5: CHUNKING PARAMETERS
#
# WHY CHUNKING?
# A PDF might be 100 pages long. We can't feed all of it to the
# embedding model or LLM at once. So we cut the text into chunks.
# Each chunk gets its own vector and is stored separately.
#
# TUNING GUIDE:
#   CHUNK_SIZE = 300  → smaller chunks, more precise but less context
#   CHUNK_SIZE = 500  → good default for datasheets (our choice)
#   CHUNK_SIZE = 800  → larger chunks, more context but noisier retrieval
#
# CHUNK_OVERLAP means adjacent chunks share some text.
# This prevents a useful sentence from being cut in half between chunks.
# ─────────────────────────────────────────────────────────────

CHUNK_SIZE    = 500   # Characters per chunk — tuned for datasheet content
CHUNK_OVERLAP = 100   # Characters shared between consecutive chunks


# ─────────────────────────────────────────────────────────────
# SECTION 6: PDF TEXT EXTRACTION
# We use PyMuPDF (fitz) to extract text from each page.
# fitz handles complex PDF layouts far better than pypdf.
# ─────────────────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path):
    """
    Open a PDF and extract the text from every page.

    Returns a list of dicts, one per page that has text:
      { "page": int, "text": str, "source": filename }

    The "page" number is 1-indexed (human-readable, not 0-indexed).
    """
    doc = fitz.open(pdf_path)  # Open the PDF file
    pages = []

    for page_num in range(len(doc)):        # Iterate over each page
        page = doc[page_num]
        text = page.get_text("text")        # Extract raw text as a string

        if text.strip():                    # Skip blank/image-only pages
            pages.append({
                "page":   page_num + 1,     # Human-readable page number
                "text":   text,
                "source": os.path.basename(pdf_path)  # Just the filename
            })

    doc.close()
    return pages


# ─────────────────────────────────────────────────────────────
# SECTION 7: CHUNKING LOGIC
# Split each page's text into overlapping fixed-size chunks.
# We slide a window of CHUNK_SIZE across the text,
# stepping forward by (CHUNK_SIZE - CHUNK_OVERLAP) each time.
# ─────────────────────────────────────────────────────────────

def chunk_pages(pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Split page text into overlapping character-level chunks.

    Visual example (chunk_size=10, overlap=3):
      "ABCDEFGHIJKLMNOP"
       └──chunk1──┘
             └──chunk2──┘
                    └──chunk3──┘

    Returns a list of chunk dicts with text, page, source, and a unique id.
    """
    chunks = []

    for page_data in pages:
        text  = page_data["text"]
        start = 0

        while start < len(text):
            end        = start + chunk_size
            chunk_text = text[start:end].strip()

            # Skip chunks that are too short to be meaningful
            if len(chunk_text) > 50:
                chunk_id = (
                    f"{page_data['source']}_p{page_data['page']}_c{start}"
                )
                chunks.append({
                    "text":   chunk_text,
                    "page":   page_data["page"],
                    "source": page_data["source"],
                    "id":     chunk_id
                })

            # Slide the window forward (minus overlap so chunks share text)
            start += chunk_size - overlap

    return chunks


# ─────────────────────────────────────────────────────────────
# SECTION 8: VECTOR DATABASE (ChromaDB)
#
# ChromaDB is a local vector database.
# Think of it as a smart filing cabinet that stores text chunks
# alongside their numerical vectors (embeddings).
# When you search, it finds the chunks that are semantically
# closest to your query vector — not just keyword matches.
# ─────────────────────────────────────────────────────────────

def setup_chromadb():
    """
    Initialize (or reset) the ChromaDB collection.

    PersistentClient saves the database to disk in ./chroma_db/
    so you don't have to re-index every run. We still reset here
    so re-running always reflects the current datasheets folder.
    """
    # Create (or connect to) a database stored in this folder
    client = chromadb.PersistentClient(path="./chroma_db")

    # Delete old collection if it exists (fresh start each run)
    try:
        client.delete_collection("datasheets")
    except Exception:
        pass  # No collection existed — that's fine

    # Create a new collection.
    # hnsw:space = "cosine" means similarity is measured by angle,
    # not raw distance. Better for text embeddings.
    collection = client.create_collection(
        name="datasheets",
        metadata={"hnsw:space": "cosine"}
    )

    return client, collection


def index_chunks(collection, chunks, embedder):
    """
    Convert each chunk to a vector embedding and store in ChromaDB.

    Steps:
      1. Batch the chunk texts (32 at a time for efficiency)
      2. Call embedder.encode() → returns a matrix of float vectors
      3. Call collection.add() to store text + vector + metadata
    """
    print(f"  🔢 Embedding {len(chunks)} chunks into vectors...")

    texts = [c["text"] for c in chunks]

    # Process in batches of 32 (avoids memory spikes on large PDFs)
    batch_size    = 32
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        # encode() returns a numpy array shape (batch_size, 384)
        embeddings = embedder.encode(batch, show_progress_bar=False)
        all_embeddings.extend(embeddings.tolist())  # Convert to plain Python lists

    # Store everything in ChromaDB in one call
    collection.add(
        documents  = texts,
        embeddings = all_embeddings,
        ids        = [c["id"]     for c in chunks],
        metadatas  = [{"page": c["page"], "source": c["source"]} for c in chunks]
    )

    print(f"  ✅ Indexed {len(chunks)} chunks in ChromaDB")


# ─────────────────────────────────────────────────────────────
# SECTION 9: RETRIEVAL
# Given a question, find the most relevant chunks.
# We embed the question → get its vector → find nearest neighbors.
# ─────────────────────────────────────────────────────────────

def retrieve(collection, embedder, query, n_results=4):
    """
    Semantic search: find the n_results chunks closest to the query.

    How it works:
      1. Convert the user's question into a vector
      2. ChromaDB computes cosine similarity vs. every stored chunk vector
      3. Return the top n_results matches

    n_results=4 gives more context for cross-document questions.
    """
    # Embed the question (returns a 1×384 matrix; we take row 0)
    query_vector = embedder.encode([query])[0].tolist()

    # Query ChromaDB for closest matching chunks
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=n_results
    )

    return results


# ─────────────────────────────────────────────────────────────
# SECTION 10: LLM ANSWER GENERATION
# We build a prompt that includes:
#   - Retrieved context chunks (with source + page labels)
#   - The user's question
# Then send it to the Ollama LLM via shell command.
# The LLM is instructed to cite sources in its answer.
# ─────────────────────────────────────────────────────────────

def generate_answer(query, retrieved_results):
    """
    Feed the retrieved chunks + question to the local LLM and return the answer.

    The prompt is structured as:
      [SYSTEM ROLE] → tells the model it's a hardware engineering assistant
      [CONTEXT]     → the actual datasheet excerpts with page labels
      [QUESTION]    → the user's question
      [INSTRUCTION] → tells the model to cite source and page number

    Returns: (answer_text, list_of_metadata_dicts)
    """
    # Unpack the retrieval results (ChromaDB wraps results in nested lists)
    docs  = retrieved_results["documents"][0]   # List of text chunks
    metas = retrieved_results["metadatas"][0]   # List of {page, source} dicts

    # Build the context block with numbered source labels
    context_parts = []
    for i, (doc, meta) in enumerate(zip(docs, metas)):
        label = f"[Source {i+1}: {meta['source']}, Page {meta['page']}]"
        context_parts.append(f"{label}\n{doc}")

    context = "\n\n".join(context_parts)

    # Assemble the full prompt
    prompt = f"""You are a hardware engineering assistant helping engineers read component datasheets.
Answer the question using ONLY the datasheet excerpts provided below.
Always cite the source filename and page number that supports your answer.
If comparing across multiple sources, reference each one explicitly.

DATASHEET EXCERPTS:
{context}

QUESTION: {query}

Provide a clear, specific answer with exact values where available.
Always end with: "📎 Source: [filename], Page [N]"
If multiple sources are used, list each one."""

    try:
        # Call ollama via shell: `ollama run qwen2.5:3b "<prompt>"`
        result = subprocess.run(
            ["ollama", "run", MODEL, prompt],
            capture_output=True,
            text=True,
            timeout=90    # Give LLM up to 90 seconds to respond
        )
        return result.stdout.strip(), metas

    except subprocess.TimeoutExpired:
        return "⏱️ LLM timed out. Try a shorter question or faster model.", metas

    except Exception as e:
        return f"❌ LLM error: {e}", metas


# ─────────────────────────────────────────────────────────────
# SECTION 11: CROSS-DOCUMENT QUESTION DEMO
#
# TODO #2 — YOUR JOB:
# Uncomment one of these questions below and run the script.
# A cross-document question asks something that spans MULTIPLE PDFs.
# This is what makes RAG powerful: it retrieves from wherever the
# answer lives, even if spread across different documents.
#
# To try cross-document queries:
#   1. Add 2+ PDFs to datasheets/ (e.g., ESP32 + STM32 datasheets)
#   2. Uncomment a question below
#   3. Run the script — it will auto-ask that question first
#
# ─────────────────────────────────────────────────────────────

CROSS_DOC_QUESTION = (
    # Uncomment one of these to auto-ask it at startup:

    # "Which component has a higher maximum operating temperature?"
    # "What is the I2C pull-up resistor recommendation and does this chip have built-in pull-ups?"
    # "Compare the ADC resolution and input voltage range across all indexed datasheets."
    # "What are the deep-sleep current consumption specs for each component?"
    "What is the maximum GPIO current and what PWM frequency range is supported?"  # Default cross-section question
)


# ─────────────────────────────────────────────────────────────
# SECTION 12: MAIN FUNCTION
# Orchestrates all steps: load → embed → index → Q&A loop
# ─────────────────────────────────────────────────────────────

def main():
    print()
    print("╔══════════════════════════════════════════════════════╗")
    print("║           📚  HardwareTA — Day 24                   ║")
    print("║   Local RAG Agent for Component Datasheet Q&A       ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()

    # ── Step 1: Find PDFs ────────────────────────────────────
    print("📂 Step 1: Scanning datasheets/ folder for PDFs...")
    pdf_paths = get_datasheets()
    print()

    # ── Step 2: Load Embedding Model ────────────────────────
    # "all-MiniLM-L6-v2" is a compact 80 MB model that converts
    # sentences to 384-dimensional vectors. Fast and accurate.
    # First run downloads it; subsequent runs use the cache.
    print("🧠 Step 2: Loading sentence embedding model...")
    print("   (First run downloads ~80 MB — please wait...)")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    print("✅ Embedding model ready")
    print()

    # ── Step 3: Extract and Chunk PDFs ──────────────────────
    print("📄 Step 3: Extracting text and chunking PDFs...")
    print(f"   Settings: chunk_size={CHUNK_SIZE} chars, overlap={CHUNK_OVERLAP} chars")
    all_chunks = []

    for pdf_path in pdf_paths:
        fname  = os.path.basename(pdf_path)
        pages  = extract_text_from_pdf(pdf_path)
        chunks = chunk_pages(pages)
        all_chunks.extend(chunks)

        print(f"   📄 {fname}: {len(pages)} pages → {len(chunks)} chunks")

    print(f"\n   Total: {len(all_chunks)} chunks across {len(pdf_paths)} file(s)")
    print()

    # ── Step 4: Index in ChromaDB ───────────────────────────
    print("🗄️  Step 4: Embedding chunks and indexing in ChromaDB...")
    _, collection = setup_chromadb()
    index_chunks(collection, all_chunks, embedder)
    print()

    # ── Step 5: Auto-ask the cross-document question ────────
    print("=" * 56)
    print("🤖 DEMO: Auto-asking a cross-document question first...")
    print("=" * 56)
    print(f"\n❓ Q: {CROSS_DOC_QUESTION}")
    print("\n🔍 Retrieving relevant passages...")

    t0      = time.time()
    results = retrieve(collection, embedder, CROSS_DOC_QUESTION)
    t_ret   = time.time() - t0

    print("💭 Generating answer with LLM...")
    t1              = time.time()
    answer, metas   = generate_answer(CROSS_DOC_QUESTION, results)
    t_gen           = time.time() - t1

    # Display the answer
    print()
    print("─" * 56)
    print("📝 ANSWER:")
    print()
    for line in textwrap.wrap(answer, width=54):
        print(f"  {line}")
    print()
    print("📎 Retrieved from:")
    for meta in metas:
        print(f"   • {meta['source']}, Page {meta['page']}")
    print(f"⚡ Retrieve: {t_ret:.2f}s | Generate: {t_gen:.1f}s")
    print("─" * 56)
    print()

    # ── Step 6: Interactive Q&A Loop ────────────────────────
    print("=" * 56)
    print("  HardwareTA is ready! Ask any hardware question.")
    print("  Try questions like:")
    print("    'What is the operating voltage?'")
    print("    'Explain the ADC attenuation settings.'")
    print("    'What is the I2C pull-up recommendation?'")
    print("    'What are the power modes and current usage?'")
    print("  Type 'quit' to exit.")
    print("=" * 56)
    print()

    while True:
        try:
            query = input("Q: ").strip()
        except (EOFError, KeyboardInterrupt):
            # Ctrl+C or Ctrl+D → exit gracefully
            break

        if not query:
            continue

        if query.lower() in ("quit", "exit", "q"):
            break

        # Retrieve relevant chunks
        print("\n🔍 Retrieving relevant passages...")
        t0      = time.time()
        results = retrieve(collection, embedder, query)
        t_ret   = time.time() - t0

        # Generate answer with LLM
        print("💭 Generating answer...")
        t1            = time.time()
        answer, metas = generate_answer(query, results)
        t_gen         = time.time() - t1

        # Print the full response
        print()
        print("─" * 56)
        print("📝 ANSWER:")
        print()
        # Wrap long answers at 54 chars for terminal readability
        for line in answer.split("\n"):
            if line.strip():
                for wrapped in textwrap.wrap(line, width=54):
                    print(f"  {wrapped}")
            else:
                print()

        print()
        print("📎 Retrieved from:")
        for meta in metas:
            print(f"   • {meta['source']}, Page {meta['page']}")
        print(f"⚡ Retrieve: {t_ret:.2f}s | Generate: {t_gen:.1f}s")
        print("─" * 56)
        print()

    print("\n👋 HardwareTA session ended. See you tomorrow for Day 25!")


# ─────────────────────────────────────────────────────────────
# SECTION 13: ENTRY POINT
# Python runs this block only when the file is run directly:
#   python day24_rag.py
# (Not when imported as a module by another script)
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()