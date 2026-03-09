"""Test: Find page numbers for grounding chunks using PyMuPDF."""
import time
import fitz  # PyMuPDF

PDF_PATH = "/Users/visheshpaliwal/repo/rag-all/RAG-Anything-lemnisca/Bioreactors - design, operation and novel applications.pdf"

# Grounding chunk texts from your actual log (20260307_154801.json)
CHUNKS = [
    "oxygen (DO), CO2, and cell densities (OD). However, these bioreactors\r\nare expensive and also time consuming to run in parallel batches. The increasing\r\nnumber of genetic and process permutations and optimizations needed to\r\nscreen for new products will need faster ways to collect all that data.",
    "The convection is achieved by placing\r\na microfabricated heater under each well and creating a temperature difference\r\nup to 4",
    "Microbioreactors for bioprocess\r\ndevelopment. J. Assoc. Lab. Autom., 12",
]

# Extract text per page
start = time.perf_counter()
doc = fitz.open(PDF_PATH)
pages_text = []
for page in doc:
    pages_text.append(page.get_text())
doc.close()
extract_time = time.perf_counter() - start
print(f"PDF: {len(pages_text)} pages extracted in {extract_time*1000:.1f}ms")

# Search for each chunk
for i, chunk in enumerate(CHUNKS):
    start = time.perf_counter()
    # Clean up chunk text for matching (normalize whitespace)
    search_text = " ".join(chunk.split())
    # Take a meaningful substring (first 80 chars) for faster/more reliable matching
    search_snippet = search_text[:100]

    found_pages = []
    for page_num, page_text in enumerate(pages_text, 1):
        normalized_page = " ".join(page_text.split())
        if search_snippet in normalized_page:
            found_pages.append(page_num)

    search_time = time.perf_counter() - start
    print(f"\nChunk {i+1}: \"{search_snippet[:60]}...\"")
    print(f"  Found on page(s): {found_pages} ({search_time*1000:.2f}ms)")
