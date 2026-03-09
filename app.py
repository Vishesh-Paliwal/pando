import json
import logging
from datetime import datetime
from pathlib import Path

import streamlit as st
from config import get_client, DEFAULT_TOP_K
from store_manager import (
    create_store,
    list_stores,
    delete_store,
    upload_book_from_bytes,
    upload_enriched_text,
    list_documents,
)
from pdf_enrichment.enricher import enrich_pdf_from_bytes
from query_engine import query
from citations import format_citations, format_references_markdown
from response_logger import log_response

st.set_page_config(page_title="Biology Book RAG", layout="wide")
st.title("Biology Book RAG")

# --- Session state init ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "client" not in st.session_state:
    st.session_state.client = None
if "stores_cache" not in st.session_state:
    st.session_state.stores_cache = []

# --- Initialize client from .env ---
if st.session_state.client is None:
    try:
        st.session_state.client = get_client()
    except ValueError:
        st.error("GOOGLE_API_KEY not found in .env file. Please set it and restart.")
        st.stop()

client = st.session_state.client

# --- Sidebar ---
with st.sidebar:

    # --- Store Management ---
    st.divider()
    st.subheader("Store Management")

    new_store_name = st.text_input("New store name")
    if st.button("Create Store") and new_store_name:
        with st.spinner("Creating store..."):
            try:
                store = create_store(client, new_store_name)
                st.success(f"Created: {store.name}")
                st.session_state.stores_cache = []
            except Exception as e:
                st.error(str(e))

    # Refresh stores list
    if st.button("Refresh Stores") or not st.session_state.stores_cache:
        try:
            st.session_state.stores_cache = list_stores(client)
        except Exception as e:
            st.error(f"Failed to list stores: {e}")

    stores = st.session_state.stores_cache
    store_options = {
        f"{getattr(s, 'display_name', 'Unnamed')} ({s.name})": s.name
        for s in stores
    }

    if not store_options:
        st.info("No stores yet. Create one above.")
        st.stop()

    selected_label = st.selectbox("Active Store", options=list(store_options.keys()))
    active_store = store_options[selected_label]

    # Delete store
    if st.button("Delete Selected Store", type="secondary"):
        with st.spinner("Deleting..."):
            try:
                delete_store(client, active_store)
                st.success("Deleted")
                st.session_state.stores_cache = []
                st.rerun()
            except Exception as e:
                st.error(str(e))

    # --- Upload Books ---
    st.divider()
    st.subheader("Upload Books")

    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
    enrich_enabled = st.checkbox(
        "Enrich PDF (describe images/tables with AI)",
        value=True,
        help="Uses Gemini Vision to describe charts, diagrams, tables, and images. "
             "Makes visual content searchable.",
    )
    if uploaded_file and st.button("Upload to Store"):
        pdf_bytes = uploaded_file.read()
        if enrich_enabled:
            try:
                progress_bar = st.progress(0, text="Detecting visual content...")
                status_text = st.empty()

                def progress_cb(current, total, page_num):
                    progress_bar.progress(
                        current / total,
                        text=f"Describing page {page_num + 1}... ({current}/{total})",
                    )

                enriched_text, stats = enrich_pdf_from_bytes(
                    client, pdf_bytes, uploaded_file.name,
                    progress_callback=progress_cb,
                )
                progress_bar.empty()

                st.info(
                    f"Enrichment done: {stats['total_pages']} pages, "
                    f"{stats['visual_pages']} visual "
                    f"({stats['pages_with_images']} images, "
                    f"{stats['pages_with_tables']} tables, "
                    f"{stats['pages_with_drawings']} diagrams)"
                )

                with st.spinner("Uploading enriched version to store..."):
                    enriched_name = uploaded_file.name.replace(".pdf", "_enriched.txt")
                    upload_enriched_text(client, active_store, enriched_text, enriched_name)
                    st.success(f"Uploaded: {enriched_name}")
            except Exception as e:
                st.error(f"Enrichment failed: {e}")
        else:
            with st.spinner(f"Uploading '{uploaded_file.name}'..."):
                try:
                    upload_book_from_bytes(
                        client, active_store, pdf_bytes, uploaded_file.name
                    )
                    st.success(f"Uploaded: {uploaded_file.name}")
                except Exception as e:
                    st.error(f"Upload failed: {e}")

    # Show documents in store
    with st.expander("Documents in store"):
        try:
            docs = list_documents(client, active_store)
            if docs:
                for doc in docs:
                    st.text(f"• {getattr(doc, 'display_name', doc.name)}")
            else:
                st.text("No documents yet.")
        except Exception as e:
            st.text(f"Could not list documents: {e}")

    # --- Settings ---
    st.divider()
    st.subheader("Settings")
    top_k = st.slider("Top-K (retrieval chunks)", min_value=1, max_value=20, value=DEFAULT_TOP_K)

# --- Main Area ---
mode = st.radio(
    "Query Mode",
    options=["strict", "augmented"],
    format_func=lambda x: "Book Only" if x == "strict" else "Book + AI",
    horizontal=True,
)

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("references"):
            with st.expander("References"):
                st.markdown(msg["references"])

# Chat input
if prompt := st.chat_input("Ask a question about your biology books..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Query
    with st.chat_message("assistant"):
        with st.spinner("Searching books and generating answer..."):
            try:
                response = query(client, active_store, prompt, mode=mode, top_k=top_k)
                log_response(prompt, mode, response)
                cited_text, references = format_citations(response)
                ref_markdown = format_references_markdown(references)

                st.markdown(cited_text)
                if ref_markdown:
                    with st.expander("References"):
                        st.markdown(ref_markdown)

                # Show token usage
                usage = getattr(response, "usage_metadata", None)
                if usage:
                    prompt_t = getattr(usage, "prompt_token_count", 0) or 0
                    candidates_t = getattr(usage, "candidates_token_count", 0) or 0
                    total_t = getattr(usage, "total_token_count", 0) or 0
                    st.caption(f"Tokens — input: {prompt_t} | output: {candidates_t} | total: {total_t}")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": cited_text,
                    "references": ref_markdown,
                })
            except Exception as e:
                error_msg = f"Error: {e}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                })
