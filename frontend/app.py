# frontend/app.py

import os
import json
import streamlit as st
import requests

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="SEBI RAG", layout="wide")
st.title("SEBI Circulars – RAG Demo")

TABS = st.tabs(["Upload PDFs", "Document Stats", "Chat (English)"])

with TABS[0]:
    st.subheader("Upload up to 30 PDFs")
    files = st.file_uploader("Choose PDF files", type=["pdf"], accept_multiple_files=True)
    if files and st.button("Ingest"):
        if len(files) > 30:
            st.error("Please upload at most 30 PDFs.")
        else:
            with st.spinner("Uploading & parsing..."):
                m = {"files": [("files", (f.name, f.getvalue(), "application/pdf")) for f in files]}
                resp = requests.post(f"{API_URL}/upload", files=m["files"])  # type: ignore
                if resp.ok:
                    st.success(resp.json())
                else:
                    st.error(resp.text)

with TABS[1]:
    st.subheader("Stats")
    if st.button("Refresh stats"):
        r = requests.get(f"{API_URL}/stats")
        if r.ok:
            data = r.json()

            c1, c2, c3 = st.columns(3)
            c1.metric("Documents", data.get("total_documents"))
            c2.metric("Chunks (points)", data.get("total_chunks"))
            # c3.metric("Qdrant Segments", data.get("qdrant_segments") or "–")

            # c4, c5, c6 = st.columns(3)
            # c4.metric("Qdrant Points", data.get("qdrant_points") or "–")
            # c5.metric("Qdrant Vectors", data.get("qdrant_vectors") or "–")
            # show approx storage prominently
            c3.metric("Storage Used (approx)", data.get("storage_approx_human") or "0 B")

            # (optional) if you also keep disk-walk:
            # st.metric("Storage Used (disk)", data.get("storage_human") or "0 B")

            st.write("### By Department")
            st.json(data.get("by_department", {}))
            st.write("### By Month")
            st.json(data.get("by_month", {}))
        else:
            st.error(r.text)
            
with TABS[2]:
    st.subheader("Ask a question (English)")
    q = st.text_input("Your question")
    do_rerank = st.checkbox("Rerank", value=True)
    top_k = st.slider("Top-K", 4, 15, 8)
    if st.button("Ask") and q.strip():
        with st.spinner("Thinking..."):
            payload = {"query": q, "top_k": top_k, "do_rerank": do_rerank}
            r = requests.post(f"{API_URL}/query", json=payload)
            if r.ok:
                out = r.json()
                st.markdown("### Answer")
                st.write(out.get("answer", ""))
                st.markdown("---")
                st.markdown("### References")
                for ref in out.get("references", []):
                    st.write("- ", json.dumps(ref, ensure_ascii=False))
            else:
                st.error(r.text)