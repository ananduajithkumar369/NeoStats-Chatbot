import os
import glob
import numpy as np
import pdfplumber
from models.embeddings import embed_texts

INDEX_FILE = "vector_index.npy"
TEXTS_FILE = "vector_texts.npy"

def read_pdf(path):
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            txt = page.extract_text()
            if txt:
                text += txt + "\n"
    return text

def load_documents():
    docs = []
    for path in glob.glob("docs/*"):
        if path.endswith(".pdf"):
            text = read_pdf(path)
        else:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
        # Split into chunks
        chunks = [text[i:i+800] for i in range(0, len(text), 800)]
        docs.extend(chunks)
    return docs

def build_index():
    docs = load_documents()
    if not docs:
        print("No documents found!")
        return

    embeddings = embed_texts(docs)
    np.save(INDEX_FILE, embeddings)
    np.save(TEXTS_FILE, docs)

    print("Index built successfully (without FAISS)!")

if __name__ == "__main__":
    build_index()