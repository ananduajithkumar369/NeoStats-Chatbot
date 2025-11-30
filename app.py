# app.py
import os
import streamlit as st
from utils.retriever import retrieve
from utils.web_search import bing_search
from models.llm import ask_llm
from config import config as cfg

st.set_page_config(page_title="NeoStats RAG Chatbot", layout="wide")

st.title("NeoStats — RAG Chatbot (Streamlit)")
st.markdown(
    "Ask questions about the uploaded docs or the web. "
    "Uses embeddings + FAISS for retrieval and OpenAI for answers."
)

# Sidebar
with st.sidebar:
    st.header("Settings")
    mode = st.selectbox("Response mode", ["Concise", "Detailed"])
    use_web = st.checkbox("Enable live web search (optional)", value=False)
    top_k = st.slider("Documents to retrieve (top k)", 1, 8, cfg.TOP_K)

# Instructions
st.info(
    "Put your documents (PDF/TXT) inside the `docs/` folder and run "
    "`python -m utils.index_docs` to create the index."
)

# User query input
query = st.text_input("Enter your question:", "")

if st.button("Search"):
    if not query.strip():
        st.warning("Type a question first.")
    else:
        try:
            # Retrieve relevant docs
            with st.spinner("Retrieving relevant documents..."):
                docs = retrieve(query, top_k=top_k)

            st.subheader("Retrieved Documents")
            for d in docs:
                st.write(
                    f"**Source:** {d['document']['source']} — **score:** {d['score']:.3f}"
                )
                st.write(
                    d['document']['text'][:800]
                    + ("..." if len(d['document']['text']) > 800 else "")
                )

            # Optional web search
            web_results = []
            if use_web:
                with st.spinner("Running web search..."):
                    web_results = bing_search(query, count=3)
                if web_results:
                    st.subheader("Web Results")
                    for w in web_results:
                        st.markdown(f"- [{w['name']}]({w['url']}) — {w['snippet']}")

            # Build context for LLM
            context = "\n\n".join(
                [f"Source: {d['document']['source']}\n{d['document']['text']}" for d in docs]
            )
            if use_web and web_results:
                webtxt = "\n".join(
                    [f"{w['name']}: {w['snippet']} ({w['url']})" for w in web_results]
                )
                context += "\n\nWebSearchResults:\n" + webtxt

            # Prompt for LLM
            prompt = f"""
You are an assistant. Use the following context from documents and web search to answer the user's question.
Context:
{context}

Question:
{query}

Instructions:
- If the answer is present in the context, answer citing the document source.
- If not found, say 'I could not find that in the documents; consider enabling web search or add more docs.'
- Keep answer {'short and concise.' if mode == 'Concise' else 'detailed and explain your steps.'}
"""

            # Ask LLM
            with st.spinner("Asking LLM..."):
                resp = ask_llm(prompt, max_tokens=512, temperature=0.0)

            st.subheader("Answer")
            st.write(resp)

        except Exception as e:
            st.error(f"An error occurred: {e}")
