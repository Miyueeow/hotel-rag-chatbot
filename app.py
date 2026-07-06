"""
app.py
------
Streamlit front-end for the Hotel H2O RAG chatbot.

Run with:
    streamlit run app.py

This wraps the same retrieval + generation pipeline from chatbot.py
in a proper browser-based chat UI, so it's demo-ready for a portfolio.
"""

import streamlit as st
from retriever import load_knowledge_base, retrieve
from llm_client import ask_llm
from chatbot import BUSINESS_NAME, build_system_prompt

st.set_page_config(page_title=f"{BUSINESS_NAME} Support Bot", page_icon="🏨")

# --- Load knowledge base once, cache across reruns ---
@st.cache_resource
def get_knowledge_base_loaded():
    load_knowledge_base()
    return True

get_knowledge_base_loaded()

# --- Sidebar: about this project ---
with st.sidebar:
    st.header("About this project")
    st.markdown(
        f"""
        This is a **RAG (Retrieval-Augmented Generation)** chatbot built as a
        portfolio project.

        **How it works:**
        1. Your question is compared against a knowledge base using local,
           free embeddings (`sentence-transformers`)
        2. The most relevant policy snippets are retrieved
        3. An LLM generates an answer using *only* that retrieved context

        **Knowledge base:** {BUSINESS_NAME}'s real, publicly available
        policies (booking, cancellation, amenities, etc.), used here for
        demonstration purposes only. This is not an official
        {BUSINESS_NAME} product.

        **Try asking:**
        - "What's your cancellation policy?"
        - "Do you have a restaurant?"
        - "Can I bring my dog?" *(tests the fallback for out-of-scope questions)*
        """
    )
    show_retrieved = st.checkbox("Show retrieved context (debug view)", value=False)

st.title(f"🏨 {BUSINESS_NAME} Support Bot")
st.caption("Ask a question about booking, policies, or amenities.")

# --- Chat history ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("retrieved") and show_retrieved:
            with st.expander("Retrieved context"):
                for chunk in message["retrieved"]:
                    st.markdown(f"**[{chunk['score']}] {chunk['id']}**: {chunk['content']}")

# --- Chat input ---
user_input = st.chat_input("Ask a question...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            retrieved = retrieve(user_input, top_k=3)
            system_prompt = build_system_prompt(retrieved)
            answer = ask_llm(system_prompt=system_prompt, user_message=user_input)
            st.markdown(answer)

            if show_retrieved:
                with st.expander("Retrieved context"):
                    for chunk in retrieved:
                        st.markdown(f"**[{chunk['score']}] {chunk['id']}**: {chunk['content']}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "retrieved": retrieved,
    })
