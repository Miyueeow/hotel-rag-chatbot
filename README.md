# Hotel Support RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers customer support
questions using a real hotel's public policies — built with a free-first
development workflow (local embeddings + free-tier LLM inference), with an
easy swap to production-grade LLM providers (Claude / OpenAI) for final use.

**Case study business:** Hotel H2O (Manila Ocean Park). Knowledge base built
from Hotel H2O's publicly available booking, cancellation, and amenity
policies as of mid-2026. This is an independent portfolio project and is not
affiliated with or an official product of Hotel H2O.

## Why this project

Built to demonstrate core AI automation skills relevant to real-world
business use cases:
- Retrieval-Augmented Generation (RAG) architecture
- Prompt engineering for consistent, guardrailed outputs
- Provider-agnostic LLM integration (swap providers with one line)
- Free-tier-first development workflow to minimize cost during iteration

## Architecture

```
User question
     │
     ▼
[retriever.py] → local embeddings (sentence-transformers)
     │             finds top-matching knowledge base entries
     ▼
[chatbot.py] → builds a system prompt with retrieved context
     │           + guardrails against hallucination
     ▼
[llm_client.py] → sends prompt to LLM (Groq / Claude / OpenAI)
     │
     ▼
Answer displayed in Streamlit chat UI (app.py)
```

## Tech stack

- **Retrieval:** `sentence-transformers` (local, free, no API calls)
- **LLM generation:** Groq (free tier, used for development) with a
  one-line swap to Claude or OpenAI for production-quality output
- **Front-end:** Streamlit
- **Knowledge base:** JSON file of paraphrased real hotel policies

## Setup

```bash
pip install -r requirements.txt
```

Set your Groq API key (free, no credit card required at console.groq.com):

```bash
# macOS/Linux
export GROQ_API_KEY="your-key-here"

# Windows PowerShell
$env:GROQ_API_KEY="your-key-here"
```

## Run it

Terminal version:
```bash
python chatbot.py
```

Web UI version:
```bash
streamlit run app.py
```

## Switching to Claude or OpenAI

No code changes needed. Set:

```bash
export LLM_PROVIDER="claude"
export ANTHROPIC_API_KEY="your-key-here"
```

or

```bash
export LLM_PROVIDER="openai"
export OPENAI_API_KEY="your-key-here"
```

## Project structure

```
├── app.py              # Streamlit web UI
├── chatbot.py           # RAG pipeline + system prompt logic
├── retriever.py          # Local embedding-based retrieval
├── llm_client.py         # Provider-agnostic LLM wrapper (Groq/Claude/OpenAI)
├── knowledge_base.json   # Hotel H2O policy data (paraphrased, public sources)
└── requirements.txt
```

## Key design decisions

- **Guardrails:** the system prompt explicitly instructs the model to say
  "I'm not sure" rather than fabricate an answer when the knowledge base
  doesn't cover a question — critical for production customer-facing bots.
- **Free-first development:** retrieval and initial LLM testing run entirely
  on free infrastructure (local embeddings + Groq's free tier), with paid
  providers reserved for final validation/demo only.
- **Swappable LLM backend:** a single abstraction (`ask_llm()`) means the
  same prompts and logic work across Groq, Claude, and OpenAI without
  rewriting application code.
