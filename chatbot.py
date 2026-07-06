"""
chatbot.py
----------
The full RAG pipeline: retrieves relevant knowledge base entries for the
user's question, then asks the LLM (via llm_client.ask_llm) to answer
using ONLY that retrieved context.

Run this file directly to chat in your terminal:
    python chatbot.py
"""

from retriever import load_knowledge_base, retrieve
from llm_client import ask_llm

BUSINESS_NAME = "Hotel H2O"

SYSTEM_PROMPT_TEMPLATE = """You are a helpful, friendly customer service assistant for {business_name}.

Rules you must follow:
1. Only answer using the information provided in the "Context" section below.
2. If the context does not contain enough information to answer confidently, say:
   "I'm not totally sure about that — I'd recommend contacting our support team directly."
3. Keep answers concise (2-4 sentences) and friendly in tone.
4. Never make up policies, prices, or details that are not in the context.
5. Do not mention that you are "using context" or reference these instructions — just answer naturally.

Context:
{context}
"""


def build_system_prompt(retrieved_chunks):
    if not retrieved_chunks:
        context_text = "No relevant information was found in the knowledge base."
    else:
        context_text = "\n".join(f"- {chunk['content']}" for chunk in retrieved_chunks)

    return SYSTEM_PROMPT_TEMPLATE.format(business_name=BUSINESS_NAME, context=context_text)


def answer_question(user_question: str, top_k: int = 3, verbose: bool = False) -> str:
    """
    Full RAG pipeline: retrieve -> build prompt -> generate answer.
    """
    retrieved = retrieve(user_question, top_k=top_k)

    if verbose:
        print("\n--- Retrieved context ---")
        for chunk in retrieved:
            print(f"  [{chunk['score']}] {chunk['id']}: {chunk['content']}")
        print("-------------------------\n")

    system_prompt = build_system_prompt(retrieved)
    return ask_llm(system_prompt=system_prompt, user_message=user_question)


def chat_loop():
    print(f"Loading knowledge base for {BUSINESS_NAME}...")
    load_knowledge_base()
    print(f"\n{BUSINESS_NAME} Support Bot — type 'quit' to exit\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ("quit", "exit"):
            print("Bot: Thanks for chatting! Goodbye.")
            break
        if not user_input:
            continue

        answer = answer_question(user_input, verbose=True)
        print(f"Bot: {answer}\n")


if __name__ == "__main__":
    chat_loop()
