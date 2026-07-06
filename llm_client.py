"""
llm_client.py
--------------
A tiny provider-agnostic wrapper so you can develop and test for FREE on Groq,
then flip a single setting to use Claude or OpenAI for your final demo/recording.

Usage:
    from llm_client import ask_llm

    reply = ask_llm(
        system_prompt="You are a helpful customer service agent for Acme Co.",
        user_message="Do you offer refunds?",
    )
    print(reply)

Switch providers by changing PROVIDER below (or setting the LLM_PROVIDER env var).
No other code in your project needs to change.
"""

import os

# ---- CONFIG: change this one line to switch providers ----
# Options: "groq" (free, unlimited testing) | "claude" | "openai"
PROVIDER = os.environ.get("LLM_PROVIDER", "groq")

# Model choices per provider (adjust as needed)
MODELS = {
    "groq": "llama-3.3-70b-versatile",
    "claude": "claude-sonnet-4-6",
    "openai": "gpt-4o-mini",
}


def ask_llm(system_prompt: str, user_message: str, max_tokens: int = 500) -> str:
    """
    Sends a single-turn prompt to whichever provider is configured
    and returns the plain text reply.
    """
    if PROVIDER == "groq":
        return _ask_groq(system_prompt, user_message, max_tokens)
    elif PROVIDER == "claude":
        return _ask_claude(system_prompt, user_message, max_tokens)
    elif PROVIDER == "openai":
        return _ask_openai(system_prompt, user_message, max_tokens)
    else:
        raise ValueError(f"Unknown provider: {PROVIDER}")


def _ask_groq(system_prompt, user_message, max_tokens):
    from groq import Groq  # pip install groq

    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    response = client.chat.completions.create(
        model=MODELS["groq"],
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content


def _ask_claude(system_prompt, user_message, max_tokens):
    import anthropic  # pip install anthropic

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    response = client.messages.create(
        model=MODELS["claude"],
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_message}],
    )
    return response.content[0].text


def _ask_openai(system_prompt, user_message, max_tokens):
    from openai import OpenAI  # pip install openai

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.chat.completions.create(
        model=MODELS["openai"],
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    # Quick manual test
    reply = ask_llm(
        system_prompt="You are a concise, friendly customer service assistant.",
        user_message="What are your business hours?",
    )
    print(f"[{PROVIDER}] {reply}")
