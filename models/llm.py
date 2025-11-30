import os
from openai import OpenAI

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OPENAI_API_KEY is not set in environment variables!")

client = OpenAI(api_key=api_key)

def ask_llm(prompt: str, max_tokens=300, temperature=0.0, model="gpt-4.1-mini"):
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature
        )
        return response.choices[0].message["content"]
    except Exception as e:
        import traceback
        print("\n===== LLM FULL ERROR =====")
        traceback.print_exc()
        print("==========================\n")
        return f"[LLM ERROR] {e}"

