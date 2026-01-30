from llm.local_llm import generate

def critique(result: str):
    prompt = f"""
You are an AI critic.

Evaluate the following output:
{result}

Identify flaws or improvements concisely.
"""

    return generate(prompt)
