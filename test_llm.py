
from src.llm import generate_answer

prompt = """
You are a helpful AI assistant.
Explain what Retrieval-Augmented Generation (RAG) means
in three simple sentences.
"""

answer = generate_answer(prompt)

print("\nAI Response:")
print(answer)
