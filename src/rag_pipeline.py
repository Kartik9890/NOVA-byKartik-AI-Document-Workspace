
from src.embeddings import generate_embeddings
from src.vector_store import search_similar_chunks
from src.llm import generate_answer


def answer_question(index, chunks, question, top_k=3):
    # 1. Convert the user's question into an embedding
    query_embedding = generate_embeddings([question])

    # 2. Retrieve the most relevant PDF chunks
    retrieved_chunks = search_similar_chunks(
        index=index,
        query_embedding=query_embedding,
        chunks=chunks,
        top_k=top_k
    )

    # 3. Prepare context from the retrieved chunks
    context = "\n\n".join(
        result["chunk"]
        for result in retrieved_chunks
    )

    # 4. Create a grounded prompt
    prompt = f"""
You are a helpful assistant answering questions about a PDF.

Use ONLY the information provided in the context.
If the answer is not available in the context,
say: "I couldn't find this information in the PDF."

Context:
{context}

Question:
{question}

Answer:
"""

    # 5. Generate the answer using Ollama
    answer = generate_answer(prompt)

    return answer
