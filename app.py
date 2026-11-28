
from src.pdf_loader import extract_text_from_pdf
from src.text_splitter import split_text_into_chunks
from src.embeddings import generate_embeddings
from src.rag_pipeline import answer_question


pdf_path = "documents/sample.pdf"

# Step 1: Extract text
text = extract_text_from_pdf(pdf_path)

print("PDF text extracted successfully!")

# Step 2: Split into chunks
chunks = split_text_into_chunks(
    text,
    chunk_size=500,
    overlap=50
)

print(f"Total chunks: {len(chunks)}")

# Step 3: Generate embeddings
embeddings = generate_embeddings(chunks)

print("Embeddings generated successfully!")

# Step 4: Check embedding dimensions
print("Embedding shape:", embeddings.shape)

# Display first embedding
print("First embedding:")
print(embeddings[0])

from src.pdf_loader import extract_text_from_pdf
from src.text_splitter import split_text_into_chunks
from src.embeddings import generate_embeddings
from src.vector_store import (
    create_vector_store,
    search_similar_chunks
)


pdf_path = "documents/sample.pdf"

# Step 1: Extract text
text = extract_text_from_pdf(pdf_path)

print("PDF text extracted successfully!")

# Step 2: Create chunks
chunks = split_text_into_chunks(
    text,
    chunk_size=500,
    overlap=50
)

print(f"Total chunks: {len(chunks)}")

# Step 3: Generate embeddings
embeddings = generate_embeddings(chunks)

print("Embeddings generated successfully!")

# Step 4: Store embeddings in FAISS
index = create_vector_store(embeddings)

print("FAISS vector store created!")


print("\nPDF RAG Chatbot is ready!")

while True:
    question = input("\nAsk a question about your PDF (type 'exit' to stop): ")

    if question.lower().strip() == "exit":
        print("Chatbot closed.")
        break

    if not question.strip():
        print("Please enter a question.")
        continue

    answer = answer_question(
        index=index,
        chunks=chunks,
        question=question
    )

    print("\nAnswer:")
    print(answer)


# Step 5: Ask a test question
question = input("\nAsk a question about your PDF: ")

# Convert question into embedding
query_embedding = generate_embeddings([question])

# Retrieve relevant chunks
results = search_similar_chunks(
    index,
    query_embedding,
    chunks,
    top_k=3
)

# Display results
print("\nRelevant information from your PDF:")

for i, result in enumerate(results, start=1):

    print(f"\nResult {i}")
    print(f"Similarity score: {result['score']:.4f}")
    print(result["chunk"])
