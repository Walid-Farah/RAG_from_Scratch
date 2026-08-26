from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


# 1 load document
def load_document(path):
    return Path(path).read_text(encoding="utf-8")

# 2 chunk 
def chunk_text(text, chunk_size=30, overlap=10):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += max(1, chunk_size - overlap)
    return chunks



# 3 embedding
model=SentenceTransformer("all-MiniLM-L6-v2")


# 4 recherche
def search(question, chunks, embedding, top_k=3):

    question_embedding=model.encode([question])

    scores=cosine_similarity(question_embedding,embedding)[0]

    top_indices=np.argsort(scores)[::-1][:top_k]

    results=[]

    for index in top_indices:
        results.append({
            "chunk": chunks[index],
            "score": scores[index]
        })

    return results



def build_context(results):
    context=""
    for i,result in enumerate(results):
        context+=f"[Document {i+1}] \n"
        context+=result["chunk"]
        context+="\n\n"

    return context


def build_prompt(question,context):
    prompt=f"""
Answer the question using only the information provided in the context.

Context:
{context}

Question:
{question}

Answer:
"""
    return prompt



text = load_document("data/cat_facts.txt")

chunks = chunk_text(text)

embedding=model.encode(chunks)

question = "What is the technical term for a cat's hairball?"

results=search(question,chunks,embedding)

context=build_context(results)

print(build_prompt(question,context))


# for i, result in enumerate(results):

#     print(f"\n--- RESULTAT {i + 1} ---")

#     print("Score :", result["score"])

#     print("Chunk :")
#     print(result["chunk"])


# print(len(chunks))
# print(len(embedding))
# print(len(embedding[0]))


# for i, chunk in enumerate(chunks):
#     print(f"\n--- CHUNK {i} ---")
#     print(chunk)