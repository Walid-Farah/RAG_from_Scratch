from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import os
from dotenv import load_dotenv
from groq import Groq
import time

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


# 1 load document
def load_document(path):
    return Path(path).read_text(encoding="utf-8")

# 2 chunk 
def chunk_text(text, chunk_size=60, overlap=30):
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
def search(question, chunks, embedding, top_k=3,score_threshold=0.4):

    question_embedding=model.encode([question])

    scores=cosine_similarity(question_embedding,embedding)[0]

    top_indices=np.argsort(scores)[::-1]

    results=[]

    for index in top_indices:
        if scores[index]<score_threshold:
            break

        results.append({
            "chunk": chunks[index],
            "score": scores[index]
        })

        if len(results)==top_k:
            break

    return results

########
def debug_search(question, chunks, embedding, top_k=3,score_threshold=0.4):

    results = search(
        question,
        chunks,
        embedding,
        top_k,
        score_threshold
    )

    print("\n" + "=" * 60)
    print("QUESTION")
    print(question)

    print("\n" + "=" * 60)
    print("RESULTATS")

    for i, result in enumerate(results):

        print(f"\n--- RESULTAT {i + 1} ---")
        print(f"Score : {result['score']:.4f}")
        print("Chunk :")
        print(result["chunk"])

    return results
#############


def build_context(results):
    context=""
    for i,result in enumerate(results):
        context+=f"[Document {i+1}] \n"
        context+=result["chunk"]
        context+="\n\n"

    return context

# Answer the question using only the information provided in the context.
def build_prompt(question,context):
    prompt=f"""
If the question contains an incorrect statement or something that cannot be found in the context, correct it based on what the context actually says, rather than simply answering, "I don’t know."

Context:
{context}

Question:
{question}

Answer:
"""
    return prompt



def generate_answer(prompt):
    chat_completion = client.chat.completions.create(
    messages=[
        {
            "role": "user",
            "content": prompt,
        }
    ],
    model="openai/gpt-oss-120b",
)
    return chat_completion.choices[0].message.content


text = load_document("data/cat_facts.txt")

chunks = chunk_text(text)

embedding=model.encode(chunks)

# question = "What is the technical term for a cat's hairball?"

# results=search(question,chunks,embedding)

questions=["What is the technical term for a cat's hairball?",
           "According to the text, what are the primary anatomical differences between cats and humans concerning bones, heart rate, and brain similarities?",
           "What was the name of the space station visited by the French cat Felicette in 1963?"]

for question in questions:
    results=debug_search(question,chunks,embedding,top_k=5)

    context=build_context(results)

    prompt=build_prompt(question,context)

    answer=generate_answer(prompt)

    print("\n\n")

    print(f"reponse du llm: {answer}")

    time.sleep(6)

# with open("src/rag/reponse_llm/reponse.txt", "w", encoding="utf-8") as f:
#     f.write(answer) 


# print(build_prompt(question,context))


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