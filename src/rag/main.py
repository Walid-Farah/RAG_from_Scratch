from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import os
from dotenv import load_dotenv
from groq import Groq
import time
from rag.document_loader import load_document


load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)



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
            "chunk": chunks[index]["text"],
            "source": chunks[index]["source"],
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
        print(f"Source : {result['source']}")
        print("Chunk :")
        print(result["chunk"])

    return results
#############


def build_context(results):
    context=""
    for result in results:
        context+=f"[Source : {result['source']}] \n"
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


# txt_text = load_document(
#     "data/cat_facts.txt"
# )

# pdf_text = load_document(
#     "data/dog.pdf"
# )


# txt_chunks = chunk_text(txt_text)

# pdf_chunks = chunk_text(pdf_text)

# chunks= txt_chunks+pdf_chunks


# print("Nombre de chunks TXT :", len(txt_chunks))

# print("Nombre de chunks PDF :", len(pdf_chunks))

# print("Nombre total de chunks :", len(chunks))

#--------- charger tout ce qu'il y a dans Data
data_folder = "data"

all_chunks = []

for file_path in os.listdir(data_folder):

    full_path = os.path.join(
        data_folder,
        file_path
    )

    # On ignore les dossiers
    if not os.path.isfile(full_path):
        continue

    # On accepte uniquement TXT et PDF
    if not file_path.lower().endswith(
        (".txt", ".pdf")
    ):
        continue

    print(f"Chargement : {file_path}")

    text = load_document(full_path)

    chunks = chunk_text(text)

    for chunk in chunks:

        all_chunks.append({
            "text": chunk,
            "source": file_path
        })


print("\n" + "=" * 60)

print(
    f"Nombre total de chunks : {len(all_chunks)}"
)


texts = [
    chunk["text"]
    for chunk in all_chunks 
]

embedding = model.encode(texts)


# question = "What is the technical term for a cat's hairball?"

# results=search(question,chunks,embedding)

questions=["What is the technical term for a cat's hairball?",
           "What is the technical term for a dog's whiskers?",
           "According to the text, what are the primary anatomical differences between cats and humans concerning bones, heart rate, and brain similarities?",
           "Who was the Soviet space dog that became the first animal to orbit the Earth aboard Sputnik 2?",
           "What was the name of the space station visited by the French cat Felicette in 1963?",
           "How many permanent adult teeth do grown dogs have compared to grown cats?"]

for question in questions:
    results=debug_search(question,all_chunks,embedding,top_k=5)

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