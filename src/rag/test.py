# from pathlib import Path

# text=Path("data/cat_facts.txt").read_text(encoding='utf-8')

# print(text.split())

# import os
# from dotenv import load_dotenv
# from groq import Groq

# load_dotenv()

# client = Groq(
#     api_key=os.getenv("GROQ_API_KEY"),
# )

# chat_completion = client.chat.completions.create(
#     messages=[
#         {
#             "role": "user",
#             "content": "Explain the importance of fast language models",
#         }
#     ],
#     model="openai/gpt-oss-120b",
# )

# print(chat_completion.choices[0].message.content)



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


from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import os
from dotenv import load_dotenv
from groq import Groq
import time
from rag.document_loader import load_document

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

print(texts)