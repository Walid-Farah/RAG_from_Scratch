from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


model = SentenceTransformer("all-MiniLM-L6-v2")


texts = [
    "Le contrat dure 24 mois.",
    "La durée du contrat est de deux ans.",
    "Le produit est disponible en rouge."
]


embeddings = model.encode(texts)


# similarity=cosine_similarity(embeddings)

# print(similarity)

# for text, embedding in zip(texts, embeddings):
#     print("\nTEXT :", text)
#     print("VECTOR :", embedding)
#     print("DIMENSION :", len(embedding))