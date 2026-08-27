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

from rag.document_loader import load_document

print(load_document("data/dog.pdf"))