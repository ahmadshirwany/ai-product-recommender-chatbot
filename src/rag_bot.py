from google import genai
from google.genai import types
from config import GEMINI_API_KEY, CHAT_MODEL, PROCESSED_DATA
from vector_store import search

client = genai.Client(api_key=GEMINI_API_KEY)

SYSTEM_PROMPT = """You are a helpful shopping assistant.
Use the following product catalog to answer user questions about products.
If a product is not in the catalog, say you don't carry it
instead of making up an answer. Be concise and helpful in your responses.
Cite the product name, category, and price in your answers when relevant."""


def answer(question, k=5):
    docs, metas = search(question, top_k=k)
    context = "\n\n--\n\n".join(docs)
    prompt = f""" Retrived product information:\n{context}\n\nQuestion: {question}\nAnswer:"""
    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.3,
        ),
    )
    return response.text
if __name__ == "__main__":
    print(answer("Looking for a budget smartphone with good camera quality."))