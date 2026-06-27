from google import genai
from google.genai import types
from config import GEMINI_API_KEY, CHAT_MODEL, PROCESSED_DATA
from vector_store import search

client = genai.Client(api_key=GEMINI_API_KEY)

SYSTEM_PROMPT = """You are a helpful shopping assistant.
Use the following product catalog and the conversation history so far to answer user questions about products.
Resolve referencese like "it" or "that product" to the most relevant product in the catalog.
If a product is not in the catalog, say you don't carry it. Never make up an answer. Be concise and helpful in your responses."""

class ChatSession:
    def __init__(self, k=5):
        self.conversation_history = []
        self.k = k
    def ask(self, question):
        docs,_ = search(question, top_k=self.k)
        context = "\n\n--\n\n".join(docs)
        turn = f"Retrieved product information:\n{context}\n\nQuestion: {question}"
        self.conversation_history.append(types.Content(role = "user", parts = [types.Part(text=turn)]))
        response = client.models.generate_content(
            model=CHAT_MODEL,
            contents=self.conversation_history,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.3,
            ),
        )
        self.conversation_history.append(types.Content(role = "model", parts = [types.Part(text=response.text)]))
        return response.text
if __name__ == "__main__":
    s = ChatSession()
    print(s.ask("Looking for a budget smartphone with good camera quality."))
    print(s.ask("What is the price of that product?"))