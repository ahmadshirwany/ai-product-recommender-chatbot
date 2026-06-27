import pandas as pd
from google import genai
from google.genai import types

# Import config in a way that works when running from the `src/` folder
# or when the package is imported as `src.basic_bot`.
try:
    from src.config import GEMINI_API_KEY, CHAT_MODEL, PROCESSED_DATA
except Exception:
    from config import GEMINI_API_KEY, CHAT_MODEL, PROCESSED_DATA

client = genai.Client(api_key=GEMINI_API_KEY)

def load_catalog_text(limit=200):
    df = pd.read_csv(PROCESSED_DATA)
    return "\n".join(df['product_name'].dropna().head(limit).tolist())

SYSTEM_PROMPT = """You are a helpful shopping assistant. 
Use the following product catalog to answer user questions about products.
If a product is not in the catalog, say you don't carry it 
instead of making up an answer. Be concise and helpful in your responses.
Catalog:
{catalog}
"""
def build_chat():
    catalog_text = load_catalog_text()
    system_message = SYSTEM_PROMPT.format(catalog=catalog_text)
    # Use the correct config class name from the GenAI types module.
    chat = client.chats.create(
        model=CHAT_MODEL,
        config=types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT.format(catalog=catalog_text),
        temperature=0.3,
        ),
    )
    return chat

def main():
    chat = build_chat()
    print("Chatbot is ready! Type 'exit' or 'quit' to end the chat.")
    while True:
        user_input = input("User: ")
        if user_input.lower() in {"exit", "quit"}:
            print("Exiting chat.")
            break
        response = chat.send_message(user_input)
        print(f"Assistant: {response.text}")
if __name__ == "__main__":
    main()