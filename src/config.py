import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
CHAT_MODEL = "gemini-2.5-pro"
EMBEDDING_MODEL = "gemini-embedding-001"

# Paths are resolved relative to the project root so scripts work
# regardless of the current working directory when invoked.
BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = str(BASE_DIR / "data" / "raw" / "flipkart_com-ecommerce_sample.csv")
PROCESSED_DATA = str(BASE_DIR / "data" / "processed" / "cleaned_flipkart_products.csv")
CHROMA_DB_DIR = str(BASE_DIR / "data" / "vector_store" / "chroma_db")
COLLECTION_NAME = "products"