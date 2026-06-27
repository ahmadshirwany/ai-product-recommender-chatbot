# AI Product Recommender Chatbot

An AI-powered shopping assistant that recommends Flipkart products using a cleaned product catalog, Gemini embeddings, and a ChromaDB vector store.

## What it does

- Cleans the raw Flipkart e-commerce dataset into a compact product catalog.
- Builds a persistent vector index for semantic product search.
- Answers product questions with Gemini using catalog context.
- Falls back to a simple catalog chat experience for direct product lookup.

## Project Structure

- `src/data_prep.py` prepares the raw CSV and writes the cleaned dataset.
- `src/vector_store.py` builds and queries the ChromaDB product index.
- `src/rag_bot.py` answers questions using retrieval-augmented generation.
- `src/basic_bot.py` provides a simpler catalog-based chat loop.
- `data/raw/` stores the source Flipkart dataset.
- `data/processed/` stores the cleaned dataset.
- `data/vector_store/chroma_db/` stores the persistent vector database.

## Requirements

- Python 3.10 or newer
- A Gemini API key

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Add your Gemini API key to a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
```

## Prepare the Data

Run the data cleaning script to generate the processed catalog:

```bash
python src/data_prep.py
```

This reads `data/raw/flipkart_com-ecommerce_sample.csv` and writes the cleaned output to `data/processed/cleaned_flipkart_products.csv`.

## Build the Vector Index

The vector store is persistent, so you only need to build it when the processed data changes.

```bash
python -c "from src.vector_store import build_index; build_index()"
```

## Run the Chatbot

To run the basic catalog chatbot:

```bash
python src/basic_bot.py
```

To run the retrieval-based assistant:

```bash
python src/rag_bot.py
```

## Example Questions

- Suggest a budget smartphone with a good camera.
- Show me a stylish watch under 2000.
- I want running shoes for daily use.

## Notes

- The project uses ChromaDB for local persistence, so the index stays on disk between runs.
- If you update the cleaned dataset, rebuild the vector index so search results stay in sync.
- The scripts are written to work from the repository root.

## Testing

The repository includes simple setup and data checks:

```bash
python test_setup.py
python test_data.py
```