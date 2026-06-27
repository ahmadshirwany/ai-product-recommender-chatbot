from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_FILE = BASE_DIR / "data" / "raw" / "flipkart_com-ecommerce_sample.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_FILE = PROCESSED_DIR / "cleaned_flipkart_products.csv"
OUTPUT_ROW_LIMIT = 5000


# Convert the raw Flipkart flag column into a real boolean value when possible.
def parse_bool(value: object) -> object:
	if pd.isna(value):
		return pd.NA

	text = str(value).strip().lower()
	if text in {"true", "t", "1", "yes", "y"}:
		return True
	if text in {"false", "f", "0", "no", "n"}:
		return False
	return pd.NA


# Extract the top-level category from the stored category tree string.
def first_category(value: object) -> object:
	if pd.isna(value):
		return pd.NA

	text = str(value).strip()
	if not text:
		return pd.NA

	try:
		categories = ast.literal_eval(text)
		if isinstance(categories, list) and categories:
			first = str(categories[0])
			return first.split(" >> ")[0].strip()
	except (ValueError, SyntaxError):
		pass

	return text.split(" >> ")[0].strip()


# Normalize text by trimming extra whitespace and turning empty strings into missing values.
def clean_text(value: object) -> object:
	if pd.isna(value):
		return pd.NA

	text = " ".join(str(value).split())
	return text if text else pd.NA


# Read the raw dataset, clean the useful columns, and return the prepared dataframe.
def clean_products() -> pd.DataFrame:
	if not RAW_DATA_FILE.exists():
		raise FileNotFoundError(f"Raw data file not found: {RAW_DATA_FILE}")

	# Load the CSV and standardize column names.
	df = pd.read_csv(RAW_DATA_FILE, low_memory=False)
	df.columns = [column.strip() for column in df.columns]

	# Convert price and rating fields to numeric values so they can be analyzed later.
	numeric_columns = ["retail_price", "discounted_price"]
	for column in numeric_columns:
		if column in df.columns:
			df[column] = pd.to_numeric(df[column], errors="coerce")

	rating_columns = ["product_rating", "overall_rating"]
	for column in rating_columns:
		if column in df.columns:
			df[column] = pd.to_numeric(df[column], errors="coerce")

	# Clean the main text fields so they are easier to search and reuse.
	text_columns = [
		"product_name",
		"product_url",
		"pid",
		"brand",
		"description",
		"product_category_tree",
		"crawl_timestamp",
	]
	for column in text_columns:
		if column in df.columns:
			df[column] = df[column].map(clean_text)

	if "is_FK_Advantage_product" in df.columns:
		df["is_FK_Advantage_product"] = df["is_FK_Advantage_product"].map(parse_bool)

	# Add a simpler category column for quick grouping and analysis.
	if "product_category_tree" in df.columns:
		df["main_category"] = df["product_category_tree"].map(first_category)

	if "description" in df.columns:
		df["description"] = df["description"].map(clean_text)

	# Keep a reasonable default for missing brand values.
	if "brand" in df.columns:
		df["brand"] = df["brand"].fillna("Unknown")

	# Remove rows that do not have a usable product name.
	if "product_name" in df.columns:
		df = df[df["product_name"].notna()]

	# Keep rows with at least one price value present.
	if "discounted_price" in df.columns and "retail_price" in df.columns:
		df = df[(df["discounted_price"].notna()) | (df["retail_price"].notna())]

	# Drop duplicate records using the most reliable identifiers available.
	dedupe_columns = [column for column in ["uniq_id", "pid", "product_url"] if column in df.columns]
	if dedupe_columns:
		df = df.drop_duplicates(subset=dedupe_columns, keep="first")

	# Return only the cleaned columns that are most useful for downstream work.
	preferred_columns = [
		"uniq_id",
		"pid",
		"product_name",
		"brand",
		"main_category",
		"product_category_tree",
		"retail_price",
		"discounted_price",
		"product_rating",
		"overall_rating",
		"is_FK_Advantage_product",
		"description",
		"product_url",
		"image",
		"product_specifications",
		"crawl_timestamp",
	]
	selected_columns = [column for column in preferred_columns if column in df.columns]
	df = df[selected_columns]

	return df.reset_index(drop=True)


# Save the cleaned data to the processed folder.
def main() -> None:
	cleaned_df = clean_products()
	# Keep only the first N rows in the final saved dataset.
	cleaned_df = cleaned_df.head(OUTPUT_ROW_LIMIT).copy()
	PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
	cleaned_df.to_csv(OUTPUT_FILE, index=False)
	print(f"Saved cleaned data to {OUTPUT_FILE}")
	print(f"Rows: {len(cleaned_df):,}")


if __name__ == "__main__":
	main()
