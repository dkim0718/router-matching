import ollama
import json
import os
import re
import pandas as pd
from tqdm import tqdm
from elasticsearch import Elasticsearch

def llm_rerank_candidates(wiki_row, candidates, model="llama3.3:latest"):
    """
    Reranks candidates using a local LLM via Ollama.
    """
    client = ollama.Client()

    # 1. Prepare the data for the prompt
    # We'll take the top 10 candidates for the LLM to look at.
    candidates_to_rank = candidates[:10]

    # Format the candidates into a JSON string for the prompt
    candidate_data = []
    for doc_id, src, bm25_score in candidates_to_rank:
        candidate_data.append({
            "es_id": doc_id,
            "firm_norm": src.get("firm_norm"),
            "prod_norm": src.get("prod_norm"),
            "fcc_norm": src.get("fcc_norm"),
            "year": src.get("year"),
            "bm25_score": bm25_score
        })
    candidates_json = json.dumps(candidate_data, indent=2)

    # 2. Construct the system and user prompts
    system_prompt = """You are an expert AI assistant specializing in electronic device compliance and product matching. Your task is to analyze a device from a wiki and identify the most likely corresponding application from a list of Federal Communications Commission (FCC) candidates. You must be precise and return your answer only in the specified JSON format."""

    user_prompt = f"""
I need you to find the best FCC application match for the following router:

**Source Device (from Wiki):**
- **Brand:** "{wiki_row.brand_norm}"
- **Device/Model:** "{wiki_row.device_norm}"
- **Year of Release:** {wiki_row.year}

**Candidate FCC Applications (Top 10):**
```json
{candidates_json}
```

**Your Task:**
Carefully review the source device and the list of candidates. The best match is usually a combination of a similar applicant/firm name to the brand and a very similar product description or FCC ID to the device/model name. The year should also be close.

Based on your analysis, identify the single best match from the candidates.

**Output:**
Respond with ONLY a single JSON object containing the `es_id` of the best match you identified. Do not include any other text, explanation, or markdown. The `es_id` must be one of the IDs from the candidates provided.

Example Format:
```json
{{
  "best_match_es_id": "CANDIDATE_ID_HERE"
}}
```
"""

    # 3. Call the Ollama API
    try:
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": 0.0},
            format="json", # Request JSON output from the model
        )
        
        response_content = response['message']['content']
        result = json.loads(response_content)
        
        best_match_id = result.get("best_match_es_id")

        # 4. Find the full candidate data for the chosen ID
        for doc_id, src, bm25_score in candidates_to_rank:
            if str(doc_id) == str(best_match_id):
                # Return the chosen candidate in the same format as the other rerankers
                return [{
                    "es_id": doc_id,
                    "score": 1.0,  # LLM gives a single choice, so score is 1
                    "llm_choice": True,
                    **src
                }]
        
        print(f"Warning: LLM chose an ID not in the candidate list: {best_match_id}")
        return []

    except ollama.ResponseError as e:
        print(f"Ollama API Error: {e.error}")
        return []
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from LLM response: {response_content}")
        return []
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return []

def normalize_text(s: str) -> str:
    """
    Cleans and standardizes text by converting to lowercase, removing special
    characters (except '@'), and collapsing whitespace.
    """
    if pd.isna(s):
        return ""
    s = str(s).lower()
    # Keep the '@' symbol for brand names like '@Road'.
    s = re.sub(r"[^\w\s@]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def extract_year(date_str: str) -> int:
    """
    Extracts the year from a date string, returning 0 if parsing fails.
    """
    if pd.isna(date_str):
        return 0
    try:
        # `errors='coerce'` will return NaT for unparseable dates
        dt = pd.to_datetime(date_str, errors="coerce")
        return dt.year if pd.notna(dt) else 0
    except (TypeError, ValueError):
        return 0

def bm25_retrieve(es_client, es_index, wiki_device_name, wiki_year=None, top_k=50):
    """
    Queries Elasticsearch for the top_k candidate applications using BM25.
    """
    if not es_client:
        print("Elasticsearch client is not available.")
        return []

    query_body = { "multi_match": { "query": wiki_device_name, "fields": ["prod_norm^2", "fcc_norm"] } }

    if pd.notna(wiki_year):
        query = {
            "bool": {
                "must": query_body,
                "filter": { "range": { "year": { "gte": int(wiki_year) - 1, "lte": int(wiki_year) + 1 } } }
            }
        }
    else:
        query = query_body

    try:
        response = es_client.search(index=es_index, query=query, size=top_k)
        return [(hit["_id"], hit["_source"], hit["_score"]) for hit in response["hits"]["hits"]]
    except Exception as e:
        print(f"An error occurred during Elasticsearch search: {e}")
        return []

if __name__ == "__main__":
    # --- Configuration ---
    ES_HOST = "https://localhost:9200"
    ES_INDEX = "fcc_apps_walkthrough"
    ES_USER = "elastic"
    ES_PASSWORD = os.environ.get("ES_PASSWORD", "changeme") # Fallback password
    CA_CERT_PATH = os.path.expanduser("~/http_ca.crt")
    
    WIKI_DATA_PATH = "/Users/dyk/Dropbox/Routers Project - GFK/Data/raw/brandmap.csv"
    APPS_DATA_PATH = os.path.expanduser("~/applications.csv")
    
    # --- Connect to Elasticsearch ---
    es_client = None
    try:
        print("Connecting to Elasticsearch...")
        es_client = Elasticsearch(
            ES_HOST,
            basic_auth=(ES_USER, ES_PASSWORD),
            ca_certs=CA_CERT_PATH,
            verify_certs=True,
        )
        if not es_client.ping():
             raise ConnectionError("Could not connect to Elasticsearch.")
        print("Successfully connected to Elasticsearch.")
    except Exception:
        print("Could not connect with SSL, trying without verification...")
        try:
            es_client = Elasticsearch(
                ES_HOST,
                basic_auth=(ES_USER, ES_PASSWORD),
                verify_certs=False,
            )
            if not es_client.ping():
                raise ConnectionError("Could not connect to Elasticsearch.")
            print("Successfully connected to Elasticsearch (without SSL verification).")
        except Exception as e:
            print(f"Failed to connect to Elasticsearch: {e}")
            es_client = None

    # --- Load and Preprocess Data ---
    try:
        print("Loading and preprocessing data...")
        wiki = pd.read_csv(WIKI_DATA_PATH).assign(
            brand_norm=lambda df: df["brand_x"].apply(normalize_text),
            device_norm=lambda df: [
                d.removeprefix(b).strip()
                for b, d in zip(
                    df["brand_x"].apply(normalize_text),
                    df["final_device"].apply(normalize_text)
                )
            ],
            year=lambda df: df["rel_year"].astype("Int64"),
        )
        print(f"Loaded {len(wiki)} records from wiki data.")
    except FileNotFoundError:
        print(f"Error: Wiki data not found at {WIKI_DATA_PATH}")
        exit()

    # --- Main Processing Loop ---
    if es_client:
        # Using a small sample for demonstration.
        # Increase sample_size or comment out to run on the full dataset.
        sample_size = 10
        wiki_sample = wiki.sample(n=min(sample_size, len(wiki)), random_state=42)
        
        results = []
        print(f"\nStarting LLM reranking for {len(wiki_sample)} wiki devices...")

        for index, wiki_row in tqdm(wiki_sample.iterrows(), total=len(wiki_sample)):
            # 1. Retrieve candidates
            candidates = bm25_retrieve(es_client, ES_INDEX, wiki_row.device_norm, wiki_row.year, top_k=50)
            if not candidates:
                continue

            # 2. Rerank with LLM
            llm_result = llm_rerank_candidates(wiki_row, candidates)

            # 3. Store result
            if llm_result:
                best_match = llm_result[0]
                results.append({
                    'wiki_brand': wiki_row.brand_norm,
                    'wiki_device': wiki_row.device_norm,
                    'wiki_year': wiki_row.year,
                    'match_es_id': best_match['es_id'],
                    'match_fcc_norm': best_match['fcc_norm'],
                    'match_prod_norm': best_match['prod_norm'],
                    'match_firm_norm': best_match['firm_norm'],
                    'match_year': best_match['year']
                })
        
        # --- Save Results ---
        if results:
            results_df = pd.DataFrame(results)
            output_path = "llm_matches.csv"
            results_df.to_csv(output_path, index=False)
            print(f"\nProcessing complete. Saved {len(results_df)} matches to {output_path}")
            print(results_df.head())
        else:
            print("\nProcessing complete. No matches were found.")
    else:
        print("\nSkipping processing because Elasticsearch client is not available.") 