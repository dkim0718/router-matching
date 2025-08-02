"""
Router Matching Utility Functions

This module contains all the helper functions needed for the router matching pipeline.
Extracted from the walkthrough notebook for better organization and reusability.
"""

import os
import re
import json
import pandas as pd
import numpy as np
import hashlib
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Set
from getpass import getpass

# Optional imports - will be imported when needed
try:
    from sentence_transformers import SentenceTransformer
    from rapidfuzz import fuzz
    from elasticsearch import Elasticsearch, helpers
    import faiss
    HAS_DEPENDENCIES = True
except ImportError as e:
    print(f"Some dependencies not available: {e}")
    HAS_DEPENDENCIES = False


# =============================================================================
# DATA PREPROCESSING FUNCTIONS
# =============================================================================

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
        dt = pd.to_datetime(date_str, errors="coerce")
        return dt.year if pd.notna(dt) else 0
    except (TypeError, ValueError):
        return 0


def load_and_preprocess_data(wiki_path: str, fcc_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load and preprocess both the wiki and FCC datasets.
    
    Args:
        wiki_path: Path to the brandmap.csv file
        fcc_path: Path to the applications.csv file
        
    Returns:
        Tuple of (wiki_df, fcc_df) preprocessed and ready for matching
    """
    print("Loading and preprocessing wiki data...")
    wiki = pd.read_csv(wiki_path).assign(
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
    
    print("Loading and preprocessing FCC data...")
    fcc = pd.read_csv(fcc_path, low_memory=False).assign(
        firm_norm=lambda df: df["Applicant Firm"].apply(normalize_text),
        fcc_norm=lambda df: df["Alphanumeric FCC ID:"].str.lower().fillna(""),
        prod_norm=lambda df: df["Product Description"].apply(normalize_text),
        year=lambda df: df["Date"].apply(extract_year).astype("Int64"),
        agent_firm_norm=lambda df: df["agent_firm"].apply(normalize_text),
        testfirm_norm=lambda df: df["testfirm_Firm Name:"].apply(normalize_text),
    )
    
    print(f"Loaded {len(wiki)} wiki entries and {len(fcc)} FCC applications")
    return wiki, fcc


# =============================================================================
# SIMPLE EMBEDDING CACHE
# =============================================================================

class SimpleEmbeddingCache:
    """Simple in-memory embedding cache with optional persistence."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", cache_file: str = "embeddings.pkl", verbose: bool = False):
        self.model_name = model_name
        self.cache_file = cache_file
        self.verbose = verbose
        self._cache = {}
        self._model = None
        
        # Try to load existing cache
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    self._cache = pickle.load(f)
                if self.verbose:
                    print(f"Loaded {len(self._cache)} cached embeddings")
            except:
                if self.verbose:
                    print("Failed to load cache, starting fresh")
    
    @property
    def model(self):
        """Lazy load the sentence transformer model."""
        if self._model is None:
            if not HAS_DEPENDENCIES:
                raise ImportError("sentence-transformers not available")
            self._model = SentenceTransformer(self.model_name)
        return self._model
    
    def get_embeddings(self, texts: List[str]) -> List[np.ndarray]:
        """Get embeddings for a list of texts with caching."""
        if not texts:
            return []
        
        results = []
        texts_to_compute = []
        indices_to_compute = []
        
        for i, text in enumerate(texts):
            if not text or not text.strip():
                results.append(np.zeros(384))  # Default dimension
                continue
                
            text_hash = hashlib.md5(text.encode()).hexdigest()
            if text_hash in self._cache:
                results.append(self._cache[text_hash])
            else:
                texts_to_compute.append(text)
                indices_to_compute.append(i)
                results.append(None)  # Placeholder
        
        # Compute missing embeddings
        if texts_to_compute:
            if self.verbose:
                print(f"Computing {len(texts_to_compute)} new embeddings...")
            new_embeddings = self.model.encode(
                texts_to_compute, 
                convert_to_numpy=True, 
                normalize_embeddings=True
            )
            
            # Store in cache and results
            for idx, embedding in zip(indices_to_compute, new_embeddings):
                text = texts[idx]
                text_hash = hashlib.md5(text.encode()).hexdigest()
                self._cache[text_hash] = embedding
                results[idx] = embedding
            
            # Save cache if we computed many embeddings
            if len(texts_to_compute) >= 10:
                self.save_cache()
        
        return results
    
    def save_cache(self):
        """Save cache to disk."""
        try:
            with open(self.cache_file, 'wb') as f:
                pickle.dump(self._cache, f)
            if self.verbose:
                print(f"Saved {len(self._cache)} embeddings to cache")
        except Exception as e:
            if self.verbose:
                print(f"Failed to save cache: {e}")


# =============================================================================
# ELASTICSEARCH FUNCTIONS
# =============================================================================

def setup_elasticsearch_client(es_host: str, es_user: str, es_password: str, 
                              ca_cert_path: str = None) -> Elasticsearch:
    """Set up Elasticsearch client with authentication."""
    if not HAS_DEPENDENCIES:
        raise ImportError("elasticsearch not available")
    
    print(f"Attempting to connect to Elasticsearch at {es_host}")
    print(f"Using user: {es_user}")
    print(f"CA cert path: {ca_cert_path}")
    
    # Check CA certificate path
    cert_path_expanded = None
    if ca_cert_path:
        cert_path_expanded = os.path.expanduser(ca_cert_path)
        if os.path.exists(cert_path_expanded):
            print(f"✓ Found CA certificate at: {cert_path_expanded}")
        else:
            print(f"⚠ CA certificate not found at: {cert_path_expanded}")
            print("  Will attempt connection without SSL verification")
    
    # Try connection with SSL verification first
    if cert_path_expanded and os.path.exists(cert_path_expanded):
        print("Attempting connection with SSL verification...")
        try:
            es = Elasticsearch(
                es_host,
                basic_auth=(es_user, es_password),
                ca_certs=cert_path_expanded,
                verify_certs=True
            )
            print("SSL client created, testing connection...")
            if es.ping():
                print("✓ Successfully connected to Elasticsearch with SSL verification")
                return es
            else:
                print("✗ SSL client created but ping failed")
        except Exception as e:
            print(f"✗ SSL connection failed: {type(e).__name__}: {e}")
    
    # Try connection without SSL verification
    print("Attempting connection without SSL verification...")
    try:
        es = Elasticsearch(
            es_host,
            basic_auth=(es_user, es_password),
            verify_certs=False
        )
        print("Non-SSL client created, testing connection...")
        if es.ping():
            print("✓ Successfully connected to Elasticsearch without SSL verification")
            return es
        else:
            print("✗ Non-SSL client created but ping failed")
    except Exception as e:
        print(f"✗ Non-SSL connection failed: {type(e).__name__}: {e}")
    
    # Try without authentication as last resort
    print("Attempting connection without authentication...")
    try:
        es = Elasticsearch(es_host, verify_certs=False)
        print("No-auth client created, testing connection...")
        if es.ping():
            print("✓ Successfully connected to Elasticsearch without authentication")
            print("⚠ Warning: Connected without authentication - this may not be secure")
            return es
        else:
            print("✗ No-auth client created but ping failed")
    except Exception as e:
        print(f"✗ No-auth connection failed: {type(e).__name__}: {e}")
    
    print("✗ All connection attempts failed")
    print("Troubleshooting tips:")
    print("  1. Check if Elasticsearch is running and accessible")
    print("  2. Verify the host URL (https vs http)")
    print("  3. Check username and password")
    print("  4. Verify SSL certificate path if using HTTPS")
    
    return None


def create_and_index_fcc_data(es_client: Elasticsearch, apps_df: pd.DataFrame, 
                             index_name: str = "fcc_apps_clean") -> bool:
    """Create Elasticsearch index and bulk-index FCC data."""
    if not es_client:
        return False
    
    # Delete existing index
    if es_client.indices.exists(index=index_name):
        print(f"Deleting existing index: {index_name}")
        es_client.indices.delete(index=index_name)
    
    # Create new index with mappings
    print(f"Creating new index: {index_name}")
    es_client.indices.create(
        index=index_name,
        body={
            "settings": {
                "index": {"max_ngram_diff": 10},
                "analysis": {
                    "analyzer": {
                        "ngram_analyzer": {"tokenizer": "ngram_tokenizer", "filter": ["lowercase"]}
                    },
                    "tokenizer": {
                        "ngram_tokenizer": {"type": "ngram", "min_gram": 3, "max_gram": 10, "token_chars": ["letter", "digit"]}
                    }
                }
            },
            "mappings": {
                "properties": {
                    "firm_norm": {"type": "text", "analyzer": "standard"},
                    "fcc_norm": {"type": "text", "analyzer": "ngram_analyzer"},
                    "prod_norm": {"type": "text", "analyzer": "ngram_analyzer"},
                    "year": {"type": "integer"},
                    "agent_firm_norm": {"type": "text", "analyzer": "standard"},
                    "testfirm_norm": {"type": "text", "analyzer": "standard"},
                }
            }
        }
    )
    
    # Bulk index data
    def generate_docs():
        apps_df_filled = apps_df.fillna({'year': 0})
        for index, row in apps_df_filled.iterrows():
            yield {
                "_index": index_name,
                "_id": index,
                "_source": {
                    "firm_norm": row.firm_norm,
                    "fcc_norm": row.fcc_norm,
                    "prod_norm": row.prod_norm,
                    "year": int(row.year),
                    "agent_firm_norm": row.agent_firm_norm,
                    "testfirm_norm": row.testfirm_norm,
                }
            }
    
    print("Bulk indexing FCC data...")
    try:
        successes, errors = helpers.bulk(es_client, generate_docs())
        print(f"Successfully indexed {successes} documents")
        return True
    except Exception as e:
        print(f"Error during bulk indexing: {e}")
        return False


def bm25_retrieve(es_client: Elasticsearch, wiki_device_name: str, wiki_year=None, 
                 top_k: int = 50, index_name: str = "fcc_apps_clean") -> List[Tuple]:
    """
    Query Elasticsearch for the top_k candidate applications using BM25.
    
    Returns:
        List of (doc_id, source_dict, score) tuples
    """
    if not es_client:
        return []
    
    query_body = {
        "multi_match": {
            "query": wiki_device_name,
            "fields": ["prod_norm^2", "fcc_norm"]
        }
    }
    
    # Add year filter if provided
    if pd.notna(wiki_year):
        query = {
            "bool": {
                "must": query_body,
                "filter": {
                    "range": {
                        "year": {
                            "gte": int(wiki_year) - 1,
                            "lte": int(wiki_year) + 1
                        }
                    }
                }
            }
        }
    else:
        query = query_body
    
    try:
        response = es_client.search(index=index_name, query=query, size=top_k)
        return [(hit["_id"], hit["_source"], hit["_score"]) for hit in response["hits"]["hits"]]
    except Exception as e:
        print(f"Error during search: {e}")
        return []


# =============================================================================
# RERANKING FUNCTIONS
# =============================================================================

def hybrid_rerank(wiki_row: pd.Series, candidates: List[Tuple], 
                 embedding_cache: SimpleEmbeddingCache, brand_weight: float = 0.7) -> List[Dict]:
    """
    Rerank candidates using hybrid scoring (brand semantic + device string similarity).
    """
    if not candidates or not HAS_DEPENDENCIES:
        return []
    
    # Get embeddings for brand comparison
    wiki_brand_vec = embedding_cache.get_embeddings([wiki_row.brand_norm])[0]
    
    # Extract unique firm texts
    firm_texts = set()
    for _, src, _ in candidates:
        for field in ['firm_norm', 'agent_firm_norm', 'testfirm_norm']:
            if src.get(field):
                firm_texts.add(src[field])
    
    # Get firm embeddings
    firm_map = {}
    if firm_texts:
        firm_list = list(firm_texts)
        firm_vecs = embedding_cache.get_embeddings(firm_list)
        firm_map = {text: vec for text, vec in zip(firm_list, firm_vecs)}
    
    # Score candidates
    scored_candidates = []
    for doc_id, src, bm25_score in candidates:
        # Brand similarity
        firm_sims = []
        for field in ['firm_norm', 'agent_firm_norm', 'testfirm_norm']:
            if src.get(field) in firm_map:
                sim = float(np.dot(wiki_brand_vec, firm_map[src[field]]))
                firm_sims.append(sim)
        brand_sim = max(firm_sims) if firm_sims else 0.0
        
        # Device similarity
        device_sim = fuzz.token_set_ratio(wiki_row.device_norm, src.get('prod_norm', '')) / 100.0
        
        # Combined score
        final_score = (brand_weight * brand_sim) + ((1 - brand_weight) * device_sim)
        
        scored_candidates.append({
            "es_id": doc_id,
            "score": final_score,
            "brand_sim": brand_sim,
            "device_sim": device_sim,
            "bm25_score": bm25_score,
            **src
        })
    
    return sorted(scored_candidates, key=lambda x: x['score'], reverse=True)


def faiss_rerank(wiki_row: pd.Series, candidates: List[Tuple], 
                embedding_cache: SimpleEmbeddingCache) -> List[Dict]:
    """
    Rerank candidates using FAISS-based semantic similarity.
    """
    if not candidates or not HAS_DEPENDENCIES:
        return []
    
    # Create text blobs for candidates
    candidate_texts = []
    docs_info = []
    
    for doc_id, src, bm25_score in candidates:
        # Combine all relevant text
        text_parts = []
        for field in ['firm_norm', 'agent_firm_norm', 'testfirm_norm', 'prod_norm', 'fcc_norm']:
            if src.get(field):
                text_parts.append(src[field])
        
        text_blob = " ".join(text_parts)
        candidate_texts.append(text_blob)
        docs_info.append((doc_id, src, bm25_score))
    
    # Create wiki query
    wiki_text = f"{wiki_row.brand_norm} {wiki_row.device_norm}"
    
    # Get embeddings
    all_texts = [wiki_text] + candidate_texts
    all_embeddings = embedding_cache.get_embeddings(all_texts)
    
    wiki_embedding = all_embeddings[0]
    candidate_embeddings = np.array(all_embeddings[1:], dtype=np.float32)
    
    # Use FAISS for similarity search
    dim = candidate_embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Inner product for cosine similarity
    index.add(candidate_embeddings)
    
    wiki_embedding_query = np.array([wiki_embedding], dtype=np.float32)
    similarities, indices = index.search(wiki_embedding_query, len(candidates))
    
    # Create ranked results
    ranked_results = []
    for similarity, idx in zip(similarities[0], indices[0]):
        doc_id, src, bm25_score = docs_info[idx]
        ranked_results.append({
            "es_id": doc_id,
            "score": float(similarity),
            "semantic_sim": float(similarity),
            "bm25_score": bm25_score,
            **src
        })
    
    return ranked_results


def ensemble_rerank(wiki_row: pd.Series, candidates: List[Tuple], 
                   embedding_cache: SimpleEmbeddingCache,
                   weights: Dict[str, float] = None) -> List[Dict]:
    """
    Rerank candidates using ensemble of hybrid, FAISS, year, and BM25 signals.
    """
    if not candidates:
        return []
    
    if weights is None:
        weights = {'hybrid': 0.4, 'faiss': 0.4, 'year': 0.15, 'bm25': 0.05}
    
    # Get results from both rerankers
    hybrid_results = hybrid_rerank(wiki_row, candidates, embedding_cache)
    faiss_results = faiss_rerank(wiki_row, candidates, embedding_cache)
    
    # Create rank maps
    hybrid_rank_map = {res['es_id']: i for i, res in enumerate(hybrid_results)}
    faiss_rank_map = {res['es_id']: i for i, res in enumerate(faiss_results)}
    
    # Get max BM25 score for normalization
    max_bm25 = max((score for _, _, score in candidates), default=1.0)
    if max_bm25 == 0:
        max_bm25 = 1.0
    
    # Score each candidate
    ensemble_results = []
    for doc_id, src, bm25_score in candidates:
        # Rank-based scores
        hybrid_rank = hybrid_rank_map.get(doc_id, len(candidates))
        faiss_rank = faiss_rank_map.get(doc_id, len(candidates))
        hybrid_rank_score = 1 / (1 + hybrid_rank)
        faiss_rank_score = 1 / (1 + faiss_rank)
        
        # Year difference score
        year_diff_score = 0.5
        if pd.notna(wiki_row.year) and pd.notna(src.get('year')) and int(src.get('year', 0)) > 0:
            year_diff = abs(int(wiki_row.year) - int(src['year']))
            year_diff_score = 1 / (1 + year_diff**2)
        
        # Normalized BM25
        bm25_norm_score = bm25_score / max_bm25
        
        # Ensemble score
        ensemble_score = (
            weights['hybrid'] * hybrid_rank_score +
            weights['faiss'] * faiss_rank_score +
            weights['year'] * year_diff_score +
            weights['bm25'] * bm25_norm_score
        )
        
        ensemble_results.append({
            "es_id": doc_id,
            "score": ensemble_score,
            "hybrid_rank_score": hybrid_rank_score,
            "faiss_rank_score": faiss_rank_score,
            "year_diff_score": year_diff_score,
            "bm25_norm_score": bm25_norm_score,
            **src
        })
    
    return sorted(ensemble_results, key=lambda x: x['score'], reverse=True)


# =============================================================================
# EVALUATION FUNCTIONS
# =============================================================================

def evaluate_reranking_methods(wiki_sample: pd.DataFrame, es_client: Elasticsearch,
                              embedding_cache: SimpleEmbeddingCache, 
                              sample_size: int = 100, index_name: str = "fcc_apps_clean") -> Dict[str, Dict]:
    """
    Evaluate all three reranking methods on a sample of wiki entries with known FCC IDs.
    """
    # Filter to entries with known FCC IDs
    evaluation_sample = wiki_sample[wiki_sample['fccid_final'].notna()].sample(
        n=min(sample_size, len(wiki_sample[wiki_sample['fccid_final'].notna()])),
        random_state=42
    )
    
    results = {
        'hybrid': {'top1': 0, 'top5': 0, 'top10': 0, 'total': 0},
        'faiss': {'top1': 0, 'top5': 0, 'top10': 0, 'total': 0},
        'ensemble': {'top1': 0, 'top5': 0, 'top10': 0, 'total': 0}
    }
    
    print(f"Evaluating on {len(evaluation_sample)} samples...")
    
    for _, wiki_row in evaluation_sample.iterrows():
        ground_truth = wiki_row.fccid_final.lower()
        
        # Retrieve candidates
        candidates = bm25_retrieve(es_client, wiki_row.device_norm, wiki_row.year, 50, index_name)
        if not candidates:
            continue
        
        results['hybrid']['total'] += 1
        results['faiss']['total'] += 1
        results['ensemble']['total'] += 1
        
        # Test each method
        for method_name, rerank_func in [
            ('hybrid', lambda w, c: hybrid_rerank(w, c, embedding_cache)),
            ('faiss', lambda w, c: faiss_rerank(w, c, embedding_cache)),
            ('ensemble', lambda w, c: ensemble_rerank(w, c, embedding_cache))
        ]:
            try:
                reranked = rerank_func(wiki_row, candidates)
                if not reranked:
                    continue
                
                # Check for ground truth in top-k
                for k, key in [(1, 'top1'), (5, 'top5'), (10, 'top10')]:
                    if any(res.get('fcc_norm') == ground_truth for res in reranked[:k]):
                        results[method_name][key] += 1
            except Exception as e:
                print(f"Error evaluating {method_name}: {e}")
    
    # Calculate percentages
    for method in results:
        total = results[method]['total']
        if total > 0:
            for k in ['top1', 'top5', 'top10']:
                count = results[method][k]
                results[method][f'{k}_pct'] = (count / total) * 100
    
    return results


def print_evaluation_results(results: Dict[str, Dict]):
    """Print formatted evaluation results."""
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    for method in ['hybrid', 'faiss', 'ensemble']:
        if results[method]['total'] > 0:
            print(f"\n{method.upper()} RERANKING:")
            print(f"  Total samples: {results[method]['total']}")
            for k in ['top1', 'top5', 'top10']:
                count = results[method][k]
                pct = results[method].get(f'{k}_pct', 0)
                print(f"  {k.upper()} accuracy: {pct:.1f}% ({count}/{results[method]['total']})")


# # =============================================================================
# # ANALYSIS AND MANUAL EXAMINATION FUNCTIONS
# # =============================================================================

# def calculate_disagreement_score(results_list: List[List[Dict]], top_k: int = 5) -> float:
#     """
#     Calculate how much different reranking methods disagree on candidate ordering.
    
#     Args:
#         results_list: List of results from different methods (hybrid, faiss, ensemble)
#         top_k: Compare top-k results for disagreement
        
#     Returns:
#         Disagreement score between 0 (complete agreement) and 1 (complete disagreement)
#     """
#     if len(results_list) < 2:
#         return 0.0
    
#     # Get top-k FCC IDs from each method
#     method_top_ids = []
#     for results in results_list:
#         if results:
#             top_ids = [res.get('fcc_norm', '') for res in results[:top_k]]
#             method_top_ids.append(set(top_ids))
#         else:
#             method_top_ids.append(set())
    
#     # Calculate pairwise disagreement
#     total_pairs = 0
#     disagreement_sum = 0
    
#     for i in range(len(method_top_ids)):
#         for j in range(i + 1, len(method_top_ids)):
#             total_pairs += 1
#             # Jaccard distance (1 - intersection/union)
#             intersection = len(method_top_ids[i] & method_top_ids[j])
#             union = len(method_top_ids[i] | method_top_ids[j])
#             if union > 0:
#                 disagreement = 1 - (intersection / union)
#             else:
#                 disagreement = 0
#             disagreement_sum += disagreement
    
#     return disagreement_sum / total_pairs if total_pairs > 0 else 0.0


# def identify_method_disagreements(wiki_df: pd.DataFrame, es_client: Elasticsearch,
#                                  embedding_cache: SimpleEmbeddingCache,
#                                  disagreement_threshold: float = 0.6,
#                                  sample_size: int = 200,
#                                  index_name: str = "fcc_apps_clean") -> List[Dict]:
#     """
#     Identify wiki entries where reranking methods significantly disagree.
    
#     Returns:
#         List of disagreement cases with metadata
#     """
#     print(f"Identifying method disagreements (threshold: {disagreement_threshold})...")
    
#     disagreement_cases = []
#     processed = 0
    
#     # Sample entries to check
#     sample_df = wiki_df.sample(n=min(sample_size * 3, len(wiki_df)), random_state=42)
    
#     for _, wiki_row in sample_df.iterrows():
#         processed += 1
#         if processed % 100 == 0:
#             print(f"  Processed {processed} entries, found {len(disagreement_cases)} disagreements")
        
#         try:
#             # Get candidates
#             candidates = bm25_retrieve(es_client, wiki_row.device_norm, wiki_row.year, 50, index_name)
#             if not candidates:
#                 continue
            
#             # Run all methods
#             hybrid_results = hybrid_rerank(wiki_row, candidates, embedding_cache)
#             faiss_results = faiss_rerank(wiki_row, candidates, embedding_cache)
#             ensemble_results = ensemble_rerank(wiki_row, candidates, embedding_cache)
            
#             if not all([hybrid_results, faiss_results, ensemble_results]):
#                 continue
            
#             # Calculate disagreement
#             disagreement_score = calculate_disagreement_score([hybrid_results, faiss_results, ensemble_results])
            
#             if disagreement_score >= disagreement_threshold:
#                 disagreement_cases.append({
#                     'wiki_index': wiki_row.name,
#                     'brand_x': wiki_row.brand_x,  # Original brand
#                     'final_device': wiki_row.final_device,  # Original device
#                     'brand_norm': wiki_row.brand_norm,
#                     'device_norm': wiki_row.device_norm,
#                     'year': wiki_row.year,
#                     'known_fcc_id': getattr(wiki_row, 'fccid_final', None),
#                     'disagreement_score': disagreement_score,
#                     'bm25_candidate_count': len(candidates),
#                     'hybrid_top_fcc': hybrid_results[0].get('fcc_norm', ''),
#                     'faiss_top_fcc': faiss_results[0].get('fcc_norm', ''),
#                     'ensemble_top_fcc': ensemble_results[0].get('fcc_norm', ''),
#                     'hybrid_top_score': hybrid_results[0].get('score', 0),
#                     'faiss_top_score': faiss_results[0].get('score', 0),
#                     'ensemble_top_score': ensemble_results[0].get('score', 0)
#                 })
                
#         except Exception as e:
#             print(f"  Error processing row {wiki_row.name}: {e}")
#             continue
        
#         # Stop when we have enough disagreement cases
#         if len(disagreement_cases) >= sample_size:
#             break
    
#     print(f"Found {len(disagreement_cases)} disagreement cases from {processed} entries")
#     return sorted(disagreement_cases, key=lambda x: x['disagreement_score'], reverse=True)[:sample_size]


# def create_stratified_sample(wiki_df: pd.DataFrame, sample_size: int = 500, 
#                            random_state: int = 42) -> pd.DataFrame:
#     """
#     Create a stratified sample across brands and years for representative analysis.
#     """
#     print(f"Creating stratified sample of {sample_size} entries...")
    
#     # Group by brand for stratification
#     brand_counts = wiki_df['brand_norm'].value_counts()
    
#     # Calculate samples per brand (proportional, with minimum 1)
#     samples_per_brand = {}
#     total_brands = len(brand_counts)
    
#     for brand, count in brand_counts.items():
#         # Proportional sampling with minimum 1 entry per brand if possible
#         proportion = count / len(wiki_df)
#         brand_sample_size = max(1, int(proportion * sample_size))
#         samples_per_brand[brand] = min(brand_sample_size, count)
    
#     # Adjust if we exceed sample_size
#     total_allocated = sum(samples_per_brand.values())
#     if total_allocated > sample_size:
#         # Scale down proportionally
#         scale_factor = sample_size / total_allocated
#         for brand in samples_per_brand:
#             samples_per_brand[brand] = max(1, int(samples_per_brand[brand] * scale_factor))
    
#     # Sample from each brand
#     sampled_dfs = []
#     for brand, n_samples in samples_per_brand.items():
#         brand_df = wiki_df[wiki_df['brand_norm'] == brand]
#         if len(brand_df) > 0:
#             sampled = brand_df.sample(n=min(n_samples, len(brand_df)), random_state=random_state)
#             sampled_dfs.append(sampled)
    
#     result = pd.concat(sampled_dfs, ignore_index=False)
#     print(f"  Sampled {len(result)} entries across {len(sampled_dfs)} brands")
#     return result.sample(n=min(sample_size, len(result)), random_state=random_state)


# def process_wiki_entries_for_analysis(wiki_entries: pd.DataFrame, es_client: Elasticsearch,
#                                      embedding_cache: SimpleEmbeddingCache,
#                                      dataset_name: str,
#                                      index_name: str = "fcc_apps_clean") -> Tuple[List[Dict], List[Dict]]:
#     """
#     Process a set of wiki entries through all reranking methods and collect results.
    
#     Returns:
#         Tuple of (summary_data, detailed_candidates)
#     """
#     print(f"Processing {len(wiki_entries)} entries for {dataset_name}...")
    
#     summary_data = []
#     detailed_candidates = []
    
#     for idx, (_, wiki_row) in enumerate(wiki_entries.iterrows()):
#         if idx % 50 == 0:
#             print(f"  Processed {idx}/{len(wiki_entries)} entries...")
        
#         try:
#             start_time = pd.Timestamp.now()
            
#             # Retrieve candidates
#             candidates = bm25_retrieve(es_client, wiki_row.device_norm, wiki_row.year, 50, index_name)
#             if not candidates:
#                 continue
            
#             # Run all reranking methods
#             hybrid_results = hybrid_rerank(wiki_row, candidates, embedding_cache)
#             faiss_results = faiss_rerank(wiki_row, candidates, embedding_cache)
#             ensemble_results = ensemble_rerank(wiki_row, candidates, embedding_cache)
            
#             processing_time = (pd.Timestamp.now() - start_time).total_seconds() * 1000
            
#             # Ground truth analysis
#             known_fcc_id = getattr(wiki_row, 'fccid_final', None)
#             has_ground_truth = pd.notna(known_fcc_id)
#             if pd.notna(known_fcc_id):
#                 known_fcc_id = str(known_fcc_id).lower()
            
#             def find_ground_truth_rank(results, gt_fcc_id):
#                 if not gt_fcc_id or not results:
#                     return -1
#                 for i, res in enumerate(results):
#                     if res.get('fcc_norm', '').lower() == gt_fcc_id:
#                         return i + 1
#                 return -1
            
#             hybrid_gt_rank = find_ground_truth_rank(hybrid_results, known_fcc_id)
#             faiss_gt_rank = find_ground_truth_rank(faiss_results, known_fcc_id)
#             ensemble_gt_rank = find_ground_truth_rank(ensemble_results, known_fcc_id)
            
#             # Agreement analysis
#             top1_fcc_ids = set()
#             if hybrid_results: top1_fcc_ids.add(hybrid_results[0].get('fcc_norm', ''))
#             if faiss_results: top1_fcc_ids.add(faiss_results[0].get('fcc_norm', ''))
#             if ensemble_results: top1_fcc_ids.add(ensemble_results[0].get('fcc_norm', ''))
            
#             top1_agreement = len(top1_fcc_ids) == 1 and '' not in top1_fcc_ids
            
#             # Create summary record
#             summary_record = {
#                 'wiki_index': wiki_row.name,
#                 'dataset_name': dataset_name,
#                 'brand_x': wiki_row.brand_x,  # Original brand
#                 'final_device': wiki_row.final_device,  # Original device
#                 'brand_norm': wiki_row.brand_norm,
#                 'device_norm': wiki_row.device_norm,
#                 'year': wiki_row.year,
#                 'fccid_final': getattr(wiki_row, 'fccid_final', None),
#                 'has_ground_truth': has_ground_truth,
#                 'known_fcc_id': known_fcc_id,
#                 'bm25_candidate_count': len(candidates),
                
#                 # Top results from each method
#                 'hybrid_top_fcc': hybrid_results[0].get('fcc_norm', '') if hybrid_results else '',
#                 'hybrid_top_score': hybrid_results[0].get('score', 0) if hybrid_results else 0,
#                 'faiss_top_fcc': faiss_results[0].get('fcc_norm', '') if faiss_results else '',
#                 'faiss_top_score': faiss_results[0].get('score', 0) if faiss_results else 0,
#                 'ensemble_top_fcc': ensemble_results[0].get('fcc_norm', '') if ensemble_results else '',
#                 'ensemble_top_score': ensemble_results[0].get('score', 0) if ensemble_results else 0,
                
#                 # Ground truth ranks
#                 'hybrid_gt_rank': hybrid_gt_rank,
#                 'faiss_gt_rank': faiss_gt_rank,
#                 'ensemble_gt_rank': ensemble_gt_rank,
                
#                 # Agreement indicators
#                 'top1_agreement': top1_agreement,
#                 'top5_agreement': all(rank <= 5 and rank > 0 for rank in [hybrid_gt_rank, faiss_gt_rank, ensemble_gt_rank]) if known_fcc_id else False,
                
#                 'processing_time_ms': processing_time
#             }
#             summary_data.append(summary_record)
            
#             # Store detailed candidates (top 10 from each method)
#             for method_name, results in [('hybrid', hybrid_results), ('faiss', faiss_results), ('ensemble', ensemble_results)]:
#                 if results:
#                     for rank, candidate in enumerate(results[:10], 1):
#                         detailed_record = {
#                             'wiki_index': wiki_row.name,
#                             'wiki_brand_x': wiki_row.brand_x,  # Original brand
#                             'wiki_final_device': wiki_row.final_device,  # Original device
#                             'wiki_brand_norm': wiki_row.brand_norm,
#                             'wiki_device_norm': wiki_row.device_norm,
#                             'wiki_year': wiki_row.year,
#                             'dataset_name': dataset_name,
#                             'method': method_name,
#                             'rank': rank,
#                             'is_ground_truth': candidate.get('fcc_norm', '').lower() == known_fcc_id if known_fcc_id else False,
#                             **candidate
#                         }
#                         detailed_candidates.append(detailed_record)
                        
#         except Exception as e:
#             print(f"  Error processing wiki entry {wiki_row.name}: {e}")
#             continue
    
#     print(f"  Completed processing {len(summary_data)} entries successfully")
#     return summary_data, detailed_candidates


# def generate_analysis_datasets(wiki_df: pd.DataFrame, es_client: Elasticsearch,
#                               embedding_cache: SimpleEmbeddingCache,
#                               output_dir: str = "analysis_data",
#                               index_name: str = "fcc_apps_clean") -> Dict[str, str]:
#     """
#     Generate focused datasets for manual examination of matching results.
    
#     Args:
#         wiki_df: Complete wiki DataFrame
#         es_client: Elasticsearch client
#         embedding_cache: Embedding cache for sentence transformers
#         output_dir: Directory to save analysis files
#         index_name: Elasticsearch index name
        
#     Returns:
#         Dictionary mapping dataset names to output file paths
#     """
#     import os
#     from datetime import datetime
    
#     # Create output directory
#     os.makedirs(output_dir, exist_ok=True)
#     os.makedirs(f"{output_dir}/detailed_candidates", exist_ok=True)
    
#     output_files = {}
#     processing_metadata = {
#         'timestamp': datetime.now().isoformat(),
#         'total_wiki_entries': len(wiki_df),
#         'embedding_model': getattr(embedding_cache, 'model_name', 'unknown'),
#         'elasticsearch_index': index_name,
#         'datasets_generated': []
#     }
    
#     print("="*60)
#     print("GENERATING ANALYSIS DATASETS")
#     print("="*60)
    
#     # 1. Ground Truth Validation Dataset
#     print("\n1. GROUND TRUTH VALIDATION DATASET")
#     ground_truth_df = wiki_df[wiki_df['fccid_final'].notna()].copy()
#     print(f"Found {len(ground_truth_df)} wiki entries with known FCC IDs")
    
#     if len(ground_truth_df) > 0:
#         gt_summary, gt_detailed = process_wiki_entries_for_analysis(
#             ground_truth_df, es_client, embedding_cache, "ground_truth", index_name
#         )
        
#         # Save ground truth files
#         gt_summary_df = pd.DataFrame(gt_summary)
#         gt_detailed_df = pd.DataFrame(gt_detailed)
        
#         gt_summary_path = f"{output_dir}/ground_truth_validation.csv"
#         gt_detailed_path = f"{output_dir}/detailed_candidates/ground_truth_detailed.csv"
        
#         gt_summary_df.to_csv(gt_summary_path, index=False)
#         gt_detailed_df.to_csv(gt_detailed_path, index=False)
        
#         output_files['ground_truth_validation'] = gt_summary_path
#         output_files['ground_truth_detailed'] = gt_detailed_path
        
#         processing_metadata['datasets_generated'].append({
#             'name': 'ground_truth_validation',
#             'entries_processed': len(gt_summary),
#             'total_candidates': len(gt_detailed),
#             'summary_file': gt_summary_path,
#             'detailed_file': gt_detailed_path
#         })
        
#         print(f"✓ Saved ground truth validation: {len(gt_summary)} entries")
    
#     # 2. Method Disagreements Dataset
#     print("\n2. METHOD DISAGREEMENTS DATASET")
#     disagreements = identify_method_disagreements(
#         wiki_df, es_client, embedding_cache, 
#         disagreement_threshold=0.6, sample_size=200, index_name=index_name
#     )
    
#     if disagreements:
#         disagreements_df = pd.DataFrame(disagreements)
#         disagreements_path = f"{output_dir}/method_disagreements.csv"
#         disagreements_df.to_csv(disagreements_path, index=False)
        
#         output_files['method_disagreements'] = disagreements_path
        
#         processing_metadata['datasets_generated'].append({
#             'name': 'method_disagreements',
#             'entries_found': len(disagreements),
#             'avg_disagreement_score': sum(d['disagreement_score'] for d in disagreements) / len(disagreements),
#             'file': disagreements_path
#         })
        
#         print(f"✓ Saved method disagreements: {len(disagreements)} cases")
        
#         # Process disagreement cases for detailed analysis
#         if len(disagreements) > 0:
#             disagreement_indices = [d['wiki_index'] for d in disagreements]
#             disagreement_wiki_df = wiki_df.loc[disagreement_indices]
            
#             dis_summary, dis_detailed = process_wiki_entries_for_analysis(
#                 disagreement_wiki_df, es_client, embedding_cache, "disagreements", index_name
#             )
            
#             dis_detailed_df = pd.DataFrame(dis_detailed)
#             dis_detailed_path = f"{output_dir}/detailed_candidates/disagreements_detailed.csv"
#             dis_detailed_df.to_csv(dis_detailed_path, index=False)
#             output_files['disagreements_detailed'] = dis_detailed_path
    
#     # 3. Stratified Sample Dataset
#     print("\n3. STRATIFIED SAMPLE DATASET")
#     stratified_df = create_stratified_sample(wiki_df, sample_size=500)
    
#     if len(stratified_df) > 0:
#         strat_summary, strat_detailed = process_wiki_entries_for_analysis(
#             stratified_df, es_client, embedding_cache, "stratified", index_name
#         )
        
#         strat_summary_df = pd.DataFrame(strat_summary)
#         strat_detailed_df = pd.DataFrame(strat_detailed)
        
#         strat_summary_path = f"{output_dir}/stratified_sample.csv"
#         strat_detailed_path = f"{output_dir}/detailed_candidates/stratified_detailed.csv"
        
#         strat_summary_df.to_csv(strat_summary_path, index=False)
#         strat_detailed_df.to_csv(strat_detailed_path, index=False)
        
#         output_files['stratified_sample'] = strat_summary_path
#         output_files['stratified_detailed'] = strat_detailed_path
        
#         processing_metadata['datasets_generated'].append({
#             'name': 'stratified_sample',
#             'entries_processed': len(strat_summary),
#             'total_candidates': len(strat_detailed),
#             'brands_covered': len(stratified_df['brand_norm'].unique()),
#             'summary_file': strat_summary_path,
#             'detailed_file': strat_detailed_path
#         })
        
#         print(f"✓ Saved stratified sample: {len(strat_summary)} entries across {len(stratified_df['brand_norm'].unique())} brands")
    
#     # 4. High Confidence Sample (from ground truth if available)
#     print("\n4. HIGH CONFIDENCE SAMPLE")
#     if len(ground_truth_df) > 0 and 'gt_summary' in locals():
#         # Find cases where all methods rank ground truth in top 5
#         high_confidence_cases = []
#         for record in gt_summary:
#             if all(1 <= rank <= 5 for rank in [record['hybrid_gt_rank'], record['faiss_gt_rank'], record['ensemble_gt_rank']]):
#                 high_confidence_cases.append(record)
        
#         if high_confidence_cases:
#             high_conf_df = pd.DataFrame(high_confidence_cases[:100])  # Top 100
#             high_conf_path = f"{output_dir}/high_confidence_sample.csv"
#             high_conf_df.to_csv(high_conf_path, index=False)
            
#             output_files['high_confidence_sample'] = high_conf_path
            
#             processing_metadata['datasets_generated'].append({
#                 'name': 'high_confidence_sample',
#                 'entries': len(high_confidence_cases),
#                 'criteria': 'ground_truth_rank_1_to_5_all_methods',
#                 'file': high_conf_path
#             })
            
#             print(f"✓ Saved high confidence sample: {len(high_confidence_cases)} cases")
    
#     # Save processing metadata
#     metadata_path = f"{output_dir}/processing_metadata.json"
#     with open(metadata_path, 'w') as f:
#         json.dump(processing_metadata, f, indent=2)
#     output_files['metadata'] = metadata_path
    
#     print("\n" + "="*60)
#     print("DATASET GENERATION COMPLETE")
#     print("="*60)
#     print(f"Output directory: {output_dir}")
#     print("Generated files:")
#     for name, path in output_files.items():
#         print(f"  {name}: {path}")
    
#     return output_files


# =============================================================================
# MAIN PIPELINE FUNCTION
# =============================================================================

def generate_complete_results(wiki_df: pd.DataFrame, es_client: Elasticsearch,
                             embedding_cache: SimpleEmbeddingCache,
                             output_path: str = "complete_results.csv",
                             batch_size: int = 100,
                             resume_from_checkpoint: bool = True,
                             checkpoint_interval: int = 50,
                             index_name: str = "fcc_apps_clean") -> Tuple[str, Dict[str, int]]:
    """
    Generate complete matching results for all wiki entries using ensemble reranking.
    
    This function creates two output files:
    1. Summary results CSV (specified by output_path)
    2. Detailed candidates CSV (output_path with '_detailed_candidates.csv' suffix)
    
    The detailed candidates file is compatible with the manual review interface.
    
    Args:
        wiki_df: Complete wiki DataFrame
        es_client: Elasticsearch client
        embedding_cache: Embedding cache for sentence transformers
        output_path: Path to save complete results CSV
        batch_size: Number of entries to process per batch
        resume_from_checkpoint: Whether to resume from existing checkpoint
        checkpoint_interval: Save checkpoint every N entries
        index_name: Elasticsearch index name
        
    Returns:
        Tuple of (output_path, processing_statistics)
    """
    import os
    from datetime import datetime
    
    print("="*60)
    print("GENERATING COMPLETE MATCHING RESULTS")
    print("="*60)
    print(f"Total wiki entries: {len(wiki_df):,}")
    print(f"Output file: {output_path}")
    print(f"Batch size: {batch_size}")
    
    # Checkpoint management
    checkpoint_path = output_path.replace('.csv', '_checkpoint.json')
    processed_indices = set()
    
    # Load checkpoint if it exists
    if resume_from_checkpoint and os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path, 'r') as f:
                checkpoint_data = json.load(f)
                processed_indices = set(checkpoint_data.get('processed_indices', []))
                print(f"Resuming from checkpoint: {len(processed_indices)} entries already processed")
        except:
            print("Failed to load checkpoint, starting fresh")
    
    # Filter entries to process
    remaining_entries = wiki_df[~wiki_df.index.isin(processed_indices)]
    print(f"Entries to process: {len(remaining_entries):,}")
    
    # Results storage
    all_results = []
    all_detailed_candidates = []  # For manual review interface compatibility
    stats = {
        'total_processed': len(processed_indices),
        'total_candidates_found': 0,
        'processing_errors': 0,
        'start_time': datetime.now().isoformat(),
    }
    
    # Process in batches
    for batch_start in range(0, len(remaining_entries), batch_size):
        batch_end = min(batch_start + batch_size, len(remaining_entries))
        batch_df = remaining_entries.iloc[batch_start:batch_end]
        
        print(f"\nProcessing batch {batch_start//batch_size + 1}: entries {batch_start}-{batch_end-1}")
        
        batch_results = []
        for idx, (wiki_idx, wiki_row) in enumerate(batch_df.iterrows()):
            try:
                # Get candidates using BM25
                candidates = bm25_retrieve(es_client, wiki_row.device_norm, wiki_row.year, 50, index_name)
                
                if not candidates:
                    # No candidates found
                    has_ground_truth = pd.notna(getattr(wiki_row, 'fccid_final', None))
                    result_record = {
                        'wiki_index': wiki_idx,
                        'brand_x': getattr(wiki_row, 'brand_x', wiki_row.brand_norm),  # Original brand
                        'final_device': getattr(wiki_row, 'final_device', wiki_row.device_norm),  # Original device
                        'brand_norm': wiki_row.brand_norm,
                        'device_norm': wiki_row.device_norm,
                        'year': wiki_row.year,
                        'fccid_final': getattr(wiki_row, 'fccid_final', None),
                        'has_ground_truth': has_ground_truth,
                        'candidates_found': 0,
                        'best_fcc_id': '',
                        'best_score': 0.0,
                        'confidence_level': 'NONE',
                        'processing_status': 'NO_CANDIDATES'
                    }
                else:
                    # Run ensemble reranking (best performing method)
                    ensemble_results = ensemble_rerank(wiki_row, candidates, embedding_cache)
                    
                    if ensemble_results:
                        best_match = ensemble_results[0]
                        confidence_level = 'HIGH' if best_match['score'] > 0.8 else 'MEDIUM' if best_match['score'] > 0.5 else 'LOW'
                        has_ground_truth = pd.notna(getattr(wiki_row, 'fccid_final', None))
                        
                        result_record = {
                            'wiki_index': wiki_idx,
                            'brand_x': getattr(wiki_row, 'brand_x', wiki_row.brand_norm),  # Original brand
                            'final_device': getattr(wiki_row, 'final_device', wiki_row.device_norm),  # Original device
                            'brand_norm': wiki_row.brand_norm,
                            'device_norm': wiki_row.device_norm,
                            'year': wiki_row.year,
                            'fccid_final': getattr(wiki_row, 'fccid_final', None),
                            'has_ground_truth': has_ground_truth,
                            'candidates_found': len(candidates),
                            'best_fcc_id': best_match.get('fcc_norm', ''),
                            'best_score': best_match.get('score', 0.0),
                            'best_firm': best_match.get('firm_norm', ''),
                            'best_product': best_match.get('prod_norm', ''),
                            'confidence_level': confidence_level,
                            'processing_status': 'SUCCESS'
                        }
                        stats['total_candidates_found'] += len(candidates)
                        
                        # Store detailed candidates for manual review interface
                        known_fcc_id = getattr(wiki_row, 'fccid_final', None)
                        if pd.notna(known_fcc_id):
                            known_fcc_id = str(known_fcc_id).lower()
                        
                        for rank, candidate in enumerate(ensemble_results[:10], 1):
                            detailed_record = {
                                'wiki_index': wiki_idx,
                                'brand_x': getattr(wiki_row, 'brand_x', wiki_row.brand_norm),  # Original brand
                                'final_device': getattr(wiki_row, 'final_device', wiki_row.device_norm),  # Original device
                                'wiki_brand_norm': wiki_row.brand_norm,
                                'wiki_device_norm': wiki_row.device_norm,
                                'wiki_year': wiki_row.year,
                                'dataset_name': 'complete_results',
                                'method': 'ensemble',
                                'rank': rank,
                                'is_ground_truth': candidate.get('fcc_norm', '').lower() == known_fcc_id if known_fcc_id else False,
                                'fccid': candidate.get('fcc_norm', ''),
                                'product_description': candidate.get('prod_norm', ''),
                                'applicant': candidate.get('firm_norm', ''),
                                'year': candidate.get('year', ''),
                                'ensemble_score': candidate.get('score', 0.0),
                                **candidate
                            }
                            all_detailed_candidates.append(detailed_record)
                    else:
                        has_ground_truth = pd.notna(getattr(wiki_row, 'fccid_final', None))
                        result_record = {
                            'wiki_index': wiki_idx,
                            'brand_x': getattr(wiki_row, 'brand_x', wiki_row.brand_norm),  # Original brand
                            'final_device': getattr(wiki_row, 'final_device', wiki_row.device_norm),  # Original device
                            'brand_norm': wiki_row.brand_norm,
                            'device_norm': wiki_row.device_norm,
                            'year': wiki_row.year,
                            'fccid_final': getattr(wiki_row, 'fccid_final', None),
                            'has_ground_truth': has_ground_truth,
                            'candidates_found': len(candidates),
                            'best_fcc_id': '',
                            'best_score': 0.0,
                            'confidence_level': 'ERROR',
                            'processing_status': 'RERANK_FAILED'
                        }
                
                batch_results.append(result_record)
                processed_indices.add(wiki_idx)
                stats['total_processed'] += 1
                
                # Progress update
                if (idx + 1) % 10 == 0:
                    print(f"  Processed {idx + 1}/{len(batch_df)} in current batch")
                    
            except Exception as e:
                print(f"  Error processing wiki entry {wiki_idx}: {e}")
                stats['processing_errors'] += 1
                continue
        
        # Add batch results
        all_results.extend(batch_results)
        
        # Save checkpoint
        if stats['total_processed'] % checkpoint_interval == 0:
            checkpoint_data = {
                'processed_indices': list(processed_indices),
                'timestamp': datetime.now().isoformat(),
                'stats': stats
            }
            with open(checkpoint_path, 'w') as f:
                json.dump(checkpoint_data, f)
            print(f"  Checkpoint saved: {stats['total_processed']} entries processed")
    
    # Load existing results if resuming
    if resume_from_checkpoint and os.path.exists(output_path):
        try:
            existing_df = pd.read_csv(output_path)
            existing_results = existing_df.to_dict('records')
            # Combine with new results, avoiding duplicates
            existing_indices = set(existing_df['wiki_index'])
            new_results = [r for r in all_results if r['wiki_index'] not in existing_indices]
            all_results = existing_results + new_results
            print(f"Combined {len(existing_results)} existing + {len(new_results)} new results")
            
            # Also load existing detailed candidates if available
            detailed_existing_path = output_path.replace('.csv', '_detailed_candidates.csv')
            if os.path.exists(detailed_existing_path):
                try:
                    existing_detailed_df = pd.read_csv(detailed_existing_path)
                    existing_detailed = existing_detailed_df.to_dict('records')
                    # Combine with new detailed candidates, avoiding duplicates
                    new_detailed = [r for r in all_detailed_candidates if r['wiki_index'] not in existing_indices]
                    all_detailed_candidates = existing_detailed + new_detailed
                    print(f"Combined {len(existing_detailed)} existing + {len(new_detailed)} new detailed candidates")
                except:
                    print("Could not load existing detailed candidates, using new ones only")
        except:
            print("Could not load existing results, using new results only")
    
    # Save final results
    if all_results:
        results_df = pd.DataFrame(all_results)
        results_df = results_df.sort_values('wiki_index')
        results_df.to_csv(output_path, index=False)
        print(f"\n✓ Complete results saved to: {output_path}")
        print(f"  Total entries: {len(results_df):,}")
        
        # Save detailed candidates for manual review interface
        if all_detailed_candidates:
            detailed_output_path = output_path.replace('.csv', '_detailed_candidates.csv')
            detailed_df = pd.DataFrame(all_detailed_candidates)
            detailed_df = detailed_df.sort_values(['wiki_index', 'rank'])
            detailed_df.to_csv(detailed_output_path, index=False)
            print(f"✓ Detailed candidates saved to: {detailed_output_path}")
            print(f"  Total candidate records: {len(detailed_df):,}")
        
        # Generate summary statistics
        print(f"\n📊 PROCESSING SUMMARY:")
        print(f"  Total processed: {stats['total_processed']:,}")
        print(f"  Processing errors: {stats['processing_errors']}")
        print(f"  Total candidates found: {stats['total_candidates_found']:,}")
        print(f"  Detailed candidate records: {len(all_detailed_candidates):,}")
        
        # Confidence level breakdown
        if 'confidence_level' in results_df.columns:
            confidence_counts = results_df['confidence_level'].value_counts()
            print(f"  Confidence levels:")
            for level, count in confidence_counts.items():
                pct = (count / len(results_df)) * 100
                print(f"    {level}: {count:,} ({pct:.1f}%)")
    
    # Clean up checkpoint
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print(f"  Checkpoint file removed")
    
    stats['end_time'] = datetime.now().isoformat()
    return output_path, stats


def run_matching_example(wiki_row: pd.Series, es_client: Elasticsearch,
                        embedding_cache: SimpleEmbeddingCache, 
                        top_k_display: int = 5, index_name: str = "fcc_apps_clean") -> None:
    """
    Run the complete matching pipeline for a single wiki entry and display results.
    """
    print("="*60)
    print("WIKI DEVICE")
    print("="*60)
    print(f"Brand: '{wiki_row.brand_norm}'")
    print(f"Device: '{wiki_row.device_norm}'")
    print(f"Year: {wiki_row.year}")
    
    # Retrieve candidates
    candidates = bm25_retrieve(es_client, wiki_row.device_norm, wiki_row.year, 50, index_name)
    if not candidates:
        print("\nNo candidates found!")
        return
    
    print(f"\nRetrieved {len(candidates)} candidates from Elasticsearch")
    
    # Test all three methods
    methods = [
        ("Hybrid", lambda: hybrid_rerank(wiki_row, candidates, embedding_cache)),
        ("FAISS", lambda: faiss_rerank(wiki_row, candidates, embedding_cache)),
        ("Ensemble", lambda: ensemble_rerank(wiki_row, candidates, embedding_cache))
    ]
    
    for method_name, rerank_func in methods:
        print(f"\n{'-'*20} {method_name.upper()} RERANKING {'-'*20}")
        try:
            results = rerank_func()
            if results:
                df = pd.DataFrame(results[:top_k_display])
                cols = ['score', 'fcc_norm', 'prod_norm', 'firm_norm']
                if 'brand_sim' in df.columns:
                    cols.insert(1, 'brand_sim')
                if 'device_sim' in df.columns:
                    cols.insert(2, 'device_sim')
                print(df[cols].to_string(index=False, float_format='%.3f'))
            else:
                print("No results")
        except Exception as e:
            print(f"Error: {e}")