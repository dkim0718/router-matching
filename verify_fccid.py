#!/usr/bin/env python3
"""
FCC ID Verification Script

This script uses the Perplexity API to verify if a given FCC ID is correct for a specific product.

Usage:
  python verify_fccid.py "Product Name" "FCC ID"
  python verify_fccid.py --csv results.csv --output verification_results.csv

Requirements:
  - requests
  - python-dotenv
  - pandas
"""

import os
import json
import logging
import sys
import argparse
import time
from datetime import datetime
from typing import Dict, Tuple

import requests
import pandas as pd
from dotenv import load_dotenv


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("fccid_verification.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("fccid_verification")


class PerplexityVerifier:
    """Client for verifying FCC IDs using Perplexity API."""
    
    BASE_URL = "https://api.perplexity.ai/chat/completions"
    
    def __init__(self, api_key: str):
        """
        Initialize the Perplexity API client.
        
        Args:
            api_key: API key for authentication
        """
        if not api_key:
            raise ValueError("Perplexity API key is required")
        
        self.api_key = api_key
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
    
    def verify_fccid(self, product_name: str, fcc_id: str, max_retries: int = 3) -> Tuple[str, Dict]:
        """
        Verify if the given FCC ID is correct for the product.
        
        Args:
            product_name: Name of the product
            fcc_id: FCC ID to verify
            max_retries: Maximum number of retry attempts
            
        Returns:
            Tuple of (verification result, raw response)
        """
        data = {
            "model": "sonar-pro",
            "messages": [
                {
                    "role": "system",
                    "content": """You are a wireless equipment verification expert. Verify if the given FCC ID matches the specified product.
Respond ONLY with a JSON object in this exact format:
{
  "verification": "CORRECT" or "INCORRECT" or "UNCERTAIN",
  "confidence": "HIGH" or "MEDIUM" or "LOW",
  "explanation": "Brief explanation of your finding",
  "correct_fccid": "The correct FCC ID if known, otherwise null",
  "sources": ["List of sources used"]
}"""
                },
                {
                    "role": "user",
                    "content": f"Verify if FCC ID '{fcc_id}' is correct for product '{product_name}'"
                }
            ],
        }
        
        for attempt in range(max_retries):
            try:
                response = requests.post(self.BASE_URL, headers=self.headers, json=data, timeout=30)
                response.raise_for_status()
                result = response.json()
                return result["choices"][0]["message"]["content"], result
            except requests.exceptions.RequestException as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff
                    logger.warning(f"API request failed, retrying in {wait_time}s: {e}")
                    time.sleep(wait_time)
                else:
                    raise
    
    def parse_verification_response(self, response: str) -> Dict[str, str]:
        """
        Parse the JSON verification response into structured data.
        
        Args:
            response: Raw response from Perplexity
            
        Returns:
            Dictionary with parsed verification data
        """
        default_result = {
            'verification': 'UNCERTAIN',
            'confidence': 'LOW',
            'explanation': 'Failed to parse response',
            'correct_fccid': 'N/A',
            'sources': ''
        }
        
        try:
            # Try to parse as JSON
            parsed_json = json.loads(response)
            
            # Extract and validate fields
            result = {
                'verification': parsed_json.get('verification', 'UNCERTAIN').upper(),
                'confidence': parsed_json.get('confidence', 'LOW').upper(),
                'explanation': parsed_json.get('explanation', ''),
                'correct_fccid': parsed_json.get('correct_fccid') or 'N/A',
                'sources': ', '.join(parsed_json.get('sources', [])) if isinstance(parsed_json.get('sources'), list) else ''
            }
            
            # Validate verification status
            if result['verification'] not in ['CORRECT', 'INCORRECT', 'UNCERTAIN']:
                result['verification'] = 'UNCERTAIN'
                
            # Validate confidence level
            if result['confidence'] not in ['HIGH', 'MEDIUM', 'LOW']:
                result['confidence'] = 'LOW'
                
            return result
            
        except json.JSONDecodeError:
            logger.warning("Failed to parse response as JSON, attempting fallback parsing")
            # Fallback to simple keyword matching if JSON parsing fails
            response_lower = response.lower()
            if 'correct' in response_lower and 'incorrect' not in response_lower:
                default_result['verification'] = 'CORRECT'
            elif 'incorrect' in response_lower or 'wrong' in response_lower:
                default_result['verification'] = 'INCORRECT'
                
            return default_result


def verify_single(verifier: PerplexityVerifier, product_name: str, fcc_id: str) -> Dict[str, str]:
    """
    Verify a single product-FCC ID pair.
    
    Args:
        verifier: PerplexityVerifier instance
        product_name: Product name
        fcc_id: FCC ID to verify
        
    Returns:
        Dictionary with verification results
    """
    logger.info(f"Verifying: {product_name} - {fcc_id}")
    
    try:
        response, _ = verifier.verify_fccid(product_name, fcc_id)
        parsed = verifier.parse_verification_response(response)
        
        result = {
            'product_name': product_name,
            'input_fccid': fcc_id,
            'verification': parsed['verification'],
            'confidence': parsed['confidence'],
            'explanation': parsed['explanation'],
            'correct_fccid': parsed['correct_fccid'],
            'sources': parsed['sources'],
            'timestamp': datetime.now().isoformat()
        }
        
        logger.info(f"Result: {parsed['verification']} ({parsed['confidence']} confidence)")
        return result
        
    except Exception as e:
        logger.error(f"Error verifying {product_name}: {e}")
        return {
            'product_name': product_name,
            'input_fccid': fcc_id,
            'verification': 'ERROR',
            'confidence': 'N/A',
            'explanation': str(e),
            'correct_fccid': 'N/A',
            'sources': 'N/A',
            'timestamp': datetime.now().isoformat()
        }


def verify_from_csv(verifier: PerplexityVerifier, input_file: str, output_file: str, 
                    product_col: str = 'wiki_device', fcc_col: str = 'fcc_id',
                    delay_seconds: float = 1.0, limit: int = None) -> None:
    """
    Verify FCC IDs from a CSV file.
    
    Args:
        verifier: PerplexityVerifier instance
        input_file: Input CSV file path
        output_file: Output CSV file path
        product_col: Column name for product names
        fcc_col: Column name for FCC IDs
        delay_seconds: Delay between API calls
        limit: Maximum number of rows to process (None for all)
    """
    # Check for existing results to enable resume capability
    existing_verified = set()
    existing_df = pd.DataFrame()
    if os.path.exists(output_file):
        try:
            existing_df = pd.read_csv(output_file)
            # Create set of (product, fccid) tuples for fast lookup
            existing_verified = set(zip(
                existing_df['product_name'], 
                existing_df['input_fccid']
            ))
            logger.info(f"Found existing results file with {len(existing_verified)} verified entries")
        except Exception as e:
            logger.warning(f"Could not load existing results: {e}")
    
    # Read input CSV
    df = pd.read_csv(input_file)
    
    # Filter rows that have both product name and FCC ID
    mask = df[product_col].notna() & df[fcc_col].notna()
    df_filtered = df[mask].copy()
    
    # Skip already verified entries
    if existing_verified:
        # Only skip non-error entries
        non_error_verified = set()
        for _, row in existing_df.iterrows():
            if row['verification'] != 'ERROR':
                non_error_verified.add((row['product_name'], row['input_fccid']))
        
        original_count = len(df_filtered)
        df_filtered = df_filtered[~df_filtered.apply(
            lambda row: (str(row[product_col]), str(row[fcc_col])) in non_error_verified, 
            axis=1
        )].copy()
        skipped = original_count - len(df_filtered)
        logger.info(f"Skipping {skipped} already verified entries (errors will be retried)")
    
    if limit:
        df_filtered = df_filtered.head(limit)
    
    total_rows = len(df_filtered)
    logger.info(f"Found {total_rows} rows to verify")
    
    # Initialize results with existing data if resuming
    if existing_df.empty:
        results = []
    else:
        # Only keep non-error results when resuming
        non_error_df = existing_df[existing_df['verification'] != 'ERROR']
        results = non_error_df.to_dict('records')
        logger.info(f"Resuming from {len(results)} existing results (excluding {len(existing_df) - len(non_error_df)} errors)")
    
    # Verify each row
    for idx, (_, row) in enumerate(df_filtered.iterrows()):
        # Progress indicator showing total including already verified
        already_done = len(existing_verified)
        current_total = already_done + idx + 1
        overall_total = already_done + total_rows
        progress = (current_total / overall_total) * 100
        print(f"\rProgress: {current_total}/{overall_total} ({progress:.1f}%)", end='', flush=True)
        
        result = verify_single(verifier, str(row[product_col]), str(row[fcc_col]))
        results.append(result)
        
        # Save intermediate results every 10 verifications
        if len(results) % 10 == 0:
            pd.DataFrame(results).to_csv(output_file, index=False)
        
        # Rate limiting
        if idx < total_rows - 1:
            time.sleep(delay_seconds)
    
    print()  # New line after progress
    
    # Save final results
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_file, index=False)
    logger.info(f"Saved {len(results)} results to {output_file}")
    
    # Print summary
    print(f"\nVerification Summary:")
    print(f"Total verified: {len(results)}")
    print(f"Correct: {len(results_df[results_df['verification'] == 'CORRECT'])}")
    print(f"Incorrect: {len(results_df[results_df['verification'] == 'INCORRECT'])}")
    print(f"Uncertain: {len(results_df[results_df['verification'] == 'UNCERTAIN'])}")
    print(f"Errors: {len(results_df[results_df['verification'] == 'ERROR'])}")
    
    # Show incorrect examples
    incorrect = results_df[results_df['verification'] == 'INCORRECT']
    if not incorrect.empty:
        print(f"\n{len(incorrect)} incorrect matches found. Examples:")
        for _, row in incorrect.head(5).iterrows():
            print(f"  {row['product_name']}: {row['input_fccid']} → {row['correct_fccid']}")


def main():
    """Main function."""
    # Load environment variables
    load_dotenv()
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Verify FCC IDs using Perplexity API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Verify a single FCC ID
  python verify_fccid.py "Agere ORiNOCO AP-2000 AE" "imrwlpce508a"
  
  # Verify from CSV file
  python verify_fccid.py --csv complete_results.csv --output verification_results.csv
  
  # Test with first 5 rows only
  python verify_fccid.py --csv results.csv --limit 5
        """
    )
    parser.add_argument("product_name", nargs="?", help="Product name")
    parser.add_argument("fcc_id", nargs="?", help="FCC ID to verify")
    parser.add_argument("--csv", help="Input CSV file with product names and FCC IDs")
    parser.add_argument("--output", help="Output CSV file for results", default="verification_results.csv")
    parser.add_argument("--product-col", help="Column name for product names", default="wiki_device")
    parser.add_argument("--fcc-col", help="Column name for FCC IDs", default="fcc_id")
    parser.add_argument("--delay", type=float, help="Delay between API calls (seconds)", default=1.0)
    parser.add_argument("--limit", type=int, help="Limit number of rows to process (for testing)")
    
    args = parser.parse_args()
    
    # Get API key
    api_key = os.environ.get("PERPLEXITY_API_KEY")
    if not api_key:
        logger.error("PERPLEXITY_API_KEY environment variable is required")
        logger.error("Please set it in your .env file or environment")
        sys.exit(1)
    
    # Initialize verifier
    try:
        verifier = PerplexityVerifier(api_key)
    except ValueError as e:
        logger.error(f"Failed to initialize verifier: {e}")
        sys.exit(1)
    
    # Determine mode
    if args.csv:
        # Batch verification from CSV
        verify_from_csv(verifier, args.csv, args.output, 
                       args.product_col, args.fcc_col, args.delay, args.limit)
    elif args.product_name and args.fcc_id:
        # Single verification
        result = verify_single(verifier, args.product_name, args.fcc_id)
        
        print(f"\nVerification Result:")
        print(f"Product: {result['product_name']}")
        print(f"Input FCC ID: {result['input_fccid']}")
        print(f"Verification: {result['verification']}")
        print(f"Confidence: {result['confidence']}")
        print(f"Explanation: {result['explanation']}")
        if result['correct_fccid'] not in ['N/A', None]:
            print(f"Correct FCC ID: {result['correct_fccid']}")
        if result['sources']:
            print(f"Sources: {result['sources']}")
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()