"""
FCC Database Validation Utilities

Shared functions for validating FCC IDs against the official FCC database.
Used by both make_final_fccid_var.py and merge_verification_results.py.
"""

import pandas as pd
import numpy as np
from thefuzz import process
from typing import List, Optional, Tuple

def load_fcc_database() -> List[str]:
    """
    Load official FCC database and return list of all valid FCC IDs.
    
    Returns:
        List of lowercase FCC IDs from the official database
    """
    apps = pd.read_stata('/Users/dyk/Dropbox/Routers Project - GFK/Data/fccid/derived/appid_level_data_with_tcbs_prod_categories_test_firm_fccid_flag.dta')
    return apps.fccid.str.lower().drop_duplicates().tolist()

def find_partial_match(input_fccid: str, all_fccids: List[str]) -> List[str]:
    """
    Find FCC IDs that contain the input FCC ID as a substring.
    
    Args:
        input_fccid: String FCC ID to search for
        all_fccids: List of all valid FCC IDs from the official database
        
    Returns:
        List of FCC IDs that contain the input as a substring
    """
    if pd.notnull(input_fccid):
        return [x for x in all_fccids if input_fccid in x]
    else:
        return []

def find_multiple_matches(input_fccid: str, all_fccids: List[str]) -> List[str]:
    """
    Parse and match multiple FCC IDs from a single string.
    
    Args:
        input_fccid: String potentially containing multiple FCC IDs
                     separated by ',' or ';'
        all_fccids: List of all valid FCC IDs from the official database
        
    Returns:
        List of valid FCC IDs found in the input string
    """
    if pd.notnull(input_fccid):
        if ',' in input_fccid:
            candidates = input_fccid.split(', ')
            return [y for y in all_fccids if y in candidates]
        elif ';' in input_fccid:
            candidates = input_fccid.split(';')
            return [y for y in all_fccids if y in candidates]
    return []

def get_closest_match(query: str, choices: List[str], score_cutoff: int = 90) -> Optional[str]:
    """
    Finds the closest match for a query using fuzzy string matching.

    Args:
        query: The string to search for
        choices: A list of strings to search in
        score_cutoff: The minimum similarity score (0-100) to consider a match

    Returns:
        The best matching string if score is above cutoff, otherwise None
    """
    if pd.isnull(query):
        return None
    
    match, score = process.extractOne(query, choices)
    
    if score >= score_cutoff:
        return match
    else:
        return None

def validate_fccid_hierarchical(input_fccid: str, all_fccids: List[str]) -> Tuple[Optional[str], str]:
    """
    Validate an FCC ID using hierarchical matching strategy.
    
    Follows the same process as make_final_fccid_var.py:
    1. Exact match
    2. Partial match (if single result)
    3. Multiple matches parsing
    4. Fuzzy matching (90% threshold)
    
    Args:
        input_fccid: FCC ID to validate
        all_fccids: List of all valid FCC IDs from official database
        
    Returns:
        Tuple of (validated_fccid, match_type)
        match_type can be: 'exact', 'partial', 'multiple', 'fuzzy', 'none'
    """
    if pd.isnull(input_fccid) or input_fccid == '':
        return None, 'none'
    
    # Clean input (same as make_final_fccid_var.py)
    clean_fccid = str(input_fccid).lower().replace('-', '')
    
    # 1. Exact match
    if clean_fccid in all_fccids:
        return clean_fccid, 'exact'
    
    # 2. Partial match (only if single result)
    partial_matches = find_partial_match(clean_fccid, all_fccids)
    if len(partial_matches) == 1:
        return partial_matches[0], 'partial'
    
    # 3. Multiple matches parsing
    multiple_matches = find_multiple_matches(clean_fccid, all_fccids)
    if len(multiple_matches) == 1:
        return multiple_matches[0], 'multiple'
    elif len(multiple_matches) > 1:
        # Return first match if multiple found
        return multiple_matches[0], 'multiple'
    
    # 4. Fuzzy matching
    fuzzy_match = get_closest_match(clean_fccid, all_fccids, score_cutoff=90)
    if fuzzy_match:
        return fuzzy_match, 'fuzzy'
    
    return None, 'none'