"""
FCC ID Matching and Consolidation Script

This script processes router device FCC IDs from multiple sources to create a comprehensive 
mapping of devices to their official FCC IDs. It consolidates data from:
- Perplexity API results (containing FCC ID search results)
- Existing high-confidence matches from the router matching pipeline
- Official FCC database (Stata file)

The matching process follows a hierarchical strategy:
1. Exact matches: Direct string matching against FCC database
2. Partial matches: Substring matching for single results
3. Multiple matches: Parsing comma/semicolon-separated FCC IDs
4. Manual corrections: Hardcoded mappings for known edge cases
5. Fuzzy matching: String similarity matching (90% threshold) for remaining items

Input Files:
- ./fccid_results.csv: Raw Perplexity API results with FCC ID searches
  Required columns: fccids_found, final_device
  
- ./complete_results.csv: Router matching pipeline results
  Required columns: final_device, fccid_final, best_fcc_id, has_ground_truth, best_score
  
- /Users/dyk/Dropbox/.../appid_level_data_*.dta: Official FCC database
  Required columns: fccid

Output:
- ./final_fccid_results.xlsx: Consolidated results with 'final_fccid' column
  Contains ~4,568 matched devices and ~1,397 unmatched devices

Dependencies:
- pandas, numpy, tqdm, thefuzz
"""

import pandas as pd 
import numpy as np
from tqdm import tqdm
df = pd.read_csv('./fccid_results.csv')
# We performed a bunch of API calls on perplexity to find the FCCID for each device.
# The results contain a lot of text so we are going to clean some of this up.

# Step 1: Clean Perplexity API results by removing negative responses 
df['fccids_found_clean'] = df.fccids_found
df.loc[df.fccids_found.str.lower().str.contains('not',na=False),'fccids_found_clean'] = np.nan
df.loc[df.fccids_found.str.lower().str.contains('none',na=False),'fccids_found_clean'] = np.nan
df.loc[df.fccids_found.str.lower().str.contains('no ',na=False),'fccids_found_clean'] = np.nan
df.loc[df.fccids_found.str.lower().str.contains('unable',na=False),'fccids_found_clean'] = np.nan
df['fccids_found_clean'] = df.fccids_found_clean.str.lower().str.replace('-','')

# Step 2: Merge with existing high-confidence matches from router matching pipeline 
# Include devices with perfect match scores (1.0) or ground truth FCC IDs
complete = pd.read_csv('./complete_results.csv')
complete = complete.loc[(complete.best_score==1)|(complete.has_ground_truth==True),['final_device','fccid_final','best_fcc_id','has_ground_truth']].drop_duplicates().reset_index(drop=True)
results = complete.merge(df,on='final_device',how='outer')
results.loc[results.fccids_found_clean.isna(),'fccids_found_clean'] = results.loc[results.fccids_found_clean.isna(),'best_fcc_id']

# Step 3: Match cleaned FCC IDs against official FCC database
# Load official FCC database from Stata file containing all valid FCC IDs 
apps = pd.read_stata('/Users/dyk/Dropbox/Routers Project - GFK/Data/fccid/derived/appid_level_data_with_tcbs_prod_categories_test_firm_fccid_flag.dta')
all_fccids = apps.fccid.str.lower().drop_duplicates().tolist()

def find_partial_match(input_fccid,all_fccids):
    """
    Find FCC IDs that contain the input FCC ID as a substring.
    
    This function is used when exact matching fails, to catch cases where the 
    Perplexity result might be a partial FCC ID or missing prefixes/suffixes.
    
    Args:
        input_fccid: String FCC ID to search for (from Perplexity results)
        all_fccids: List of all valid FCC IDs from the official database
        
    Returns:
        List of FCC IDs that contain the input as a substring
    """
    if pd.notnull(input_fccid):
        return [x for x in all_fccids if input_fccid in x]
    else:
        return []

results['exact_fccid_matches'] = [[y for y in all_fccids if x==y] for x in tqdm(results.fccids_found_clean.tolist())]
results['partial_fccid_matches'] = [find_partial_match(x,all_fccids) for x in tqdm(results.fccids_found_clean.tolist())]

# Step 3.2: Handle cases where Perplexity returned multiple FCC IDs
# Process ~621 devices where Perplexity found multiple potential FCC IDs 
def find_multiple_matches(input_fccid,all_fccids):
    """
    Parse and match multiple FCC IDs from a single string.
    
    When Perplexity returns multiple potential FCC IDs in one response
    (separated by commas or semicolons), this function extracts and 
    validates each one against the official database.
    
    Args:
        input_fccid: String potentially containing multiple FCC IDs
                     separated by ',' or ';' (from Perplexity results)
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
    else:
        return []
results['multiple_fccid_matches'] = [find_multiple_matches(x,all_fccids) for x in tqdm(results.fccids_found_clean.tolist())]

# Step 3.3: Apply fuzzy string matching for remaining unmatched items
# Process ~300 devices with FCC IDs that don't exactly match the database 
from thefuzz import process
def get_closest_match(query, choices, score_cutoff=90):
    """
    Finds the closest match for a query in a list of choices using fuzzywuzzy.

    Args:
        query (str): The string to search for.
        choices (list): A list of strings to search in.
        score_cutoff (int): The minimum similarity score (0-100) to consider a match.

    Returns:
        str: The best matching string from the choices if the score is above the cutoff, otherwise None.
    """
    if pd.isnull(query):
        return None
    
    match, score = process.extractOne(query, choices)
    
    if score >= score_cutoff:
        return match
    else:
        return None


# Step 4: Consolidate all matches into 'final_fccid' column using priority order

# Priority 1: Use exact matches when available
results.loc[results.exact_fccid_matches.str.len()>0,'final_fccid'] = results.loc[results.exact_fccid_matches.str.len()>0,'exact_fccid_matches'].str[0]
# Priority 2: Use partial matches if unique (no ambiguity) 
results.loc[(results.exact_fccid_matches.str.len()==0)&(results.partial_fccid_matches.str.len()==1),'final_fccid'] = results.loc[(results.exact_fccid_matches.str.len()==0)&(results.partial_fccid_matches.str.len()==1),'partial_fccid_matches'].str[0]
# Manual investigation of devices with multiple partial matches
# In [164]: results.loc[(results.exact_fccid_matches.str.len()==0)&(results.partial_fccid_matches.str.len()>1)]

# Manual mappings for devices that couldn't be automatically matched
# These were verified through manual research when automated matching failed
manual_matches = {
    'AboCom AR7522':'MQ4AU7212',
    'Anker Uspeed Dual Band Router 600Mbps':'V7TN6',
    'DQ Technology VisionNet W202':'PWVW202ER',
    'Linksys WRT54GS v4':'Q87WT54GV40',
    'Netgear DG834G v1':'PY3DG834GT',
    'Paradyne 6381-A3-200':np.nan,  # No FCC ID found for this device
    'Senao / EnGenius EOC-5510':np.nan,  # No FCC ID found for this device
    'TP-Link TL-WR841N(D) v12':'KA2IR505A1',
    'Ubiquiti NanoBridge M3':'swxm365p',  # Both Ubiquiti devices share this FCC ID
    'Ubiquiti NanoStation M3':'swxm365p',
}
results.loc[results.final_device.isin(manual_matches.keys()),'final_fccid'] = results.loc[results.final_device.isin(manual_matches.keys()),'final_device'].map(manual_matches)

# Priority 3: For multiple matches, use first FCC ID (typically most relevant)
results.loc[results.multiple_fccid_matches.str.len()>0,'final_fccid'] = results.loc[results.multiple_fccid_matches.str.len()>0,'multiple_fccid_matches'].str[0]


# Step 4.1: Apply fuzzy matching to remaining unmatched devices
results.loc[results.final_fccid.isnull()&results.fccids_found_clean.notnull()]
results.loc[results.final_fccid.isnull()&results.fccids_found_clean.notnull(),'fuzzy_matches'] = [get_closest_match(x,all_fccids,score_cutoff=90) for x in tqdm(results.loc[results.final_fccid.isnull()&results.fccids_found_clean.notnull(),'fccids_found_clean'].tolist())]
results.loc[results.fuzzy_matches.notnull(),'final_fccid'] = results.loc[results.fuzzy_matches.notnull(),'fuzzy_matches']

# Step 5: Validate final matching results
# Display matching statistics: ~4,568 devices matched, ~1,397 unmatched
results.final_fccid.isnull().value_counts()
# Identify devices where Perplexity found FCC IDs but matching failed (~237 devices)
results.loc[results.final_fccid.isnull()&results.fccids_found_clean.notnull()] 

# Step 6: Export consolidated results to Excel file



results.to_excel('./final_fccid_results.xlsx',index=False)