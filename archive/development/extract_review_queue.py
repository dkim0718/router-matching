#!/usr/bin/env python3
"""
Extract the 2893 devices that would be included in the manual review queue.
This replicates the filtering logic from manual_review_tools.py _generate_queue method.
"""

import pandas as pd
import numpy as np
from pathlib import Path

def extract_review_queue():
    """Extract entries that would be included in the manual review queue."""
    
    print("Loading data files...")
    
    # Load the complete results (summary)
    results_df = pd.read_csv('complete_results.csv')
    print(f"Loaded complete results: {len(results_df)} records")
    
    # Load detailed candidates
    detailed_candidates = pd.read_csv('complete_results_detailed_candidates.csv')
    print(f"Loaded detailed candidates: {len(detailed_candidates)} records")
    
    # Start with a copy of results_df for filtering
    filtered_df = results_df.copy()
    initial_count = len(filtered_df)
    print(f"\nStarting with {initial_count} entries")
    
    # Step 1: Filter out entries with ground truth
    ground_truth_indices = detailed_candidates[
        detailed_candidates['is_ground_truth'] == True
    ]['wiki_index'].unique()
    
    filtered_df = filtered_df[~filtered_df['wiki_index'].isin(ground_truth_indices)]
    after_gt_filter = len(filtered_df)
    print(f"After filtering ground truth: {after_gt_filter} entries (removed {initial_count - after_gt_filter})")
    
    # Step 2: Filter out perfect scores (1.0) with only single perfect match
    perfect_score_indices = []
    if 'best_score' in filtered_df.columns:
        # Find entries with perfect scores
        perfect_scores = filtered_df[filtered_df['best_score'] == 1.0]
        print(f"\nFound {len(perfect_scores)} entries with perfect scores")
        
        if len(perfect_scores) > 0:
            # Check each perfect score entry
            for idx, row in perfect_scores.iterrows():
                wiki_idx = row['wiki_index']
                
                # Count perfect score candidates for this wiki entry
                candidates_for_entry = detailed_candidates[
                    detailed_candidates['wiki_index'] == wiki_idx
                ]
                perfect_candidates = candidates_for_entry[
                    candidates_for_entry['ensemble_score'] == 1.0
                ]
                
                # Only skip if there's exactly one perfect match
                if len(perfect_candidates) == 1:
                    perfect_score_indices.append(wiki_idx)
            
            # Filter out single perfect matches
            if perfect_score_indices:
                filtered_df = filtered_df[~filtered_df['wiki_index'].isin(perfect_score_indices)]
                print(f"Filtered out {len(perfect_score_indices)} entries with single perfect scores")
    
    after_perfect_filter = len(filtered_df)
    print(f"After filtering single perfect matches: {after_perfect_filter} entries")
    
    # Step 3: Remove duplicate FCC IDs - keep the highest scoring entry for each FCC ID
    if 'best_fcc_id' in filtered_df.columns:
        # Sort by score first to ensure we keep the highest scoring duplicate
        filtered_df = filtered_df.sort_values('best_score', ascending=False)
        
        # Count duplicates before removal
        before_dedup = len(filtered_df)
        duplicate_fccids = filtered_df[filtered_df.duplicated(subset=['best_fcc_id'], keep=False)]
        unique_duplicate_fccids = duplicate_fccids['best_fcc_id'].unique()
        
        # Remove duplicates, keeping the first (highest scoring) entry for each FCC ID
        filtered_df = filtered_df.drop_duplicates(subset=['best_fcc_id'], keep='first')
        after_dedup = len(filtered_df)
        
        if before_dedup > after_dedup:
            print(f"\nRemoved {before_dedup - after_dedup} duplicate FCC IDs")
            print(f"({len(unique_duplicate_fccids)} unique FCC IDs had duplicates)")
    
    # Sort by best_score in descending order (as done in the original)
    filtered_df = filtered_df.sort_values('best_score', ascending=False)
    
    print(f"\nFinal review queue contains {len(filtered_df)} entries")
    
    # Save to CSV
    output_file = "manual_review_queue_2893.csv"
    filtered_df.to_csv(output_file, index=False)
    print(f"\nSaved {len(filtered_df)} entries to {output_file}")
    
    # Print some statistics
    print("\nQueue Statistics:")
    print(f"Score distribution:")
    print(f"  Perfect scores (1.0): {(filtered_df['best_score'] == 1.0).sum()}")
    print(f"  High scores (0.8-1.0): {((filtered_df['best_score'] >= 0.8) & (filtered_df['best_score'] < 1.0)).sum()}")
    print(f"  Medium scores (0.5-0.8): {((filtered_df['best_score'] >= 0.5) & (filtered_df['best_score'] < 0.8)).sum()}")
    print(f"  Low scores (<0.5): {(filtered_df['best_score'] < 0.5).sum()}")
    
    return filtered_df


if __name__ == "__main__":
    extract_review_queue()