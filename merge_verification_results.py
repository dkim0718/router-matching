#!/usr/bin/env python3
"""
Script to merge verification results back into final_fccid_results_manual.xlsx
"""

import pandas as pd
import os
import sys
from datetime import datetime
from fcc_validation_utils import load_fcc_database, validate_fccid_hierarchical

def main():
    # File paths
    manual_file = 'final_fccid_results_manual.xlsx'
    verification_results = 'remaining_verification_results.csv'
    output_file = 'final_fccid_results_manual_updated.xlsx'
    
    # Check if verification results exist
    if not os.path.exists(verification_results):
        print(f"Error: {verification_results} not found!")
        print("Please run the verification command first.")
        sys.exit(1)
    
    # Load the files
    print(f"Loading {manual_file}...")
    manual_df = pd.read_excel(manual_file)
    
    print(f"Loading {verification_results}...")
    verification_df = pd.read_csv(verification_results)
    
    # Print statistics
    print(f"\nOriginal file: {len(manual_df)} rows")
    print(f"Verification results: {len(verification_df)} rows")
    
    # Create a mapping of (device, fccid) -> verification results
    verification_map = {}
    for _, row in verification_df.iterrows():
        key = (row['product_name'], row['input_fccid'])
        verification_map[key] = {
            'verification': row['verification'],
            'confidence': row['confidence'],
            'explanation': row['explanation'],
            'correct_fccid': row['correct_fccid'],
            'sources': row['sources'],
            'timestamp': row['timestamp']
        }
    
    # Validate correct_fccid values against official FCC database
    print("Loading FCC database for correct_fccid validation...")
    try:
        all_fccids = load_fcc_database()
        print(f"Loaded {len(all_fccids)} FCC IDs from official database")
        
        # Validate correct_fccid for entries where it exists and differs from input_fccid
        correct_fccids_to_validate = []
        for key, ver_data in verification_map.items():
            correct_fccid = ver_data['correct_fccid']
            input_fccid = key[1]  # input_fccid from the key tuple
            if (pd.notna(correct_fccid) and correct_fccid != '' and 
                correct_fccid != input_fccid):
                correct_fccids_to_validate.append((key, correct_fccid))
        
        print(f"Validating {len(correct_fccids_to_validate)} correct_fccid values...")
        
        # Initialize validation columns for all entries
        for key in verification_map:
            verification_map[key]['correct_fccid_validated'] = None
            verification_map[key]['correct_fccid_match_type'] = None
        
        # Add validation results to verification_map
        validated_count = 0
        for (key, correct_fccid) in correct_fccids_to_validate:
            validated_fccid, match_type = validate_fccid_hierarchical(correct_fccid, all_fccids)
            verification_map[key]['correct_fccid_validated'] = validated_fccid
            verification_map[key]['correct_fccid_match_type'] = match_type
            if validated_fccid:
                validated_count += 1
        
        print(f"Successfully validated {validated_count}/{len(correct_fccids_to_validate)} correct_fccid values")
        
    except Exception as e:
        print(f"Warning: Could not load FCC database for validation: {e}")
        print("Proceeding without correct_fccid validation...")
        # Add placeholder columns to maintain consistency
        for key in verification_map:
            verification_map[key]['correct_fccid_validated'] = None
            verification_map[key]['correct_fccid_match_type'] = None
    
    # Update the manual dataframe
    updated = 0
    for idx, row in manual_df.iterrows():
        if pd.notna(row['final_fccid']) and pd.isna(row['verification']):
            key = (row['final_device'], row['final_fccid'])
            if key in verification_map:
                ver_data = verification_map[key]
                manual_df.at[idx, 'verification'] = ver_data['verification']
                manual_df.at[idx, 'confidence'] = ver_data['confidence']
                manual_df.at[idx, 'explanation'] = ver_data['explanation']
                manual_df.at[idx, 'correct_fccid'] = ver_data['correct_fccid']
                manual_df.at[idx, 'correct_fccid_validated'] = ver_data['correct_fccid_validated']
                manual_df.at[idx, 'correct_fccid_match_type'] = ver_data['correct_fccid_match_type']
                manual_df.at[idx, 'sources_veri'] = ver_data['sources']
                manual_df.at[idx, 'timestamp'] = ver_data['timestamp']
                updated += 1
    
    print(f"\nUpdated {updated} rows with verification results")
    
    # Save the updated file
    manual_df.to_excel(output_file, index=False)
    print(f"\nSaved updated results to: {output_file}")
    
    # Print verification summary
    print("\nVerification Summary:")
    print(manual_df['verification'].value_counts(dropna=False))
    
    # Show examples of incorrect matches
    incorrect = manual_df[manual_df['verification'] == 'INCORRECT']
    if not incorrect.empty:
        print(f"\n{len(incorrect)} incorrect matches found. Examples:")
        for _, row in incorrect.head(10).iterrows():
            correct_fccid = row.get('correct_fccid', 'N/A')
            validated = row.get('correct_fccid_validated', 'N/A')
            match_type = row.get('correct_fccid_match_type', 'N/A')
            if validated and validated != 'N/A':
                print(f"  {row['final_device']}: {row['final_fccid']} → {correct_fccid} (validated: {validated}, {match_type})")
            else:
                print(f"  {row['final_device']}: {row['final_fccid']} → {correct_fccid}")
    
    # Show correct_fccid validation summary
    if 'correct_fccid_validated' in manual_df.columns:
        validated_correct = manual_df[pd.notna(manual_df['correct_fccid_validated'])]
        if not validated_correct.empty:
            print(f"\nCorrect FCC ID Validation Summary:")
            print(f"  Total correct_fccid values validated: {len(validated_correct)}")
            print("  Match types:")
            match_type_counts = validated_correct['correct_fccid_match_type'].value_counts()
            for match_type, count in match_type_counts.items():
                print(f"    {match_type}: {count}")
    
    print(f"\nTo replace the original file, run:")
    print(f"  mv {output_file} {manual_file}")

if __name__ == "__main__":
    main()