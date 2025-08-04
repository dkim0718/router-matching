#!/usr/bin/env python3
"""
Script to merge FCC ID verification results from fccids_found_clean back into final_fccid_results_manual.xlsx
"""

import pandas as pd
import os
import sys
from datetime import datetime
from fcc_validation_utils import load_fcc_database, validate_fccid_hierarchical

def main():
    # File paths
    manual_file = 'final_fccid_results_manual.xlsx'
    verification_results = 'fccids_verification_results.csv'
    output_file = 'final_fccid_results_manual_with_fccids_validated.xlsx'
    
    # Check if verification results exist
    if not os.path.exists(verification_results):
        print(f"Error: {verification_results} not found!")
        print("Please run the verification command first.")
        sys.exit(1)
    
    # Load the files
    print(f"Loading {manual_file}...")
    manual_df = pd.read_excel(manual_file)
    original_count = len(manual_df)
    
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
    
    # Load FCC database for validation
    print("\nLoading FCC database for validation...")
    try:
        all_fccids = load_fcc_database()
        print(f"Loaded {len(all_fccids)} FCC IDs from official database")
    except Exception as e:
        print(f"Error loading FCC database: {e}")
        print("Continuing without validation...")
        all_fccids = None
    
    # Track updates
    updated_count = 0
    validation_results = {
        'exact': 0,
        'partial': 0,
        'multiple': 0,
        'fuzzy': 0,
        'none': 0,
        'error': 0
    }
    
    # Update the manual dataframe
    for idx, row in manual_df.iterrows():
        # Check if this row needs updating (has fccids_found_clean but no correct_fccid_validated)
        if pd.notna(row['fccids_found_clean']) and pd.isna(row['correct_fccid_validated']):
            key = (row['final_device'], row['fccids_found_clean'])
            
            if key in verification_map:
                ver_data = verification_map[key]
                
                # Determine which FCC ID to validate
                fccid_to_validate = None
                
                if ver_data['verification'] == 'CORRECT':
                    # If verified as correct, use the input FCC ID
                    fccid_to_validate = row['fccids_found_clean']
                elif ver_data['verification'] == 'INCORRECT' and pd.notna(ver_data['correct_fccid']) and ver_data['correct_fccid'] != 'N/A':
                    # If incorrect but we have the correct FCC ID, use that
                    fccid_to_validate = ver_data['correct_fccid']
                elif pd.notna(ver_data['correct_fccid']) and ver_data['correct_fccid'] != 'N/A':
                    # For uncertain cases with a suggested correct FCC ID
                    fccid_to_validate = ver_data['correct_fccid']
                else:
                    # No valid FCC ID to validate
                    fccid_to_validate = None
                
                # Validate the FCC ID if we have one and the database is loaded
                if fccid_to_validate and all_fccids:
                    try:
                        validated_fccid, match_type = validate_fccid_hierarchical(fccid_to_validate, all_fccids)
                        if validated_fccid:
                            manual_df.at[idx, 'correct_fccid_validated'] = validated_fccid
                            manual_df.at[idx, 'correct_fccid_match_type'] = match_type
                            validation_results[match_type] += 1
                            updated_count += 1
                        else:
                            validation_results['none'] += 1
                    except Exception as e:
                        print(f"Error validating FCC ID {fccid_to_validate}: {e}")
                        validation_results['error'] += 1
                elif fccid_to_validate and not all_fccids:
                    # If we don't have the database, just copy the FCC ID
                    manual_df.at[idx, 'correct_fccid_validated'] = fccid_to_validate
                    manual_df.at[idx, 'correct_fccid_match_type'] = 'not_validated'
                    updated_count += 1
    
    # Save the updated dataframe
    print(f"\nSaving updated file to {output_file}...")
    manual_df.to_excel(output_file, index=False)
    
    # Verify the file was saved correctly
    if os.path.exists(output_file):
        saved_df = pd.read_excel(output_file)
        if len(saved_df) == original_count:
            print(f"Successfully saved {len(saved_df)} rows")
        else:
            print(f"WARNING: Row count changed from {original_count} to {len(saved_df)}")
    
    # Print summary
    print(f"\nUpdate Summary:")
    print(f"Total rows updated: {updated_count}")
    print(f"\nValidation breakdown:")
    for match_type, count in validation_results.items():
        if count > 0:
            print(f"  {match_type}: {count}")
    
    # Check how many still need validation
    final_df = pd.read_excel(output_file)
    still_need = (final_df['fccids_found_clean'].notna() & final_df['correct_fccid_validated'].isna()).sum()
    print(f"\nRows still needing validation: {still_need}")
    
    print(f"\nOutput saved to: {output_file}")

if __name__ == "__main__":
    main()