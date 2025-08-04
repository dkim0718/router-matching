#!/usr/bin/env python3
"""
Extract rows with fccids_found_clean but no correct_fccid_validated for verification
"""

import pandas as pd
import os
from datetime import datetime

def main():
    # Read the Excel file
    print("Reading final_fccid_results_manual.xlsx...")
    df = pd.read_excel('final_fccid_results_manual.xlsx')
    
    # Filter rows that need verification
    mask = df['fccids_found_clean'].notna() & df['correct_fccid_validated'].isna()
    need_verification = df[mask].copy()
    
    print(f"\nFound {len(need_verification)} rows with fccids_found_clean but no correct_fccid_validated")
    
    # Analyze the data
    print("\nBreakdown of rows needing verification:")
    print(f"- Already have verification status: {need_verification['verification'].notna().sum()}")
    print(f"- verification=CORRECT: {(need_verification['verification'] == 'CORRECT').sum()}")
    print(f"- verification=INCORRECT: {(need_verification['verification'] == 'INCORRECT').sum()}")
    print(f"- verification=UNCERTAIN: {(need_verification['verification'] == 'UNCERTAIN').sum()}")
    print(f"- No verification status: {need_verification['verification'].isna().sum()}")
    
    # Create CSV for verification
    verification_df = pd.DataFrame({
        'final_device': need_verification['final_device'],
        'fccids_found_clean': need_verification['fccids_found_clean']
    })
    
    # Remove any duplicates
    original_count = len(verification_df)
    verification_df = verification_df.drop_duplicates()
    if original_count != len(verification_df):
        print(f"\nRemoved {original_count - len(verification_df)} duplicate entries")
    
    # Save to CSV
    output_file = 'fccids_to_verify.csv'
    verification_df.to_csv(output_file, index=False)
    print(f"\nSaved {len(verification_df)} unique entries to {output_file}")
    
    # Show sample
    print("\nFirst 10 entries:")
    print(verification_df.head(10).to_string())
    
    # Create backup of Excel file
    backup_name = f"backup_final_fccid_results_manual_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    backup_path = os.path.join('archive/backups', backup_name)
    
    # Ensure backup directory exists
    os.makedirs('archive/backups', exist_ok=True)
    
    # Copy file to backup
    df.to_excel(backup_path, index=False)
    print(f"\nCreated backup: {backup_path}")
    
    # Show command to run verification
    print("\nTo verify these FCC IDs, run:")
    print("python verify_fccid.py --csv fccids_to_verify.csv \\")
    print("  --product-col final_device \\")
    print("  --fcc-col fccids_found_clean \\")
    print("  --output fccids_verification_results.csv \\")
    print("  --delay 0.7")

if __name__ == "__main__":
    main()