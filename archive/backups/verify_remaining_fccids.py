#!/usr/bin/env python3
"""
Script to verify remaining unverified FCC IDs in final_fccid_results_manual.xlsx
"""

import pandas as pd
import os
import sys
from datetime import datetime
import shutil

def main():
    # File paths
    manual_file = 'final_fccid_results_manual.xlsx'
    unverified_csv = 'unverified_fccids.csv'
    verification_results = 'remaining_verification_results.csv'
    
    # Step 1: Create backup
    backup_name = f'final_fccid_results_manual_backup_{datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx'
    print(f"Creating backup: {backup_name}")
    shutil.copy(manual_file, backup_name)
    
    # Step 2: Load data and filter unverified entries
    print(f"\nLoading {manual_file}...")
    df = pd.read_excel(manual_file)
    
    # Filter for unverified entries with FCC IDs
    mask = (df['final_fccid'].notna()) & (df['verification'].isna())
    unverified_df = df[mask].copy()
    
    print(f"\nFound {len(unverified_df)} unverified entries with FCC IDs")
    
    # Step 3: Create CSV for verification
    # Keep only necessary columns for verification
    verification_df = unverified_df[['final_device', 'final_fccid']].copy()
    verification_df.to_csv(unverified_csv, index=False)
    print(f"Created {unverified_csv} with entries to verify")
    
    # Step 4: Show command to run verification
    print("\n" + "="*70)
    print("NEXT STEPS:")
    print("="*70)
    print(f"\n1. Run the verification command:")
    print(f"   python verify_fccid.py --csv {unverified_csv} \\")
    print(f"     --product-col final_device \\")
    print(f"     --fcc-col final_fccid \\")
    print(f"     --output {verification_results}")
    
    print(f"\n2. To test with first 10 entries:")
    print(f"   python verify_fccid.py --csv {unverified_csv} \\")
    print(f"     --product-col final_device \\")
    print(f"     --fcc-col final_fccid \\")
    print(f"     --output test_verification.csv \\")
    print(f"     --limit 10")
    
    print(f"\n3. After verification completes, run:")
    print(f"   python merge_verification_results.py")
    
    print(f"\nNote: Verification of {len(unverified_df)} entries may take several hours.")
    print(f"      The script saves progress every 10 verifications.")
    
if __name__ == "__main__":
    main()