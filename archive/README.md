# Archive Directory

This directory contains files that are not essential for daily operations but are preserved for reference and potential future use.

## Directory Structure

### `facts/`
Contains 8,057 raw API result files from `search_fccid.py`:
- 4,028 `.txt` files with formatted search results
- 4,029 `.json` files with raw API responses
- **Purpose**: Original search results for each device
- **Status**: Data consolidated into `fccid_results.csv`
- **Safe to remove**: Yes, but kept for audit trail

### `backups/`
Contains backup and duplicate files:
- Excel backup files (`final_fccid_results_manual_backup_*.xlsx`)
- Excel temporary files (`~$*.xlsx`)
- Duplicate copies of results files
- **Purpose**: Safety copies during development
- **Status**: Superseded by current working files

### `development/`
Contains development and experimental files:
- `analysis_data/` - Evaluation datasets for router matching validation (5,977 entries processed 2025-07-01)
- `manual_annotations/` - Manual review session data from July 2024 
- `templates/` - HTML templates for optional web review interface
- Jupyter notebooks for manual examination and review interfaces
- Test scripts and experimental matching code
- Web interfaces and review tools
- **Purpose**: Development and experimentation
- **Status**: Functionality incorporated into main pipeline or deprecated

### `logs/`
Contains log files from various operations:
- `fccid_collector_bot.log` - Search operation logs
- `fccid_verification.log` - Verification operation logs
- **Purpose**: Debugging and monitoring
- **Status**: Historical reference

## Archived Date
Archived on: 2025-07-31

## Restoration
To restore any archived files:
1. Copy files from appropriate archive subdirectory back to root
2. Update any path references in code if needed
3. Check CLAUDE.md for current workflow requirements