# CLAUDE.md

Entity resolution between WiFi router data (Wikipedia) and FCC records using BM25 → Hybrid/FAISS/Ensemble reranking. Ensemble achieves 41.5% top-1 accuracy.

## Essential Workflow Overview

**Input Datasets**:
- Wikipedia router data (5,977 entries) → `CONFIG['WIKI_PATH']`
- FCC database → `CONFIG['FCC_PATH']` 
- Elasticsearch index (`fcc_apps_clean`) for BM25 search

**Core Pipeline**:
1. **Router Matching**: `generate_complete_results()` → `complete_results.csv` + detailed candidates
2. **FCC ID Collection**: `search_fccid.py` → API search → `fccid_results.csv`
3. **Consolidation**: `make_final_fccid_var.py` → `final_fccid_results.xlsx` (~4,568 devices)
4. **Verification**: `verify_fccid.py` (with resume) → `remaining_verification_results.csv`
5. **Merging**: `merge_verification_results.py` → updated `final_fccid_results_manual.xlsx`

**Essential Scripts**: `router_utils.py`, `search_fccid.py`, `make_final_fccid_var.py`, `verify_fccid.py`, `verify_remaining_fccids.py`, `merge_verification_results.py`, `fcc_validation_utils.py`

**Key Outputs**: `final_fccid_results_manual.xlsx` (master dataset), `remaining_verification_results.csv` (verification progress)

## Structure & Config
**Core files**: 
- `router_utils.py` (pipeline functions)
- `router_matching_clean.ipynb` (development interface) 
- `search_fccid.py` (FCC ID data collection via Perplexity API)
- `make_final_fccid_var.py` (FCC ID matching and consolidation)
- `verify_fccid.py` (FCC ID verification via Perplexity API)
- `consolidation.py` + `consolidation_workflow.py` (production consolidation)
- `validation_workflow.py` (quality validation)
- `monitoring_system.py` (production monitoring)

**Setup**: Copy `.env.example` to `.env`, set `ES_PASSWORD` and `PERPLEXITY_API_KEY`

## Key Functions (`router_utils.py`)
- `load_and_preprocess_data()`: Load wiki/FCC data
- `generate_complete_results()`: Process all 5,977 entries → dual output (summary + detailed candidates)
- Reranking: `hybrid_rerank()`, `faiss_rerank()`, `ensemble_rerank()`
- `SimpleEmbeddingCache`: Persistent caching (set `verbose=False` for quiet mode)

**Dependencies**: elasticsearch, sentence-transformers, rapidfuzz, faiss-cpu, pandas, requests, python-dotenv, thefuzz

## Quick Start
```python
from router_utils import *
wiki, fcc = load_and_preprocess_data(CONFIG['WIKI_PATH'], CONFIG['FCC_PATH'])
embedding_cache = SimpleEmbeddingCache(verbose=False)
es_client = setup_elasticsearch_client(CONFIG['ES_HOST'], CONFIG['ES_USER'], ES_PASSWORD)

# Process all entries (creates dual output files)
generate_complete_results(wiki, es_client, embedding_cache, "results.csv")
# → results.csv + results_detailed_candidates.csv

# Generate analysis datasets
generate_analysis_datasets(wiki, es_client, embedding_cache, "analysis_data")
```

## Workflow for Creating final_fccid_results.xlsx

### Stage 1: Initial Router Matching Pipeline
1. **Development Interface**: `router_matching_clean.ipynb` - Interactive development and testing
2. **Core Processing**: `router_utils.py` functions with `embeddings.pkl` cache
3. **Production Pipeline**: `generate_complete_results()` → creates:
   - `complete_results.csv` (summary results with best matches)
   - `complete_results_detailed_candidates.csv` (detailed candidate information)

### Stage 2: FCC ID Collection for Unmatched Devices
4. **Device List Creation**: `device_names.txt` - List of device names for FCC ID search (using devices in `complete_results.csv` without ground truth labels, and with scores less than 1.0)
5. **API Collection**: `search_fccid.py` - Uses Perplexity API to search FCC IDs
   - Queries each device from `device_names.txt`
   - Saves individual results to `facts/` directory as `.txt` and `_raw.json` files
6. **Results Parsing**: `parse_fccid_results.py` - Consolidates `facts/` files into `fccid_results.csv`

### Stage 3: FCC ID Matching and Consolidation
7. **Final Matching**: `make_final_fccid_var.py` - Creates `final_fccid_results.xlsx`
   - Merges `complete_results.csv` (high-confidence matches) with `fccid_results.csv` (API results)
   - Applies hierarchical matching strategy against official FCC database
   - Outputs ~4,568 matched devices with consolidated FCC IDs
   - Column names: `final_device` (product name), `final_fccid` (consolidated FCC ID)

### Stage 4: Verification of Results
8. **FCC ID Verification**: `verify_fccid.py` - Verifies correctness of matched FCC IDs
   - Uses Perplexity API to check if FCC IDs are correct for products
   - **Enhanced with resume capability**: Automatically skips already verified entries
   - **Error retry**: Re-verifies ERROR entries while preserving successful results
   - Can verify single pairs or batch process from CSV
   - Returns verification status (CORRECT/INCORRECT/UNCERTAIN/ERROR) with confidence levels

9. **Verification Preparation**: `verify_remaining_fccids.py` - Prepares unverified entries for batch verification
   - Creates backup of manual results file
   - Extracts unverified entries that need verification
   - Shows commands to run for verification

10. **Results Merging**: `merge_verification_results.py` - Merges verification results back to Excel
    - Updates `final_fccid_results_manual.xlsx` with verification data
    - **Enhanced with correct_fccid validation**: Validates `correct_fccid` values against official FCC database
    - Uses same hierarchical matching as consolidation: exact → partial → multiple → fuzzy (90%)
    - Adds `correct_fccid_validated` and `correct_fccid_match_type` columns
    - Preserves all original data while adding verification columns
    - Creates new file to avoid overwriting original

### Optional: Quality Assurance (Not Required for final_fccid_results.xlsx)
- **Consolidation**: `consolidation_workflow.py` (combine automated + manual results)
- **Validation**: `validation_workflow.py` (quality assessment)
- **Monitoring**: `monitoring_system.py` (production tracking)

## FCC ID Collection and Matching

### Step 1: FCC ID Collection (`search_fccid.py`)
Uses Perplexity API to search for FCC IDs for unmatched router devices.

```bash
# Search for specific device
python search_fccid.py "Linksys WRT54G"

# Process all devices from file
python search_fccid.py --all
```

**Prerequisites**: 
- Set `PERPLEXITY_API_KEY` in `.env`
- Create `device_names.txt` with device names (one per line)

### Step 2: FCC ID Matching (`make_final_fccid_var.py`)
Consolidates FCC IDs using hierarchical matching strategy:

1. **Exact matches**: Direct string matching against FCC database
2. **Partial matches**: Substring matching for single results  
3. **Multiple matches**: Parse comma/semicolon-separated FCC IDs
4. **Manual corrections**: Hardcoded mappings for edge cases
5. **Fuzzy matching**: String similarity (90% threshold)

**Input files**:
- `fccid_results.csv` (from search_fccid.py)
- `complete_results.csv` (from router matching pipeline)
- FCC database (Stata file)

**Output**: `final_fccid_results.xlsx` with ~4,568 matched devices

### Step 3: FCC ID Verification (`verify_fccid.py`)
Verifies if matched FCC IDs are correct using Perplexity API. **Enhanced with automatic resume capability**.

```bash
# Prepare unverified entries (creates backup + filtered CSV)
python verify_remaining_fccids.py

# Verify single device-FCC ID pair
python verify_fccid.py "Agere ORiNOCO AP-2000 AE" "imrwlpce508a"

# Batch verify from unverified entries (with resume capability)
python verify_fccid.py --csv unverified_fccids.csv \
  --product-col final_device \
  --fcc-col final_fccid \
  --output remaining_verification_results.csv \
  --delay 0.7

# Test with limited rows
python verify_fccid.py --csv unverified_fccids.csv \
  --product-col final_device \
  --fcc-col final_fccid \
  --output test_verification.csv \
  --limit 10

# Merge results back to Excel
python merge_verification_results.py
```

**Enhanced Features**:
- **Automatic Resume**: Skips already verified entries when restarted
- **Error Retry**: Re-verifies ERROR entries while preserving successful results
- **Progress Tracking**: Shows total progress including already verified entries
- **Backup Creation**: Automatically creates backups before major operations

**Output columns**:
- `product_name`: Device name
- `input_fccid`: FCC ID that was verified
- `verification`: CORRECT/INCORRECT/UNCERTAIN/ERROR
- `confidence`: HIGH/MEDIUM/LOW
- `explanation`: Reasoning for the verification result
- `correct_fccid`: The correct FCC ID if known
- `correct_fccid_validated`: Official FCC database validated version of `correct_fccid`
- `correct_fccid_match_type`: Validation method used (exact/partial/multiple/fuzzy/none)
- `sources`: Sources used for verification

**Note**: Script saves progress every 10 verifications and automatically resumes from where it left off if interrupted.

## Repository Structure

### Core Working Files
- `router_utils.py`, `search_fccid.py`, `verify_fccid.py`, `make_final_fccid_var.py` - Core pipeline
- `merge_verification_results.py`, `verify_remaining_fccids.py` - Enhanced verification workflow
- `fcc_validation_utils.py` - Shared FCC database validation functions
- `final_fccid_results_manual.xlsx` - Master consolidated dataset
- `remaining_verification_results.csv` - Current verification results
- `embeddings.pkl` - Embedding cache

### Archive Structure
Non-essential files are organized in `archive/` to keep the working directory clean:

```
archive/
├── facts/           # Raw API results (8,000+ .txt/.json files from search_fccid.py)
├── backups/         # Backup .xlsx files and Excel temp files
├── development/     # Development notebooks, experimental scripts
├── logs/            # Log files from various operations
└── README.md        # Documentation of archived contents
```

**Note**: All data is preserved - the `facts/` directory contains raw API results that have been consolidated into `fccid_results.csv`.

# Using Gemini CLI for Large Codebase Analysis

When analyzing large codebases or multiple files that might exceed context limits, use the Gemini CLI with its massive
context window. Use `gemini -p` to leverage Google Gemini's large context capacity.

## File and Directory Inclusion Syntax

Use the `@` syntax to include files and directories in your Gemini prompts. The paths should be relative to WHERE you run the
  gemini command:

### Examples:

**Single file analysis:**
gemini -p "@src/main.py Explain this file's purpose and structure"

Multiple files:
gemini -p "@package.json @src/index.js Analyze the dependencies used in the code"

Entire directory:
gemini -p "@src/ Summarize the architecture of this codebase"

Multiple directories:
gemini -p "@src/ @tests/ Analyze test coverage for the source code"

Current directory and subdirectories:
gemini -p "@./ Give me an overview of this entire project"

# Or use --all_files flag:
gemini --all_files -p "Analyze the project structure and dependencies"

Implementation Verification Examples

Check if a feature is implemented:
gemini -p "@src/ @lib/ Has dark mode been implemented in this codebase? Show me the relevant files and functions"

Verify authentication implementation:
gemini -p "@src/ @middleware/ Is JWT authentication implemented? List all auth-related endpoints and middleware"

Check for specific patterns:
gemini -p "@src/ Are there any React hooks that handle WebSocket connections? List them with file paths"

Verify error handling:
gemini -p "@src/ @api/ Is proper error handling implemented for all API endpoints? Show examples of try-catch blocks"

Check for rate limiting:
gemini -p "@backend/ @middleware/ Is rate limiting implemented for the API? Show the implementation details"

Verify caching strategy:
gemini -p "@src/ @lib/ @services/ Is Redis caching implemented? List all cache-related functions and their usage"

Check for specific security measures:
gemini -p "@src/ @api/ Are SQL injection protections implemented? Show how user inputs are sanitized"

Verify test coverage for features:
gemini -p "@src/payment/ @tests/ Is the payment processing module fully tested? List all test cases"

When to Use Gemini CLI

Use gemini -p when:
- Analyzing entire codebases or large directories
- Comparing multiple large files
- Need to understand project-wide patterns or architecture
- Current context window is insufficient for the task
- Working with files totaling more than 100KB
- Verifying if specific features, patterns, or security measures are implemented
- Checking for the presence of certain coding patterns across the entire codebase

Important Notes

- Paths in @ syntax are relative to your current working directory when invoking gemini
- The CLI will include file contents directly in the context
- No need for --yolo flag for read-only analysis
- Gemini's context window can handle entire codebases that would overflow Claude's context
- When checking implementations, be specific about what you're looking for to get accurate results