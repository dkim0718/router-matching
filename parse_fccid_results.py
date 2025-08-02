import os 
import json
import argparse
from pandas import DataFrame
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

def parse_fccid_results(files_dir):
    logger.info(f"Starting to parse files in directory: {files_dir}")
    
    files_to_parse = [x for x in os.listdir(files_dir) if x.endswith('.txt')]
    logger.info(f"Found {len(files_to_parse)} .txt files to process")
    
    results = []
    failed_files = []
    
    for file in files_to_parse:
        try:
            result = parse_file(files_dir + '/' + file)
            if result is not None:
                results.append(result)
                logger.debug(f"Successfully parsed: {file}")
            else:
                failed_files.append(file)
                logger.warning(f"Parsing returned None for: {file}")
        except Exception as e:
            failed_files.append(file)
            logger.error(f"Failed to parse {file}: {str(e)}")
    
    logger.info(f"Parsing complete: {len(results)} successful, {len(failed_files)} failed")
    if failed_files:
        logger.warning(f"Failed files: {failed_files}")
    
    return DataFrame(results)

def parse_file(file_path):
    try:
        logger.debug(f"Parsing file: {file_path}")
        
        with open(file_path, 'r') as file:
            lines = file.readlines()

        # Check if we have enough lines
        if len(lines) < 3:
            logger.warning(f"File {file_path} has only {len(lines)} lines, skipping")
            return None

        # First line is always the device name
        final_device = lines[0].split(':')[1].strip()

        # Handle different formats: FCCID and sources on separate lines vs same line
        import re
        if len(lines) >= 4:
            # Standard format: FCCID on line 3, sources on line 4
            fccid_found_list = [x.strip() for x in (lines[2].split(':')[1]).split(';')]
            source_text = lines[3].split(':', 1)[1] if ':' in lines[3] else ''
        else:
            # Combined format: FCCID and sources on line 3
            line3 = lines[2]
            if 'sources:' in line3.lower():
                # Split FCCID and sources parts
                parts = line3.split('sources:', 1)
                fccid_part = parts[0]
                source_text = parts[1] if len(parts) > 1 else ''
                
                # Extract FCCID
                if ':' in fccid_part:
                    fccid_text = fccid_part.split(':', 1)[1].strip()
                else:
                    fccid_text = fccid_part.strip()
                fccid_found_list = [x.strip() for x in fccid_text.split(';') if x.strip()]
            else:
                # Only FCCID, no sources
                fccid_found_list = [x.strip() for x in (lines[2].split(':')[1]).split(';')]
                source_text = ''

        sources = [int(x) for x in re.sub(r'[^0-9]+', ' ', source_text).split() if x.isdigit()]

        # Get the corresponding source text from json
        json_path = file_path.replace('.txt','_raw.json')
        logger.debug(f"Loading JSON file: {json_path}")
        
        with open(json_path, 'r') as file:
            data = json.load(file)
            # data['data']['citations']

        # Safely extract citations with bounds checking
        citations = data.get('citations', [])
        source_citations = []
        for s in sources:
            if 1 <= s <= len(citations):
                source_citations.append(citations[s-1])
            else:
                logger.warning(f"Source index {s} out of range for {file_path} (citations length: {len(citations)})")
                source_citations.append(f"Invalid source #{s}")
        
        result = {
            'final_device': final_device,
            'fccids_found': ';'.join(fccid_found_list),
            'sources': ';'.join(source_citations),
        }

        return result
        
    except Exception as e:
        logger.error(f"Error in parse_file for {file_path}: {str(e)}")
        raise  # Re-raise to be caught by the calling function

def main():
    """Main function for command line usage."""
    parser = argparse.ArgumentParser(description='Parse FCC ID search results from text files')
    parser.add_argument('input_dir', nargs='?', default='./facts', 
                        help='Directory containing .txt files to parse (default: ./facts)')
    parser.add_argument('-o', '--output', default='fccid_results.csv',
                        help='Output CSV file name (default: fccid_results.csv)')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Adjust logging level if verbose
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Parse the files
    try:
        results_df = parse_fccid_results(args.input_dir)
        
        # Save to CSV
        results_df.to_csv(args.output, index=False)
        logger.info(f"Results saved to: {args.output}")
        
        # Print summary
        print(f"\nSummary:")
        print(f"Processed files: {len(results_df)}")
        print(f"Output file: {args.output}")
        
    except FileNotFoundError as e:
        logger.error(f"Directory not found: {e}")
        return 1
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return 1
    
    return 0

if __name__ == '__main__':
    exit(main())