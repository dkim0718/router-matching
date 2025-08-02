#!/usr/bin/env python3
"""
FCCID Collector Bot

This script uses the Perplexity API to fetch the FCCID of a given router.

Usage:
  python search_fccid.py

Requirements:
  - requests
  - python-dotenv
"""

import os
import json
import logging
import sys
import random
import argparse
import time
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union

import requests
from dotenv import load_dotenv


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("fccid_collector_bot.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("fccid_collector_bot")


class ConfigurationError(Exception):
    """Exception raised for errors in the configuration."""
    pass


class PerplexityClient:
    """Client for interacting with the Perplexity API."""
    
    BASE_URL = "https://api.perplexity.ai/chat/completions"
    
    def __init__(self, api_key: str):
        """
        Initialize the Perplexity API client.
        
        Args:
            api_key: API key for authentication
        """
        if not api_key:
            raise ConfigurationError("Perplexity API key is required")
        
        self.api_key = api_key
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
    
    def get_info(self, device_name: str, max_tokens: int = 500, temperature: float = 0.7) -> str:
        """
        Fetch information about the given device_name.
        
        Args:
            device_name: The device_name to get a fact about
            max_tokens: Maximum number of tokens in the response
            temperature: Controls randomness (0-1)
            
        Returns:
            Information about the company...
            
        Raises:
            requests.exceptions.RequestException: If API request fails
        """
        data = {
            "model": "sonar-pro",
            "messages": [
                {
                    "role": "system",
                    "content": "You are a skilled wireless equipment consultant. Respond only in the format FCCID: <fccid> and sources: <sources> for the given device. If you find multiple FCCIDs, return all of them, separated by semicolons."
                },
                {
                    "role": "user",
                    "content": f"Find the FCCID for {device_name}."
                }
            ],
            # "max_tokens": max_tokens,
            # "temperature": temperature
        }
        
        response = requests.post(self.BASE_URL, headers=self.headers, json=data, timeout=30)
        response.raise_for_status()
        
        result = response.json()
        return result["choices"][0]["message"]["content"], result


class FCCIDCollectorService:
    """Service to manage retrieval and storage of FCC IDss."""
    
    def __init__(self, client: PerplexityClient, output_dir: Path = None):
        """
        Initialize the FCC IDs service.
        
        Args:
            client: Perplexity API client
            output_dir: Directory to save fact files
        """
        self.client = client
        self.output_dir = output_dir or Path.cwd()
        self.output_dir.mkdir(exist_ok=True)
        
        # Default company names
        self.device_names = [
            "2Wire", 
            "3Com", 
        ]
    
    def load_devices_from_file(self, filepath: Union[str, Path]) -> bool:
        """
        Load device names from a configuration file.
        
        Args:
            filepath: Path to the device names file (one device name per line)
            
        Returns:
            True if devices were successfully loaded from file, False otherwise
        """
        try:
            device_names_file = Path(filepath)
            if device_names_file.exists():
                with open(device_names_file, "r") as f:
                    device_names = [line.strip() for line in f if line.strip()]
                
                if device_names:
                    self.device_names = device_names
                    logger.info(f"Loaded {len(device_names)} device names from {filepath}")
                    return True
                else:
                    logger.warning(f"No device names found in {filepath}, using defaults")
                    return False
            else:
                logger.warning(f"Device names file {filepath} not found, using defaults")
                return False
        except Exception as e:
            logger.error(f"Error loading device names file: {e}")
            return False
    
    def get_random_device_name(self) -> str:
        """
        Select a random device name as a fallback.
        
        Returns:
            A randomly selected device name
        """
        return random.choice(self.device_names)
    
    def sanitize_filename(self, name: str, max_length: int = 200) -> str:
        """
        Sanitize device name for safe filename usage.
        
        Args:
            name: The device name to sanitize
            max_length: Maximum length for the filename component
            
        Returns:
            Sanitized filename-safe string
        """
        # Remove/replace illegal characters
        sanitized = re.sub(r'[<>:"/\\|?*]', '_', name)
        
        # Replace multiple spaces/underscores with single underscore
        sanitized = re.sub(r'[\s_]+', '_', sanitized)
        
        # Remove leading/trailing dots and spaces
        sanitized = sanitized.strip('. ')
        
        # Handle Windows reserved names
        reserved_names = {'CON', 'PRN', 'AUX', 'NUL', 'COM1', 'COM2', 'COM3', 'COM4', 
                         'COM5', 'COM6', 'COM7', 'COM8', 'COM9', 'LPT1', 'LPT2', 
                         'LPT3', 'LPT4', 'LPT5', 'LPT6', 'LPT7', 'LPT8', 'LPT9'}
        if sanitized.upper() in reserved_names:
            sanitized = f"{sanitized}_device"
        
        # Truncate if too long
        if len(sanitized) > max_length:
            sanitized = sanitized[:max_length].rstrip('_')
        
        # Fallback for empty names
        if not sanitized:
            sanitized = "unknown_device"
        
        return sanitized
    
    def get_and_save_device_fccid(self, device_name: str = None) -> Dict[str, str]:
        """
        Get device FCC ID and save it to a file.
        
        Args:
            device_name: Specific device name to search for (optional)
        
        Returns:
            Dictionary with device name, FCC ID info, and file information
        """
        if device_name is None:
            device_name = self.get_random_device_name()
        
        logger.info(f"Getting information about: {device_name}")
        
        try:
            fact, raw_response = self.client.get_info(device_name)
            
            # Save the fact
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            safe_device_name = self.sanitize_filename(device_name)
            filename = self.output_dir / f"{safe_device_name}_{timestamp}.txt"
            raw_filename = self.output_dir / f"{safe_device_name}_{timestamp}_raw.json"
            
            with open(filename, "w") as f:
                f.write(f"Device Name: {device_name}\n\n")
                f.write(fact)
            
            # Save raw response
            with open(raw_filename, "w") as f:
                json.dump(raw_response, f, indent=2)
            
            logger.info(f"Device FCC ID info saved to {filename}")
            logger.info(f"Raw response saved to {raw_filename}")
            
            return {
                "device_name": device_name,
                "fccid_info": fact,
                "filename": str(filename),
                "raw_filename": str(raw_filename)
            }
        except requests.exceptions.RequestException as e:
            logger.error(f"API request error: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            raise
    
    def process_all_devices(self, delay_seconds: float = 1.0) -> List[Dict[str, str]]:
        """
        Process all devices in the device list.
        
        Args:
            delay_seconds: Delay between API calls to avoid rate limiting
            
        Returns:
            List of dictionaries with device information
        """
        results = []
        total_devices = len(self.device_names)
        
        logger.info(f"Processing {total_devices} devices...")
        
        for i, device_name in enumerate(self.device_names, 1):
            logger.info(f"Processing device {i}/{total_devices}: {device_name}")
            
            try:
                result = self.get_and_save_device_fccid(device_name)
                results.append(result)
                logger.info(f"Successfully processed {device_name}")
            except Exception as e:
                logger.error(f"Failed to process {device_name}: {e}")
                results.append({
                    "device_name": device_name,
                    "fccid_info": f"Error: {str(e)}",
                    "filename": None
                })
            
            # Add delay between requests to avoid rate limiting
            if i < total_devices:
                time.sleep(delay_seconds)
        
        logger.info(f"Completed processing all devices. Successful: {len([r for r in results if r['filename'] is not None])}/{total_devices}")
        return results


def load_config() -> Dict[str, str]:
    """
    Load configuration from environment variables or .env file.
    
    Returns:
        Dictionary of configuration values
    """
    # Load environment variables from .env file if present
    load_dotenv()
    
    # Get API key from environment variables
    api_key = os.environ.get("PERPLEXITY_API_KEY")
    
    # Get output directory from environment variables or use default
    output_dir = os.environ.get("OUTPUT_DIR", "./facts")
    
    # Get company names file path from environment variables
    device_names_file = os.environ.get("DEVICE_NAMES_FILE", "./device_names.txt")
    
    return {
        "api_key": api_key,
        "output_dir": output_dir,
        "device_names_file": device_names_file
    }


def main():
    """Main function that runs the FCC ID collector bot."""
    try:
        # Parse command line arguments
        parser = argparse.ArgumentParser(description="FCC ID Collector Bot - Fetch FCC IDs for devices using Perplexity API")
        parser.add_argument("device_name", nargs="?", help="Name of the device to search for")
        parser.add_argument("--all", action="store_true", help="Process all devices in the device_names.txt file")
        args = parser.parse_args()
        
        # Load configuration
        config = load_config()
        
        # Validate API key
        if not config["api_key"]:
            logger.error("API key is required. Set PERPLEXITY_API_KEY environment variable or add it to .env file.")
            sys.exit(1)
        
        # Initialize API client
        client = PerplexityClient(config["api_key"])
        
        # Create output directory
        output_dir = Path(config["output_dir"])
        output_dir.mkdir(exist_ok=True)
        
        # Initialize service
        fccid_service = FCCIDCollectorService(client, output_dir)
        
        # Load custom device names if available
        devices_loaded = (config["device_names_file"] and 
                           fccid_service.load_devices_from_file(config["device_names_file"]))
        
        # Determine processing mode
        if args.all and not devices_loaded:
            logger.error("--all flag requires a device_names.txt file with devices to process")
            sys.exit(1)
        elif args.all:
            # Process all devices
            results = fccid_service.process_all_devices()
            print(f"\nProcessed {len(results)} devices:")
            for result in results:
                if result['filename']:
                    print(f"✓ {result['device_name']}: Saved to {result['filename']}")
                else:
                    print(f"✗ {result['device_name']}: Failed - {result['fccid_info']}")
        elif args.device_name:
            # Process specific device
            result = fccid_service.get_and_save_device_fccid(args.device_name)
            print(f"\nInformation about {result['device_name']}: {result['fccid_info']}")
            print(f"Saved to: {result['filename']}")
        elif devices_loaded:
            # Ask user for choice
            print(f"\nFound {len(fccid_service.device_names)} devices in {config['device_names_file']}")
            choice = input("Process all devices? (y/N): ").lower().strip()
            if choice in ['y', 'yes']:
                results = fccid_service.process_all_devices()
                print(f"\nProcessed {len(results)} devices:")
                for result in results:
                    if result['filename']:
                        print(f"✓ {result['device_name']}: Saved to {result['filename']}")
                    else:
                        print(f"✗ {result['device_name']}: Failed - {result['fccid_info']}")
            else:
                # Process random device
                result = fccid_service.get_and_save_device_fccid()
                print(f"\nInformation about {result['device_name']}: {result['fccid_info']}")
                print(f"Saved to: {result['filename']}")
        else:
            # Process random device from defaults
            result = fccid_service.get_and_save_device_fccid()
            print(f"\nInformation about {result['device_name']}: {result['fccid_info']}")
            print(f"Saved to: {result['filename']}")
        
    except ConfigurationError as e:
        logger.error(f"Configuration error: {e}")
        sys.exit(1)
    except requests.exceptions.RequestException as e:
        logger.error(f"API communication error: {e}")
        sys.exit(2)
    except Exception as e:
        logger.error(f"Unhandled error: {e}")
        sys.exit(3)


if __name__ == "__main__":
    main()