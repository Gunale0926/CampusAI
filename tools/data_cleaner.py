import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List

import requests
from tqdm import tqdm

logging.basicConfig(
    filename="auto_cleaning_log.txt",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    filemode="a",
)
logger = logging.getLogger(__name__)

OLLAMA_BASE_URL = "http://localhost:11434"
MODEL_NAME = "llama3.1"

CLEANING_PROMPT = """
Your task is to clean up text scraped from a web page for use in my LLM’s RAG system. Follow these instructions carefully:

1. Delete menu items or navigation options typically found at the beginning of the text.
2. Delete anything before the first meaningful sentence, including the line immediately preceding it. Retain meaningful metadata such as dates (e.g., “Friday, October 4”).
3. Delete lines containing “Read More” and any irrelevant information that follows. Remove any occurrences of “Please follow this link for broadcasts and more information,” “RSS Feeds,” “Subscribe to Alerts,” and “REGISTER.”
4. If encountering “In This Section,” delete it and everything below it until the first complete sentence is found.
5. Do not delete text written in all caps before the first meaningful sentence.
6. Remove footer sections, including information about the school’s location or other irrelevant data typically found at the end of the text.
7. If relevant information spans multiple lines, merge it into a single line. Conversely, delete irrelevant information across multiple lines entirely.
8. If the file consists mostly of irrelevant information, return nothing.
9. Provide only the cleaned text without explanations, summaries, or comments.

Here is the text to clean:

{text}

"""


class OllamaAPIError(Exception):
    """Custom exception for Ollama API errors"""

    pass


def validate_directories(input_dir: Path, output_dir: Path) -> None:
    """
    Validate input and output directories exist or can be created.

    Args:
        input_dir (Path): Input directory path
        output_dir (Path): Output directory path

    Raises:
        FileNotFoundError: If input directory doesn't exist
        PermissionError: If output directory can't be created
    """
    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)


def get_text_files(directory: Path) -> List[Path]:
    """
    Get all text files from the specified directory.

    Args:
        directory (Path): Directory to search for text files

    Returns:
        List[Path]: List of paths to text files
    """
    logger.debug(f"Searching for text files in directory: {directory}")
    text_files = list(directory.glob("*.txt"))
    logger.info(f"Found {len(text_files)} text file(s) in {directory}")
    return text_files


def call_ollama_api(text: str) -> str:
    """
    Call Ollama API to clean the text.

    Args:
        text (str): Text to be cleaned

    Returns:
        str: Cleaned text

    Raises:
        OllamaAPIError: If API call fails
    """
    endpoint = f"{OLLAMA_BASE_URL}/api/generate"

    payload = {
        "model": MODEL_NAME,
        "prompt": CLEANING_PROMPT.format(text=text),
        "stream": False,
    }

    try:
        response = requests.post(endpoint, json=payload)
        response.raise_for_status()

        result = response.json()
        return result.get("response", "").strip()

    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to call Ollama API: {e}")
        raise OllamaAPIError(f"Failed to call Ollama API: {str(e)}")


def process_file(input_file: Path, output_dir: Path) -> None:
    """
    Process a single text file through the Ollama API.

    Args:
        input_file (Path): Input file path
        output_dir (Path): Output directory path
    """
    logger.info(f"Processing file: {input_file}")

    try:
        with open(input_file, "r", encoding="utf-8") as f:
            text = f.read()
            logger.debug(f"Read text from {input_file}")

        cleaned_text = call_ollama_api(text)

        output_file = output_dir / f"cleaned_{input_file.name}"
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(cleaned_text)
        logger.info(f"Cleaned text written to {output_file}")

    except Exception as e:
        logger.error(f"Error processing file {input_file}: {e}")


def main():
    """Main function to run the text cleaning program"""

    if len(sys.argv) != 3:
        print("Usage: python text_cleaner.py <input_directory> <output_directory>")
        sys.exit(1)

    input_dir = Path(sys.argv[1])
    output_dir = Path(sys.argv[2])

    try:
        validate_directories(input_dir, output_dir)

        text_files = get_text_files(input_dir)

        if not text_files:
            logger.warning(f"No text files found in {input_dir}")
            sys.exit(0)

        logger.info(f"Found {len(text_files)} text files to process")

        with ThreadPoolExecutor() as executor:
            futures = []
            for file in text_files:
                future = executor.submit(process_file, file, output_dir)
                futures.append(future)

            for _ in tqdm(futures, total=len(futures), desc="Processing files"):
                _.result()

        logger.info("Text cleaning completed successfully")

    except Exception as e:
        logger.error(f"Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
