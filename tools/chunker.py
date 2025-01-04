import logging
import os
import sys

import spacy

log_file = "auto_cleaning_log.txt"
logging.basicConfig(
    filename=log_file,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    filemode="a",
)


def chunk_text(input_file, output_dir, max_length=1900, overlap=200):
    """
    Chunk a large text file into smaller text files with overlapping context.

    Args:
        input_file (str): Path to the input text file.
        output_dir (str): Path to the directory where output files will be saved.
        max_length (int): Maximum length of each chunk, default is 1900 characters.
        overlap (int): Number of overlapping characters between chunks, default is 200.
    """
    logging.info(
        f"Starting chunk_text with input_file={input_file} and output_dir={output_dir}"
    )
    try:
        # Load SpaCy language model
        nlp = spacy.load("en_core_web_sm")
        logging.info("SpaCy model loaded successfully.")

        # Ensure the output directory exists
        os.makedirs(output_dir, exist_ok=True)
        logging.info(f"Output directory {output_dir} created or already exists.")

        # Read the input file
        with open(input_file, "r", encoding="utf-8") as file:
            text = file.read()
        logging.info(f"Input file {input_file} read successfully.")

        # Process the text with SpaCy
        doc = nlp(text)

        # Split the text into sentences
        sentences = list(doc.sents)

        chunks = []
        current_chunk = ""

        for sentence in sentences:
            if len(current_chunk) + len(sentence.text) + 1 <= max_length:
                current_chunk += sentence.text + " "
            else:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                current_chunk = sentence.text + " "

        # Append the last chunk if it exists
        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        # Add overlapping context to the chunks
        chunks_with_overlap = []
        for i, chunk in enumerate(chunks):
            if i > 0:
                overlap_text = chunks[i - 1][-overlap:]
                chunk = overlap_text + " " + chunk
            if len(chunk) > max_length:
                chunk = chunk[:max_length]
            chunks_with_overlap.append(chunk)

        # Save chunks to separate files
        for idx, chunk in enumerate(chunks_with_overlap):
            output_file = os.path.join(output_dir, f"chunk_{idx + 1}.txt")
            with open(output_file, "w", encoding="utf-8") as out_file:
                out_file.write(chunk)
            logging.info(f"Chunk {idx + 1} saved to {output_file}.")

        logging.info(
            f"Chunking completed. {len(chunks_with_overlap)} files saved in {output_dir}."
        )
    except Exception as e:
        logging.error(f"An error occurred: {e}", exc_info=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        logging.error("Invalid number of arguments provided.")
        print("Usage: python script.py <input_file> <output_dir>")
    else:
        input_file = sys.argv[1]
        output_dir = sys.argv[2]
        chunk_text(input_file, output_dir)
