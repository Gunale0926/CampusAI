import os
import sys
import mimetypes
import pymupdf


def extract_text_from_pdf(pdf_path):
    """Extract text content from a PDF file."""
    try:
        doc = pymupdf.open(pdf_path)
        text = ""
        for page_num in range(doc.page_count):
            page = doc.load_page(page_num)
            text += page.get_text("text")
        return text
    except Exception as e:
        print(f"Error extracting text from PDF {pdf_path}: {e}")
        return ""


def extract_data(input_directory, output_file):
    """Combine text and PDF files into a single output file with extracted content."""
    with open(output_file, "w", encoding="utf-8") as outfile:
        for dirpath, dirnames, filenames in os.walk(input_directory):
            for filename in filenames:
                file_path = os.path.join(dirpath, filename)

                mime_type, encoding = mimetypes.guess_type(file_path)

                if mime_type is not None and mime_type.startswith("text"):
                    try:
                        with open(
                            file_path, "r", encoding="utf-8", errors="ignore"
                        ) as infile:
                            content = infile.read()
                            outfile.write(content + "\n")
                        print(f"Successfully added text content from {file_path}")

                    except Exception as e:
                        print(f"Error reading text file {file_path}: {e}")

                elif mime_type == "application/pdf":
                    text_content = extract_text_from_pdf(file_path)
                    if text_content:
                        outfile.write(text_content + "\n")
                    print(f"Successfully added text content from PDF {file_path}")

                else:
                    print(f"Skipping unsupported file {file_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python combine_files.py <input_directory> <output_file>")
    else:
        input_directory = sys.argv[1]
        output_file = sys.argv[2]
        extract_data(input_directory, output_file)
