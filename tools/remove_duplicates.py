import argparse
import hashlib
import logging
import os

logging.basicConfig(
    filename="auto_cleaning_log.txt",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    filemode="a",
)


def get_file_hash(file_path):
    hash_sha256 = hashlib.sha256()

    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            hash_sha256.update(chunk)

    return hash_sha256.hexdigest()


def remove_duplicates(directory):
    if not os.path.isdir(directory):
        logging.error(f"The path {directory} is not a valid directory.")
        return

    hashes = {}
    files_removed = 0

    for root, _, files in os.walk(directory):
        for file_name in files:
            file_path = os.path.join(root, file_name)

            if not os.path.isfile(file_path):
                continue

            try:
                file_hash = get_file_hash(file_path)

                if file_hash in hashes:
                    logging.info(f"Duplicate found: {file_path} (removing)...")
                    os.remove(file_path)
                    files_removed += 1
                else:
                    hashes[file_hash] = file_path

            except Exception as e:
                logging.error(f"Error processing {file_path}: {e}")

    logging.info(f"Removed {files_removed} duplicate files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Remove duplicate files in a directory based on file content."
    )
    parser.add_argument(
        "directory", help="The directory path to remove duplicate files."
    )

    args = parser.parse_args()

    remove_duplicates(args.directory)
