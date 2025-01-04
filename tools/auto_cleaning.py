import os
import sys
import subprocess
import shutil
from tqdm import tqdm


def run_command(command, progress_bar):
    """Run a shell command and update the progress bar."""
    try:
        subprocess.run(command, check=True, shell=True)
        progress_bar.update(1)
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {e.cmd}\nExit code: {e.returncode}")
        sys.exit(e.returncode)


def cleanup_temp_dir(temp_dir):
    """Remove the temporary directory and its contents."""
    try:
        shutil.rmtree(temp_dir)
        print(f"Temporary directory {temp_dir} cleaned up successfully.")
    except Exception as e:
        print(f"Failed to clean up temporary directory {temp_dir}: {e}")


def main(base_url, temp_dir, output_file):
    """Main pipeline script to process data from crawling to final output."""
    os.makedirs(temp_dir, exist_ok=True)

    steps = [
        "Starting web crawling...",
        "Removing duplicates...",
        "Combining files...",
        "Chunking files...",
        "Cleaning chunks...",
        "Combining cleaned chunks into final output...",
    ]

    with tqdm(total=len(steps), desc="Pipeline Progress", unit="step") as progress_bar:
        # Step 1: Crawl the website
        print(steps[0])
        crawl_dir = os.path.join(temp_dir, "crawler_output")
        run_command(f"python crawler.py {base_url} {crawl_dir}", progress_bar)

        # Step 2: Remove duplicates
        print(steps[1])
        run_command(f"python remove_duplicates.py {crawl_dir}", progress_bar)

        # Step 3: Combine files
        print(steps[2])
        combined_file = os.path.join(temp_dir, "combined_output.txt")
        run_command(
            f"python combine_files.py {crawl_dir} {combined_file}", progress_bar
        )

        # Step 4: Chunk the combined file
        print(steps[3])
        chunked_dir = os.path.join(temp_dir, "chunked_output")
        os.makedirs(chunked_dir, exist_ok=True)
        run_command(f"python chunker.py {combined_file} {chunked_dir}", progress_bar)

        # Step 5: Clean chunks
        print(steps[4])
        cleaned_dir = os.path.join(temp_dir, "cleaned_output")
        os.makedirs(cleaned_dir, exist_ok=True)
        run_command(f"python data_cleaner.py {chunked_dir} {cleaned_dir}", progress_bar)

        # Step 6: Combine cleaned chunks into final output
        print(steps[5])
        run_command(
            f"python combine_files.py {cleaned_dir} {output_file}", progress_bar
        )

    print(f"Pipeline completed successfully. Final output saved to {output_file}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python auto_cleaning.py <base_url> <temp_dir> <output_file>")
        sys.exit(1)

    base_url = sys.argv[1]
    temp_dir = sys.argv[2]
    output_file = sys.argv[3]

    main(base_url, temp_dir, output_file)

    cleanup_temp_dir(temp_dir)
