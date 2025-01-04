import concurrent.futures
import hashlib
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Set, Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class WebCrawler:
    def __init__(self, base_url: str, output_dir: str):
        self.base_url = base_url
        self.base_domain = urlparse(base_url).netloc
        self.output_dir = Path(output_dir)
        self.visited_urls: Set[str] = set()
        self.setup_logging()
        self.setup_session()

        self.output_dir.mkdir(parents=True, exist_ok=True)

    def setup_logging(self):
        """Configure logging for the crawler"""
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler("crawler.log"), logging.StreamHandler()],
        )

    def setup_session(self):
        """Configure requests session with retries and headers"""
        self.session = requests.Session()

        retry_strategy = Retry(
            total=3, backoff_factor=1, status_forcelist=[500, 502, 503, 504]
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

        self.session.headers.update(
            {
                "User-Agent": "Friendly Crawler",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            }
        )

    def is_valid_url(self, url: str) -> bool:
        """Check if URL belongs to target domain/subdomain"""
        try:
            parsed = urlparse(url)
            return parsed.netloc.endswith(self.base_domain)
        except Exception:
            return False

    def get_safe_filename(self, url: str) -> str:
        """Generate a safe filename from URL"""
        url_hash = hashlib.md5(url.encode()).hexdigest()[:8]

        path = urlparse(url).path
        filename = os.path.basename(path) if path != "/" else "index.html"

        safe_filename = re.sub(r"[^a-zA-Z0-9.]", "_", filename)
        name, ext = os.path.splitext(safe_filename)
        return f"{name}_{url_hash}{ext or '.txt'}"

    def save_content(self, url: str, content: str, content_type: str):
        """Save the webpage content to a file"""
        filename = self.get_safe_filename(url)
        filepath = self.output_dir / filename

        try:
            if content_type == "pdf":
                with open(filepath, "wb") as f:
                    f.write(content)
            else:
                # Save as text file
                with open(filepath, "w", encoding="utf-8") as f:
                    if content_type == "html":
                        soup = BeautifulSoup(content, "html.parser")
                        text_content = soup.get_text(separator="\n", strip=True)
                        f.write(text_content)
                    else:
                        f.write(content)

            logging.info(f"Saved content from {url} to {filepath}")

        except Exception as e:
            logging.error(f"Failed to save content from {url}: {str(e)}")

    def extract_links(self, soup: BeautifulSoup, base_url: str) -> Set[str]:
        """Extract all valid links from the page"""
        links = set()
        for anchor in soup.find_all("a", href=True):
            href = anchor["href"]
            full_url = urljoin(base_url, href)
            if self.is_valid_url(full_url):
                links.add(full_url)
        return links

    def crawl_url(self, url: str):
        """Crawl a single URL"""
        if url in self.visited_urls:
            return

        self.visited_urls.add(url)
        logging.info(f"Crawling: {url}")

        try:
            time.sleep(0.1)

            response = self.session.get(url, timeout=10)
            response.raise_for_status()

            content_type = response.headers.get("content-type", "").lower()

            if "application/pdf" in content_type:
                self.save_content(url, response.content, "pdf")
            elif "text/html" in content_type:
                soup = BeautifulSoup(response.text, "html.parser")
                self.save_content(url, response.text, "html")

                return self.extract_links(soup, url)
            else:
                self.save_content(url, response.text, "text")

        except Exception as e:
            logging.error(f"Error crawling {url}: {str(e)}")

        return set()

    def crawl(self, max_pages: Optional[int] = None):
        """Start the crawling process"""
        urls_to_crawl = {self.base_url}

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            while urls_to_crawl and (
                max_pages is None or len(self.visited_urls) < max_pages
            ):
                future_to_url = {
                    executor.submit(self.crawl_url, url): url
                    for url in list(urls_to_crawl)[:5]
                }

                urls_to_crawl -= set(future_to_url.values())

                for future in concurrent.futures.as_completed(future_to_url):
                    new_links = future.result() or set()
                    urls_to_crawl.update(new_links - self.visited_urls)


def main():
    if len(sys.argv) != 3:
        print("Usage: python web_crawler.py <url> <output_directory>")
        sys.exit(1)

    url = sys.argv[1]
    output_dir = sys.argv[2]

    try:
        crawler = WebCrawler(url, output_dir)
        crawler.crawl()
    except KeyboardInterrupt:
        logging.info("Crawler stopped by user")
    except Exception as e:
        logging.error(f"Crawler failed: {str(e)}")


if __name__ == "__main__":
    main()
