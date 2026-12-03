"""Polite, narrowly-scoped University of Utah corpus collector.

It keeps the original URL with each cleaned document; that provenance is shown
in the API and lets retrieval evaluation identify a relevant source page.
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path
from urllib.parse import urljoin, urlparse, urldefrag

import requests
from bs4 import BeautifulSoup

from .config import RAW_DOCUMENTS
from .corpus import Document, write_jsonl


DEFAULT_SEEDS = Path(__file__).resolve().parents[1] / "data" / "seeds.txt"
ALLOWED_HOSTS = {
    "en.wikipedia.org",
    "www.utah.edu",
    "utah.edu",
    "www.cs.utah.edu",
    "cs.utah.edu",
    "attheu.utah.edu",
}
SKIP_SUFFIXES = {".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".zip", ".mp4", ".doc", ".docx"}


def canonical_url(url: str) -> str:
    url, _ = urldefrag(url)
    parsed = urlparse(url)
    return parsed._replace(query="").geturl().rstrip("/")


def is_allowed(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and parsed.netloc in ALLOWED_HOSTS and not any(
        parsed.path.lower().endswith(suffix) for suffix in SKIP_SUFFIXES
    )


def clean_page(html: str, url: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else url
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()
    for node in soup.select("[aria-label*=cookie i], [id*=cookie i], [class*=cookie i]"):
        node.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    paragraphs = [element.get_text(" ", strip=True) for element in main.find_all(["p", "li", "h1", "h2", "h3"])]
    text = "\n".join(line for line in paragraphs if len(line.split()) >= 4)
    return title, text


def page_links(html: str, base_url: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    links = set()
    for anchor in soup.select("a[href]"):
        url = canonical_url(urljoin(base_url, anchor["href"]))
        if is_allowed(url):
            links.add(url)
    return sorted(links)


def collect(seed_urls: list[str], max_pages: int, delay: float) -> list[Document]:
    session = requests.Session()
    session.headers["User-Agent"] = "RAG-System/1.0 (QA corpus crawler)"
    queue = deque(canonical_url(url) for url in seed_urls if is_allowed(url))
    seen: set[str] = set()
    documents: list[Document] = []

    while queue and len(documents) < max_pages:
        url = queue.popleft()
        if url in seen:
            continue
        seen.add(url)
        try:
            response = session.get(url, timeout=20)
            response.raise_for_status()
            if "text/html" not in response.headers.get("content-type", ""):
                continue
        except requests.RequestException as error:
            print(f"skip {url}: {error}")
            continue

        title, text = clean_page(response.text, url)
        if len(text.split()) >= 40:
            documents.append(Document(url=url, title=title, text=text))
            print(f"[{len(documents)}/{max_pages}] {title[:70]}")
        queue.extend(link for link in page_links(response.text, url) if link not in seen)
        time.sleep(delay)
    return documents


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect a small, respectful U of U corpus.")
    parser.add_argument("--seeds", type=Path, default=DEFAULT_SEEDS)
    parser.add_argument("--output", type=Path, default=RAW_DOCUMENTS)
    parser.add_argument("--max-pages", type=int, default=60)
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds to wait between requests.")
    args = parser.parse_args()
    if args.max_pages <= 0 or args.delay < 0:
        parser.error("--max-pages must be positive and --delay cannot be negative")
    seed_urls = [line.strip() for line in args.seeds.read_text().splitlines() if line.strip() and not line.startswith("#")]
    docs = collect(seed_urls, args.max_pages, args.delay)
    write_jsonl(docs, args.output)
    print(f"wrote {len(docs)} documents to {args.output}")


if __name__ == "__main__":
    main()

