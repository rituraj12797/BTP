"""
Real-Time BFS Wikipedia Crawler with FastAPI and WebSocket UI

Backend: FastAPI + Uvicorn
- Serves a minimal frontend (index.html)
- WebSocket endpoint for real-time crawl updates
- BFS crawler over Wikipedia article links with depth limit (3)
- Saves article content to ./results/{title}.txt asynchronously

Requirements (install via pip):
    fastapi uvicorn[standard] requests beautifulsoup4 aiofiles python-multipart

Run locally:
    python main.py
Then open http://127.0.0.1:8000
"""
from __future__ import annotations

import asyncio
import os
from collections import deque
from typing import Deque, Set
from urllib.parse import urljoin, urlparse

import aiofiles
import requests
from bs4 import BeautifulSoup
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

# ---------- FastAPI app ----------
app = FastAPI(title="Real-Time BFS Wikipedia Crawler")

# Path helpers
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_PATH = os.path.join(BASE_DIR, "index.html")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Ensure results directory exists
os.makedirs(RESULTS_DIR, exist_ok=True)


async def safe_send(ws: WebSocket, text: str) -> bool:
    """Send a text message over WebSocket, returning False if the client disconnected.

    Catches WebSocketDisconnect and RuntimeError raised when the connection is closed.
    """
    try:
        await ws.send_text(text)
        return True
    except (WebSocketDisconnect, RuntimeError):
        return False
    except Exception:
        # Any unexpected error while sending should stop the crawl gracefully
        return False


def is_valid_wikipedia_link(url: str) -> bool:
    """Validate that a URL is a crawlable English Wikipedia article link.

    Rules:
    - scheme: http or https
    - netloc: en.wikipedia.org
    - path starts with /wiki/
    - path does not contain ':' (filters special pages like Category:, File:, Help:, etc.)
    """
    try:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            return False
        if parsed.netloc != "en.wikipedia.org":
            return False
        if not parsed.path.startswith("/wiki/"):
            return False
        if ":" in parsed.path:
            return False
        return True
    except Exception:
        return False


def sanitize_filename(name: str) -> str:
    """Convert a page title into a safe filename: spaces -> underscores, remove bad chars."""
    safe = name.replace(" ", "_")
    # Remove characters that are commonly invalid in filenames on Windows
    bad = '<>:"/\\|?*\n\r\t'
    for ch in bad:
        safe = safe.replace(ch, "")
    # Trim and default if empty
    safe = safe.strip("._ ") or "untitled"
    return safe + ".txt"


async def save_content_async(filename: str, content: str) -> None:
    """Asynchronously write content to a file in RESULTS_DIR with utf-8 encoding."""
    path = os.path.join(RESULTS_DIR, filename)
    async with aiofiles.open(path, "w", encoding="utf-8") as f:
        await f.write(content)


def fetch_page(url: str, timeout: int = 15) -> tuple[str, BeautifulSoup]:
    """Fetch a page synchronously using requests and return (final_url, soup).

    This runs in a threadpool when called from async code via asyncio.to_thread to
    avoid blocking the event loop.
    """
    resp = requests.get(url, timeout=timeout, headers={
        "User-Agent": "RT-BFS-Crawler/1.0 (+https://github.com/)"
    })
    resp.raise_for_status()
    # Parse with lxml if available, else html.parser
    soup = BeautifulSoup(resp.text, "html.parser")
    return (resp.url, soup)




async def crawl_website(websocket: WebSocket, start_url: str) -> None:
    """Perform a BFS crawl up to depth 3 starting from start_url, sending updates via WS."""
    # Validate seed URL first
    if not is_valid_wikipedia_link(start_url):
        await safe_send(websocket, "Error: Please provide a valid English Wikipedia article URL.")
        return

    # BFS data structures
    queue: Deque[tuple[str, int]] = deque()
    visited: Set[str] = set()

    queue.append((start_url, 0))
    visited.add(start_url)

    current_level = 0

    # Process while queue is not empty
    while queue:
        # Determine level size (all nodes with same depth)
        level_size = sum(1 for _url, depth in list(queue) if depth == current_level)
        if level_size == 0:
            # Move to the next level present in the queue (if any)
            if queue:
                current_level = min(depth for _url, depth in queue)
                level_size = sum(1 for _url, depth in list(queue) if depth == current_level)
            else:
                break

        # Depth limit check: start of processing this level
        if current_level >= 3:
            if not await safe_send(websocket, "Crawl depth limit reached (3 levels). Stopping."):
                return
            break

        if not await safe_send(websocket, f"--- Processing Level {current_level} --- ({level_size} links)"):
            return

        for _ in range(level_size):
            try:
                url, depth = queue.popleft()
            except IndexError:
                break

            # Guard: ensure we are on the intended level
            if depth != current_level:
                # Put it back for later level
                queue.append((url, depth))
                continue

            # Include the BFS depth in the log so the UI shows the level of each link
            if not await safe_send(websocket, f"Crawling: {url} (level {depth})"):
                return

            # Fetch page without blocking event loop
            try:
                final_url, soup = await asyncio.to_thread(fetch_page, url)
            except requests.RequestException as e:
                if not await safe_send(websocket, f"Failed to fetch {url}: {e}"):
                    return
                await asyncio.sleep(0.1)
                continue
            except Exception as e:
                if not await safe_send(websocket, f"An error occurred while processing {url}: {e}"):
                    return
                await asyncio.sleep(0.1)
                continue

            # Extract title
            title_tag = soup.find("h1", id="firstHeading")
            title = title_tag.get_text(strip=True) if title_tag else "Untitled"

            # Extract main content text from mw-content-text
            content_div = soup.find("div", id="mw-content-text")
            text_content = ""
            if content_div:
                text_content = content_div.get_text(separator="\n", strip=True)

            # Save the content asynchronously
            filename = sanitize_filename(title)
            try:
                await save_content_async(filename, text_content)
                # Also include the level in the saved message for clarity
                if not await safe_send(websocket, f"Saved content to {filename} (level {depth})"):
                    return
            except Exception as e:
                if not await safe_send(websocket, f"An error occurred while saving content for {url}: {e}"):
                    return

            # Extract and enqueue valid links for next level
            next_depth = depth + 1
            if next_depth <= 3 and content_div:
                enq_limit = 20  # cap: explore only first 20 valid anchors from this page
                enq_count = 0
                for a in content_div.find_all("a", href=True):
                    abs_url = urljoin(final_url, a.get("href"))
                    if is_valid_wikipedia_link(abs_url) and abs_url not in visited:
                        visited.add(abs_url)
                        queue.append((abs_url, next_depth))
                        enq_count += 1
                        if enq_count >= enq_limit:
                            break

            # Queue updates removed (no UI queue rendering)

            # Politeness delay
            await asyncio.sleep(0.1)

        # Move to next level
        current_level += 1

    await safe_send(websocket, "--- Crawl Finished ---")


@app.get("/")
async def root() -> FileResponse:
    """Serve the single-page frontend."""
    return FileResponse(INDEX_PATH)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """WebSocket handler: receives seed URL, runs BFS crawl, streams updates."""
    await websocket.accept()
    try:
        while True:
            # Wait for a seed URL from the client
            start_url = await websocket.receive_text()
            # Normalize trimming
            start_url = start_url.strip()
            await crawl_website(websocket, start_url)
    except WebSocketDisconnect:
        # Client disconnected; simply end handler
        return


if __name__ == "__main__":
    import uvicorn

    # Run uvicorn server; host 0.0.0.0 for broader access, port 8000
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
        log_level="info",
    )
