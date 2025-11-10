"""FastAPI service for component-wise web scraping with Playwright.

This module exposes a single POST endpoint (`/scrape`) that accepts a URL and
returns a structured report describing the captured components. The scraper
attempts to maximise coverage by:

* Dismissing cookie consent banners before scraping begins.
* Expanding accordions, dialogs, and other interactive widgets.
* Capturing textual content and screenshots for each identified component.
* Generating an HTML report that pairs screenshots with extracted text.

The script is designed for illustrative purposes—real-world deployments may
require additional hardening (e.g. selector tuning, rotating user agents,
rate limiting, or captcha solving).

Running ``python webscarper.py --url https://example.com`` executes a one-off
scrape and prints the resulting report paths. Alternatively, ``python
webscarper.py --serve`` launches the FastAPI application so URLs can be posted
to ``/scrape`` from external clients.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Tuple

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, HttpUrl
from starlette.responses import JSONResponse

try:  # Playwright is optional at import time to keep the module testable.
    from playwright.async_api import Error as PlaywrightError, Page, async_playwright
except Exception as exc:  # pragma: no cover - Playwright import failure is reported at runtime.
    raise RuntimeError(
        "Playwright is required to run this scraper. Install it with\n"
        "    pip install playwright\n"
        "and download the browser binaries with\n"
        "    playwright install chromium"
    ) from exc


app = FastAPI(title="Component-wise Web Scraper", version="1.0.0")


@dataclass
class ComponentCapture:
    """Represents the scraped output for a single component."""

    selector: str
    index: int
    screenshot_path: Path
    text_content: str
    html_content: str
    bounding_box: Tuple[float, float, float, float]

    def identifier(self) -> str:
        slug = re.sub(r"[^a-z0-9-_]+", "-", f"{self.selector}-{self.index}", flags=re.I)
        return slug.strip("-") or f"component-{self.index}"


class ScrapeRequest(BaseModel):
    url: HttpUrl


@app.post("/scrape", response_class=JSONResponse)
async def scrape_endpoint(payload: ScrapeRequest) -> JSONResponse:
    """FastAPI endpoint that orchestrates the scraping workflow."""

    try:
        report = await scrape_url(str(payload.url))
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - catch-all for runtime failures.
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return JSONResponse(report)


async def scrape_url(url: str) -> dict:
    """Scrape *url* and return the path to the generated report."""

    timestamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    output_dir = Path("reports") / f"scrape-{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        context = await browser.new_context(
            viewport={"width": 1600, "height": 900},
            ignore_https_errors=True,
        )

        try:
            page = await context.new_page()
            await page.goto(url, wait_until="networkidle")
            await page.wait_for_timeout(1500)

            await handle_cookie_banners(page)
            await expand_interactive_widgets(page)

            captures = await collect_components(page, output_dir)
            report_path = build_html_report(url, output_dir, captures)

            metadata_path = output_dir / "metadata.json"
            metadata_path.write_text(
                json.dumps(
                    {
                        "url": url,
                        "generated_at": datetime.utcnow().isoformat() + "Z",
                        "component_count": len(captures),
                        "report_path": str(report_path.resolve()),
                        "components": [
                            {
                                "selector": capture.selector,
                                "index": capture.index,
                                "identifier": capture.identifier(),
                                "screenshot": str(capture.screenshot_path.resolve()),
                                "text_excerpt": capture.text_content[:2000],
                            }
                            for capture in captures
                        ],
                    },
                    indent=2,
                )
            )
        finally:
            await context.close()
            await browser.close()

    return {
        "url": url,
        "output_directory": str(output_dir.resolve()),
        "report_path": str((output_dir / "report.html").resolve()),
        "component_count": len(captures),
    }


async def handle_cookie_banners(page: Page) -> None:
    """Dismiss common cookie/consent banners before scraping begins."""

    dismissal_texts = [
        "accept",
        "agree",
        "consent",
        "allow",
        "got it",
        "continue",
        "yes",
    ]

    for text in dismissal_texts:
        locator = page.locator(f"button:has-text('{text}')")
        try:
            count = await locator.count()
        except PlaywrightError:
            continue

        for idx in range(count):
            try:
                await locator.nth(idx).click(timeout=1500)
                await page.wait_for_timeout(500)
                return
            except PlaywrightError:
                continue

    # Fallback: attempt to dismiss via a generic close button.
    generic_selectors = [
        "button[aria-label='close']",
        "button:has-text('close')",
        "[role='dialog'] button",
    ]
    for selector in generic_selectors:
        locator = page.locator(selector)
        try:
            await locator.first.click(timeout=1500)
            await page.wait_for_timeout(500)
            return
        except PlaywrightError:
            continue


async def expand_interactive_widgets(page: Page) -> None:
    """Expand accordions, dialogs, and other hidden sections when possible."""

    await page.evaluate(
        """
        document.querySelectorAll('details').forEach(el => { el.open = true; });
        document.querySelectorAll('[hidden]').forEach(el => { el.hidden = false; });
        document.querySelectorAll('[aria-hidden="true"]').forEach(el => {
            el.setAttribute('aria-hidden', 'false');
            el.style.display = el.style.display === 'none' ? 'block' : el.style.display;
        });
        document.querySelectorAll('[style*="display:none"]').forEach(el => {
            el.setAttribute('data-original-display', el.style.display);
            el.style.display = 'block';
            el.style.visibility = 'visible';
            el.style.opacity = '1';
        });
    """
    )

    toggles = page.locator("[aria-expanded='false'], [data-accordion], button[aria-controls]")
    toggle_count = min(await toggles.count(), 50)  # Safety cap.
    for idx in range(toggle_count):
        button = toggles.nth(idx)
        try:
            await button.click(timeout=1500)
            await page.wait_for_timeout(250)
        except PlaywrightError:
            continue

    # Attempt to reveal modals that might not auto-open but are in the DOM.
    await page.evaluate(
        """
        document.querySelectorAll('[role="dialog"], .modal, .popup').forEach(dialog => {
            dialog.style.display = 'block';
            dialog.style.visibility = 'visible';
            dialog.style.opacity = '1';
        });
    """
    )


async def collect_components(page: Page, output_dir: Path) -> List[ComponentCapture]:
    """Capture screenshots and text for each component selector."""

    selectors: Iterable[str] = [
        "main",
        "section",
        "article",
        "header",
        "footer",
        "nav",
        "aside",
        "[role='main']",
        "[role='navigation']",
        "[role='banner']",
        "[role='contentinfo']",
        "[role='complementary']",
        "[role='region']",
        "[role='dialog']",
        "[data-component]",
        "div[class*='modal']",
        "div[class*='popup']",
        "div[class*='accordion']",
        "div[class*='tab']",
    ]

    captures: List[ComponentCapture] = []
    seen_nodes: set[str] = set()

    for selector in selectors:
        locator = page.locator(selector)
        try:
            count = await locator.count()
        except PlaywrightError:
            continue

        for index in range(count):
            element = locator.nth(index)
            try:
                handle = await element.element_handle()
            except PlaywrightError:
                continue
            if handle is None:
                continue

            node_id = await handle.evaluate("(el) => el.outerHTML.slice(0, 200)")
            if node_id in seen_nodes:
                continue
            seen_nodes.add(node_id)

            try:
                text_content = (await element.inner_text()).strip()
            except PlaywrightError:
                text_content = ""

            try:
                html_content = await element.inner_html()
            except PlaywrightError:
                html_content = ""

            # Skip if there is no meaningful content.
            if not text_content and not html_content:
                continue

            bounding_box = await ensure_visible_bbox(element)
            if not bounding_box:
                continue

            identifier = re.sub(r"[^a-z0-9-_]+", "-", f"{selector}-{index}", flags=re.I)
            screenshot_path = output_dir / f"{identifier or 'component'}-screenshot.png"

            try:
                await element.screenshot(path=str(screenshot_path), timeout=5000)
            except PlaywrightError:
                # As a fallback, capture the viewport.
                fallback_path = output_dir / f"{identifier or 'component'}-viewport.png"
                await page.screenshot(path=str(fallback_path), full_page=True)
                screenshot_path = fallback_path

            captures.append(
                ComponentCapture(
                    selector=selector,
                    index=index,
                    screenshot_path=screenshot_path,
                    text_content=text_content,
                    html_content=html_content,
                    bounding_box=(
                        bounding_box["x"],
                        bounding_box["y"],
                        bounding_box["width"],
                        bounding_box["height"],
                    ),
                )
            )

    return captures


async def ensure_visible_bbox(locator) -> dict | None:
    """Ensure the element is visible and return its bounding box."""

    try:
        bounding_box = await locator.bounding_box()
    except PlaywrightError:
        bounding_box = None

    if bounding_box:
        return bounding_box

    try:
        await locator.evaluate(
            """
            (el) => {
                el.style.display = 'block';
                el.style.visibility = 'visible';
                el.style.opacity = '1';
                el.style.height = el.scrollHeight + 'px';
            }
        """
        )
    except PlaywrightError:
        return None

    try:
        return await locator.bounding_box()
    except PlaywrightError:
        return None


def build_html_report(url: str, output_dir: Path, captures: List[ComponentCapture]) -> Path:
    """Generate an HTML report linking screenshots with extracted content."""

    report_path = output_dir / "report.html"

    report_sections = []
    for capture in captures:
        html_section = f"""
        <section id="{capture.identifier()}" class="component-block">
          <header>
            <h2>Selector: <code>{capture.selector}</code> (index {capture.index})</h2>
            <p>Bounding box: {capture.bounding_box}</p>
          </header>
          <div class="component-body">
            <figure>
              <img src="{capture.screenshot_path.name}" alt="Screenshot of {capture.selector}" />
              <figcaption>Screenshot of {capture.selector} #{capture.index}</figcaption>
            </figure>
            <article>
              <h3>Extracted Text</h3>
              <pre>{capture.text_content.strip() or '(No text content detected)'}</pre>
              <details>
                <summary>Raw HTML</summary>
                <pre>{html_escape(capture.html_content)}</pre>
              </details>
            </article>
          </div>
        </section>
        """
        report_sections.append(html_section)

    report_html = f"""
    <!DOCTYPE html>
    <html lang="en">
      <head>
        <meta charset="utf-8" />
        <title>Scrape report for {html_escape(url)}</title>
        <style>
          body {{ font-family: Arial, sans-serif; margin: 2rem; background: #f7f7f9; color: #222; }}
          h1 {{ text-align: center; }}
          .component-block {{ background: #fff; border-radius: 8px; margin: 1.5rem 0; padding: 1rem 1.5rem; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
          .component-body {{ display: flex; gap: 1.5rem; flex-wrap: wrap; }}
          figure {{ max-width: 45%; min-width: 280px; }}
          figure img {{ width: 100%; border: 1px solid #ddd; border-radius: 4px; }}
          pre {{ background: #111; color: #f4f4f4; padding: 1rem; border-radius: 4px; overflow-x: auto; white-space: pre-wrap; word-break: break-word; }}
          details {{ margin-top: 1rem; }}
        </style>
      </head>
      <body>
        <h1>Component-wise scrape report</h1>
        <p><strong>URL:</strong> {html_escape(url)}<br />
        <strong>Generated at:</strong> {datetime.utcnow().isoformat()}Z<br />
        <strong>Total components captured:</strong> {len(captures)}</p>
        {''.join(report_sections) or '<p>No components were captured.</p>'}
      </body>
    </html>
    """

    report_path.write_text(report_html, encoding="utf-8")
    return report_path


def html_escape(value: str) -> str:
    """Escape a string for safe HTML embedding."""

    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def main() -> None:
    """Command-line entrypoint for scraping once or serving the API."""

    parser = argparse.ArgumentParser(description="Component-wise web scraper")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--url",
        help="Run a one-off scrape for the given URL and print the report metadata.",
    )
    group.add_argument(
        "--serve",
        action="store_true",
        help="Launch the FastAPI service so URLs can be POSTed to /scrape.",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("HOST", "0.0.0.0"),
        help="Host interface for --serve (default: 0.0.0.0).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", 8000)),
        help="Port for --serve (default: 8000).",
    )

    args = parser.parse_args()

    if args.url:
        result = asyncio.run(scrape_url(args.url))
        print(json.dumps(result, indent=2))
        return

    import uvicorn

    uvicorn.run(
        "webscarper:app",
        host=args.host,
        port=args.port,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
