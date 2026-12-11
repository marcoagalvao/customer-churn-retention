"""Capture README screenshots of every app tab and fail on any Streamlit exception.

Usage (with the app running):
    streamlit run app/streamlit_app.py --server.port 8517
    python scripts/capture_screenshots.py http://localhost:8517
"""

from __future__ import annotations

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ASSETS = Path(__file__).resolve().parents[1] / "docs" / "assets"
TABS = [
    ("Score a customer", "01_score_customer.png"),
    ("Batch scoring", "02_batch_scoring.png"),
    ("Retention economics", "03_retention_economics.png"),
    ("Model card", "04_model_card.png"),
]


def settle(page) -> None:
    page.wait_for_timeout(800)
    page.wait_for_function(
        "() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=60_000
    )
    page.wait_for_timeout(1500)


def main(url: str) -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1640}, device_scale_factor=1.5)
        page.goto(url, wait_until="networkidle")
        page.get_by_text("Customer Retention Studio").first.wait_for(timeout=60_000)
        settle(page)
        page.get_by_role("button", name="New fiber customer · e-check").click()
        settle(page)
        for tab, filename in TABS:
            page.get_by_role("tab", name=tab).click()
            settle(page)
            errors = page.locator("[data-testid='stException']")
            if errors.count():
                print(f"Exception on tab {tab!r}:\n{errors.first.inner_text()}")
                return 1
            page.screenshot(path=str(ASSETS / filename), full_page=False)
            print(f"saved {filename}")
        browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8517"))
