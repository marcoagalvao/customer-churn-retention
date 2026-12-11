"""Keep the Streamlit Community Cloud app awake and verify it renders without errors."""

from __future__ import annotations

import os
import re
import sys
import time

from playwright.sync_api import sync_playwright

APP_URL = os.environ.get(
    "STREAMLIT_APP_URL", "https://customer-churn-retention-marcoagalvao.streamlit.app/"
)
EXPECTED_TEXT = os.environ.get("STREAMLIT_EXPECTED_TEXT", "Customer Retention Studio")
BOOT_TIMEOUT_SECONDS = int(os.environ.get("STREAMLIT_BOOT_TIMEOUT", "180"))


def _click_wake_button(page) -> bool:
    """Click Streamlit Cloud's 'get this app back up' button if the app is asleep."""
    pattern = re.compile(r"get this app back up", re.I)
    for frame in [page.main_frame, *page.frames]:
        try:
            button = frame.get_by_role("button", name=pattern)
            if button.count() and button.first.is_visible():
                print("App is asleep; waking it up.")
                button.first.click()
                return True
        except Exception:
            continue
    return False


def _status(page) -> tuple[bool, bool]:
    """Return (expected text found, Streamlit exception found) across frames."""
    found = failed = False
    for frame in [page.main_frame, *page.frames]:
        try:
            found |= frame.get_by_text(EXPECTED_TEXT, exact=False).count() > 0
            failed |= frame.locator("[data-testid='stException']").count() > 0
        except Exception:
            continue
    return found, failed


def main() -> int:
    print(f"Checking {APP_URL}")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        page.goto(APP_URL, wait_until="domcontentloaded", timeout=60_000)
        woke = False
        deadline = time.monotonic() + BOOT_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            found, failed = _status(page)
            if failed:
                print("ERROR: Streamlit exception on the live app.")
                return 1
            if found:
                time.sleep(8)  # keep the session open briefly so the visit counts
                print(f"OK: app {'woken and ' if woke else ''}verified.")
                return 0
            if not woke and _click_wake_button(page):
                woke = True
            time.sleep(3)
        print(f"ERROR: '{EXPECTED_TEXT}' not found within {BOOT_TIMEOUT_SECONDS}s.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
