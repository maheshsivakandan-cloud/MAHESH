"""
Keeps the Streamlit Community Cloud app awake: opens it in a headless browser (a real visit, which is what
Streamlit counts as activity) and, if the app is asleep, clicks the wake-up button and waits until it loads.
Run by .github/workflows/keep-awake.yml every 4 hours.

    python scripts/keep_awake.py [URL]
"""
import sys
import time

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "https://malaysia-flood-risk-dashboard.streamlit.app/"
WAKE_TEXT = "get this app back up"          # button on Streamlit's "This app has gone to sleep" page
READY_TEXT = "Flood Risk Outlook"


def app_text(page):
    """Text of the app, which Streamlit Cloud renders inside an iframe."""
    parts = []
    for fr in page.frames:
        try:
            parts.append(fr.inner_text("body", timeout=2000))
        except Exception:
            pass
    return "\n".join(parts)


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(URL, wait_until="domcontentloaded", timeout=90_000)
        woke = False
        for _ in range(60):                       # up to ~5 minutes in total
            text = app_text(page)
            if READY_TEXT in text and WAKE_TEXT not in text.lower():
                print(f"App is up{' (woken from sleep)' if woke else ''}: {URL}")
                time.sleep(20)                    # stay a little, like a short visit
                browser.close()
                return
            btn = page.get_by_role("button", name="get this app back up", exact=False)
            if not woke and btn.count():
                print("App was asleep: clicking the wake-up button")
                btn.first.click()
                woke = True
            time.sleep(5)
        print("App did not finish loading within 5 minutes")
        print(app_text(page)[:500])
        browser.close()
        sys.exit(1)


if __name__ == "__main__":
    main()
