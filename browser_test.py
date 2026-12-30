"""End-to-end dashboard check against a running local server."""
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright
from engine import sample


def exercise(page, folder):
    files = []
    for i in range(10):
        path = Path(folder, f"{i}.png")
        sample(i + 400)[0].save(path)
        files.append(path)

    page.goto("http://127.0.0.1:8000")
    page.wait_for_selector(".item")
    assert page.locator(".item").count() == 6
    page.screenshot(path="dashboard.png", full_page=True)
    page.locator("#metrics").click()
    page.locator("#close").click()
    page.locator("#train").click()
    with page.expect_file_chooser() as chooser:
        page.locator("#pick").click()
    chooser.value.set_files(files[:8])
    page.wait_for_function("document.querySelector('#model').textContent.includes('Custom')")
    with page.expect_file_chooser() as chooser:
        page.locator("#choose").click()
    chooser.value.set_files(files[8:])
    page.wait_for_selector(".item")
    assert page.locator(".item").count() == 2
    page.locator("#factor").press("ArrowRight")
    page.locator("#apply").click()
    page.wait_for_function("document.querySelector('#apply').disabled === false")
    for control in ["csv", "json", "save"]:
        with page.expect_download() as download:
            page.locator("#" + control).click()
        assert download.value.path().stat().st_size > 0
    page.set_viewport_size({"width": 375, "height": 800})
    assert page.evaluate("document.body.scrollWidth") <= 375


if __name__ == "__main__":
    with sync_playwright() as pw, TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(headless=True)
        try:
            exercise(browser.new_page(viewport={"width": 1350, "height": 950}), tmp)
        finally:
            browser.close()
