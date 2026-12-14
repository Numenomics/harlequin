"""Run with uv run --with playwright python eval/tests/check_browser.py (system Chromium)."""

import json
import os
import shutil
import threading
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
INPUTS = ROOT.parents[1] / "apin/data/colab_runs"


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@contextmanager
def site():
    with ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(Handler, directory=WEB)
    ) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/"
        finally:
            server.shutdown()
            thread.join()


def check(page, where):
    issues = page.evaluate("""() => {
        const bad = [];
        if (/NaN|undefined/.test(document.body.innerHTML)) bad.push('invalid value');
        if (document.documentElement.scrollWidth > innerWidth) bad.push('page overflow');
        for (const el of document.querySelectorAll('.matrix, .matrix button, .matrix td, .matrix th, .scroll, .summary')) {
            if (el.scrollWidth > el.clientWidth + 1)
                bad.push([el.className || el.tagName,el.textContent.trim().slice(0,20),el.scrollWidth,el.clientWidth]);
        }
        return bad;
    }""")
    assert not issues, (where, issues[:8])


def capture(page, name):
    if os.getenv("EVAL_SCREENSHOTS"):
        page.screenshot(path=ROOT / f"{name}.jpg", quality=55)


def measures(page, count, where):
    choices = page.locator("#metric option").evaluate_all(
        "els => els.map(el => el.value)"
    )
    assert len(choices) == count
    for key in choices:
        page.select_option("#metric", key)
        check(page, (where, key))


def exercise(browser, url, width):
    page = browser.new_page(
        viewport={"width": width, "height": 970}, color_scheme="light"
    )
    page.set_default_timeout(4000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.goto(url)
    page.wait_for_selector(".matrix")
    page.evaluate("document.fonts.ready")
    assert page.title() == "Cascade benchmarks"
    assert page.locator("#spine-svg .plot-row").count() == 9
    capture(page, f"initial{width}")
    check(page, width)
    page.click("#summary")
    assert not page.is_visible("#spine-svg")
    page.click("#summary")
    page.click("#theme")
    assert page.locator("html").get_attribute("data-theme") == "dark"
    page.click(".matrix .cell")
    page.click("[data-sort=wall_s]")
    page.click("summary")
    assert "T₅" in page.inner_text("details")
    for lane in ["cpu-1", "cpu-8"]:
        page.click(f"[data-lane={lane}]")
        measures(page, 5, lane)
        assert "iid@" in page.inner_text(".matrix tbody")
    capture(page, f"dark{width}")
    page.click(".target [data-target=holdout_crossed_hierarchy_20d]")
    assert "Sealed" in page.inner_text("#inspect")
    page.click("#theme")
    page.click('[data-suite="1"]')
    measures(page, 5, "Friends")
    page.click("[data-view=predictive]")
    measures(page, 5, "predictions")
    for i, count in enumerate([9, 9, 3]):
        page.locator(".matrix .target button").nth(i).click()
        assert page.locator("#bnn-svg .point").count() == count
        check(page, i)
    capture(page, f"bnn{width}")
    page.click("[data-view=posterior]")
    page.click('[data-suite="2"]')
    assert "FP64" in page.inner_text(".gpu") and "Cascade" in page.inner_text(".gpu")
    measures(page, 10, "gpu")
    page.locator("[data-gpu]").first.click()
    capture(page, f"gpu{width}")
    page.click('[data-suite="3"]')
    assert page.locator(".suites button").count() == 5
    assert page.locator("#spine-svg .plot-row").count() == 15
    assert "Prism" in page.inner_text(".matrix") and "BF" in page.inner_text(".matrix")
    measures(page, 6, "sbi")
    page.click("[data-sort=es_skill]")
    assert "N = 2,000" in page.inner_text("details")
    page.click("[data-sbi=amortized]")
    assert page.locator("#spine-svg .plot-row").count() == 21
    measures(page, 6, "amortized")
    capture(page, f"sbi{width}")
    page.click("[data-sbi=sbi]")
    page.click('[data-suite="4"]')
    assert page.locator("#spine-svg .plot-row").count() == 9
    assert "PFN" in page.inner_text(".matrix") and "TabPFN" in page.inner_text(".matrix")
    measures(page, 6, "pfn_declared")
    page.click("[data-sort=energy_score]")
    assert "De Finetti" in page.inner_text("details")
    page.click("[data-pfn=blind]")
    assert page.locator("#spine-svg .plot-row").count() == 7
    measures(page, 6, "pfn_blind")
    capture(page, f"pfn{width}")
    page.click("[data-pfn=declared]")
    for rev in ["9ed045a", "3c665b32", "bcddd967", "4527f33"]:
        page.select_option("#release", rev)
        page.wait_for_selector(".archived")
        assert "bulk ESS" in page.inner_text("main")
        with page.expect_download() as download:
            page.click("#download")
        payload = download.value.path().read_bytes()
        assert json.loads(payload)["atlas"]["cells"]
        assert json.loads(payload)["rev"] == rev
        page.click("#return")
        page.wait_for_selector(".matrix")
    with page.expect_download() as download:
        page.click("#download")
    assert (
        download.value.path().read_bytes()
        == (WEB / "data/releases/v05_sota.json").read_bytes()
    )
    if INPUTS.is_dir():
        for stem, selector in [
            ("cpu1_dev", ".matrix"),
            ("friends_applied", ".views"),
            ("gput4_dev", ".gpu"),
        ]:
            path = INPUTS / f"sota_bakeoff_{stem}.json"
            page.set_input_files("#file", path)
            page.wait_for_function(
                "name => document.querySelector('#source').textContent.includes(name)",
                arg=path.name,
            )
            assert "Cascade" in page.inner_text(
                selector if selector != ".views" else ".matrix"
            )
            check(page, stem)
            with page.expect_download() as download:
                page.click("#download")
            assert download.value.path().read_bytes() == path.read_bytes()
            if stem == "friends_applied":
                page.click("[data-view=predictive]")
                assert page.is_visible("#return")
                check(page, "uploaded BNN")
        prism_path = INPUTS / "prism_lighthouse_sbi_results.json"
        if prism_path.is_file():
            page.set_input_files("#file", prism_path)
            page.wait_for_function(
                "name => document.querySelector('#source').textContent.includes(name)",
                arg=prism_path.name,
            )
            assert "Prism" in page.inner_text(".matrix")
            check(page, "uploaded prism_sbi")
        pfn_path = INPUTS / "pfn_ppd_sota_results.json"
        if pfn_path.is_file():
            page.set_input_files("#file", pfn_path)
            page.wait_for_function(
                "name => document.querySelector('#source').textContent.includes(name)",
                arg=pfn_path.name,
            )
            assert "PFN" in page.inner_text(".matrix")
            check(page, "uploaded pfn_ppd")
    sample = {
        "method": "numenomics",
        "arena": "posterior",
        "metrics": {"target": "custom", "min_ess": 51},
    }
    page.set_input_files(
        "#file",
        {
            "name": "run.json",
            "mimeType": "application/json",
            "buffer": json.dumps(sample).encode(),
        },
    )
    page.wait_for_selector(".archived")
    assert "Cascade" in page.inner_text(".archived")
    page.click("#return")
    page.wait_for_selector(".matrix")
    page.emulate_media(color_scheme="dark")
    page.reload()
    page.wait_for_selector(".matrix")
    assert page.locator("html").get_attribute("data-theme") == "dark"
    assert not errors, errors
    page.close()
    print(
        f"{width}px passed. No console errors, invalid values or horizontal overflow."
    )


if __name__ == "__main__":
    with site() as url, sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=shutil.which("chromium"))
        try:
            for width in [1280, 728]:
                exercise(browser, url, width)
        finally:
            browser.close()
