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
INPUTS = Path(os.getenv("EVAL_INPUTS", ROOT.parents[1] / "apin/data/colab_runs"))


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


def check_contenders(page, view, width):
    block = json.loads((WEB / "data/releases/v05_prism_sbi.json").read_text())
    roster = block[f"{view}_methods"]
    assert len(roster) == (15 if view == "sbi" else 21)
    assert page.locator("#spine-svg .plot-row").count() == len(roster)
    for selector in ("#spine-svg .plot-row", "#inspect tr"):
        assert "control" in page.locator(f"{selector}[data-engine=prior_only_control]").text_content().lower()
    metrics = page.locator("#metric option").evaluate_all("els => els.map(el => el.value)")
    assert len(metrics) == 6
    size = 7 if width >= 1100 else 4
    seen = []
    for start in range(0, len(roster), size):
        if start:
            page.locator("[data-page=next]").press("Enter")
            assert page.locator("[data-page=next]:focus").count()
        ids = page.locator(".matrix thead [data-engine]").evaluate_all("els => els.map(el => el.dataset.engine)")
        end = min(start + size, len(roster))
        assert len(ids) == end - start
        assert f"{start + 1}–{end} of {len(roster)}" in page.inner_text(".pager")
        if "prior_only_control" in ids:
            assert "control" in page.inner_text(".matrix thead [data-engine=prior_only_control]").lower()
        seen.extend(ids)
        for key in metrics:
            page.select_option("#metric", key)
            check(page, (width, view, start, key))
            page.evaluate("""([view, key]) => {
                const expected = EvalResults.benchmarkRows(current.data).filter(r => r.track === view);
                const trs = document.querySelectorAll(".matrix tbody tr");
                const probe = document.createElement("span");
                probe.style.color = "var(--best)";
                document.body.append(probe);
                const green = getComputedStyle(probe).color;
                probe.remove();
                if (trs.length !== expected.length) throw Error("missing rows");
                for (const tr of trs) {
                    const target = tr.querySelector(".target button").dataset.target;
                    const row = expected.find(r => r.target === target);
                    const wins = EvalResults.winners(row, key);
                    const cell = tr.querySelector(".winner");
                    const buttons = cell.querySelectorAll("button");
                    const fail = msg => { throw Error([target, key, msg].join(" ")); };
                    if (!cell.checkVisibility() || !cell.offsetWidth) fail("hidden Best");
                    if (!wins.size) {
                        if (tr.querySelector(".best") || buttons.length ||
                            !["No ref", "Unavailable"].includes(cell.innerText)) fail("invented winner");
                        continue;
                    }
                    if (!cell.matches(".best") || buttons.length !== wins.size) fail("winner count");
                    for (const td of tr.querySelectorAll("td.best"))
                        if (getComputedStyle(td).backgroundColor !== green) fail("winner background");
                    if (new Set([...buttons].map(b => b.dataset.engine)).size !== wins.size) fail("duplicate tie");
                    for (const b of buttons) {
                        const id = b.dataset.engine;
                        if (!wins.has(id) || b.dataset.target !== target || !b.checkVisibility() ||
                            !b.textContent.includes(EvalResults.engineName(id))) fail("incorrect Best");
                    }
                    const values = EvalResults.candidatesFor(row, key).map(([, m]) => EvalResults.measure(m, key));
                    const lo = Math.min(0, ...values), hi = Math.max(0, ...values);
                    for (const b of tr.querySelectorAll(".cell")) {
                        const id = b.dataset.engine;
                        if (b.parentElement.matches(".best") !== wins.has(id)) fail("contender highlight");
                        const track = b.querySelector(".track");
                        if (track) {
                            const value = EvalResults.measure(row.methods[id], key);
                            const pct = parseFloat(track.style.getPropertyValue("--value"));
                            if (Math.abs(pct - 100 * (value - lo) / (hi - lo || 1)) > 1e-6) fail("page scale");
                        }
                    }
                }
            }""", [view, key])
    assert sorted(seen) == sorted(roster)
    assert page.locator("[data-page=next]").is_disabled()
    page.click("[data-page=prev]")
    assert page.locator("[data-page=prev]:focus").count()
    page.select_option("#metric", "energy_score")
    page.click("#spine-svg [data-engine=prior_only_control]")
    assert page.locator(".matrix .cell[data-engine=prior_only_control]:focus").count()
    page.locator("#spine-svg [data-engine=prism]").press("Space")
    assert page.locator(".matrix .cell[data-engine=prism]:focus").count()
    if view == "sbi":
        page.locator(".target [data-target=slcp]").click()
        assert "SLCP" in page.inner_text("#inspect h2")
        page.locator(".winner [data-target=slcp_distractors]").press("Enter")
        assert page.locator(".matrix .cell[data-engine=sbi_simformer]:focus").count()
        assert "SLCP + distractors" in page.inner_text("#inspect h2")
        for resized in [728 if width == 1280 else 1280, width]:
            page.set_viewport_size({"width": resized, "height": 970})
            page.wait_for_function(
                "size => document.querySelectorAll('.matrix thead [data-engine]').length === size",
                arg=7 if resized == 1280 else 4,
            )
            assert page.locator(".matrix .cell[data-engine=sbi_simformer]:focus").count()
            check(page, ("resize", resized))
        page.click("[data-page=prev]")
        capture(page, f"sbi_track{width}")
    else:
        assert "0.1551" in page.inner_text(".winner [data-target=amortized_linear_4d]")
        assert "0.1568" in page.inner_text(".cell[data-target=amortized_linear_4d][data-engine=prism]")


def check_frontier_upload(page):
    sample = {
        "schema_version": "prism.sbi_bench.v2",
        "n_sim": 1234,
        "timeout_policy": "unconstrained",
        "oracle_polisher": "test-polisher",
        "tiers": ["frontier"],
        "track_a_sbi": [
            {"family_id": "frontier_new_family", "method_id": method, "split": "frontier", "status": status}
            for method, status in [("prism", "timeout"), ("second", "skipped"), ("third", "error")]
        ],
    }
    page.set_input_files("#file", {
        "name": "frontier.json", "mimeType": "application/json", "buffer": json.dumps(sample).encode(),
    })
    page.wait_for_selector(".target [data-target=frontier_new_family]")
    assert "Frontier" in page.inner_text(".matrix")
    assert page.inner_text(".winner") == "Unavailable"
    for status in ("Timeout", "Skipped", "Error"):
        assert status in page.inner_text("#inspect")
    for value in ("N = 1,234", "unconstrained", "test-polisher", "frontier"):
        assert value in page.text_content("details")
    check(page, "frontier upload")
    page.set_input_files("#file", WEB / "data/releases/v05_prism_sbi.json")
    page.wait_for_selector(".target [data-target=two_moons]")
    check(page, "companion upload")
    page.click("#return")
    page.wait_for_selector("[data-suite='0']")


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
    check_contenders(page, "sbi", width)
    page.click("[data-sort=es_skill]")
    assert "N = 2,000" in page.inner_text("details")
    page.click("[data-sbi=amortized]")
    assert page.locator("#spine-svg .plot-row").count() == 21
    check_contenders(page, "amortized", width)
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
    check_frontier_upload(page)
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
