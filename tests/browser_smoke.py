"""Optional Playwright browser check against the real-data smoke deployment."""

from argparse import ArgumentParser
from pathlib import Path
from time import monotonic, sleep

from dotenv import dotenv_values
import httpx
from playwright.sync_api import sync_playwright


def main():
    parser = ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--screenshots", type=Path)
    parser.add_argument("--wait", type=int, default=60)
    args = parser.parse_args()
    cfg = dotenv_values(args.env_file)
    credentials = {"username": cfg.get("DASHBOARD_USER") or "ems", "password": cfg["DASHBOARD_PASSWORD"]}
    deadline = monotonic() + args.wait
    with httpx.Client(base_url=args.url, timeout=3) as client:
        while True:
            try:
                if client.get("/healthz").is_success:
                    break
            except httpx.HTTPError:
                pass
            if monotonic() >= deadline:
                raise RuntimeError("The smoke deployment did not become healthy")
            sleep(1)
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    headings = {
        "Oversigt": "Oversigt", "7-døgns prognose": "7-døgns prognose",
        "Præcision": "Prognosepræcision", "Markedsanalyse": "Markedsanalyse", "Systemstatus": "Systemstatus",
    }
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        for width, height in ((1440, 1000), (390, 844)):
            context = browser.new_context(viewport={"width": width, "height": height}, http_credentials=credentials)
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(args.url)
            for label, heading in headings.items():
                page.get_by_role("navigation").get_by_role("link", name=label, exact=True).click()
                page.locator("main[aria-busy=false]").wait_for()
                page.get_by_role("heading", name=heading, exact=True).wait_for()
                assert page.locator("main p.error").count() == 0
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                if label == "Oversigt":
                    assert page.get_by_text("Spotpris nu", exact=True).count() == 1
                    plot = page.locator("canvas")
                    plot.focus()
                    plot.press("ArrowRight")
                    assert "Officiel" in page.locator(".chart-readout").inner_text()
                    if args.screenshots:
                        page.screenshot(path=str(args.screenshots / f"ems-{width}.png"), full_page=True)
                if label == "7-døgns prognose":
                    page.get_by_label("Sammenlign med").select_option("lightgbm")
                    page.locator(".legend").get_by_text("LightGBM", exact=True).wait_for()
                if label == "Præcision":
                    study = page.get_by_role("heading", name="Ugeforsøg · Vejrtimer og kendte priser").locator("../..")
                    study.wait_for()
                    horizon = study.get_by_label("Forsøgets prognosedøgn")
                    if horizon.count():
                        horizon.select_option("7")
                        study.get_by_role("columnheader", name="Tabt prisspænd").wait_for()
                    compare = page.get_by_role("heading", name="Officielle priser og tidligere prognoser").locator("../..")
                    compare.get_by_role("cell", name="4 døgn før", exact=True).wait_for()
                    compare.get_by_role("cell", name="6 døgn før", exact=True).wait_for()
                    compare.get_by_label("Sammenlign efter").select_option("issue")
                    compare.get_by_role("button", name="Vis kurver").click()
                    compare.get_by_role("heading", name="Gennemsnit for komplette døgn").wait_for()
                    compare.get_by_role("cell", name="4 døgn frem", exact=True).wait_for()
                    plot = compare.locator("canvas")
                    plot.focus()
                    hour_picker = compare.locator(".comparison-hour select")
                    initial = hour_picker.input_value()
                    plot.press("ArrowRight")
                    assert hour_picker.input_value() != initial
                    page.get_by_label("Prognosehorisont").select_option("7")
                    response = page.request.get(args.url + "/api/v1/forecast/accuracy?lead_day=7")
                    assert response.ok
            assert not errors, errors
            context.close()
            print(f"{width} px: five dashboard pages, chart keyboard control and model comparison passed")


if __name__ == "__main__":
    main()
