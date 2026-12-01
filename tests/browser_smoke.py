"""Smoke test the actual static project site with Playwright and installed Chromium."""

import argparse
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import expect, sync_playwright


def no_page_overflow(page):
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def check_links(page):
    for target in page.locator("a[href]").evaluate_all("(links) => links.map(a => a.href)"):
        current = urlparse(page.url)
        link = urlparse(target)
        if current.netloc != link.netloc:
            continue
        assert page.request.get(link._replace(fragment="").geturl()).ok, target
        if link.path == current.path and link.fragment:
            assert page.locator(f'[id="{link.fragment}"]').count() == 1, target


def case_study(page, base, screenshots):
    page.goto(base, wait_until="networkidle")
    expect(page.locator("#divergence")).to_contain_text("−1.19%")
    expect(page.locator("#divergence")).to_contain_text("+10.81%")
    expect(page.locator("#highlights")).to_contain_text("9.35% lower")
    expect(page.locator("#official-summary")).to_contain_text("35,785")
    expect(page.locator("#official-table tbody tr")).to_have_count(6)
    expect(page.locator("#sequential-note")).to_contain_text("−0.39% to +0.13%")
    no_page_overflow(page)
    check_links(page)
    page.keyboard.press("Tab")
    expect(page.get_by_role("link", name="Skip to content")).to_be_focused()
    page.locator("h1").click()
    if screenshots:
        page.screenshot(path=str(screenshots / "case-study.png"), animations="disabled")
    page.get_by_role("link", name="Try the ordering demo").click()
    expect(page.locator("#modules")).to_be_visible()


def demo(page, screenshots):
    expect(page.locator("#forecast-chart svg")).to_be_visible()
    expect(page.locator("#opt-summary")).to_contain_text("80.0%")
    expect(page.locator("#all-scenarios tbody tr")).to_have_count(17)
    expect(page.locator("#metric-table tbody tr")).to_have_count(6)
    expect(page.locator("#ledger tbody tr")).to_have_count(42)
    no_page_overflow(page)
    check_links(page)
    if screenshots:
        page.screenshot(path=str(screenshots / "demo.png"), animations="disabled")
        page.locator("#optimizer").screenshot(path=str(screenshots / "optimizer.png"), animations="disabled")
    page.select_option("#series", "2")
    expect(page.locator("#opt-context")).to_contain_text("Higher volume")
    page.select_option("#origin", "2025-07-07")
    page.select_option("#family", "ridge")
    page.select_option("#features", "standard")
    page.select_option("#days", "3")
    expect(page.locator("#forecast-table tbody tr")).to_have_count(17)
    expect(page.locator("#forecast-chart .legend")).to_contain_text("Ridge")
    page.select_option("#days", "1")
    expect(page.locator("#forecast-chart svg circle")).to_have_count(2)
    pointer = page.locator("#forecast-chart svg")
    pointer.hover(position={"x": 50, "y": 50})
    chart_picker = page.locator("#forecast-chart input")
    chart_picker.focus()
    chart_picker.press("ArrowRight")
    assert page.locator("#forecast-chart .chart-tooltip").inner_text().startswith("2025-")
    page.select_option("#order-model", "boost_stockout")
    page.select_option("#order-method", "direct")
    quantity = page.locator("#opt-summary strong").nth(2).inner_text()
    page.select_option("#shortage", "9")
    expect(page.locator("#opt-summary")).to_contain_text("90.0%")
    assert float(page.locator("#opt-summary strong").nth(2).inner_text()) >= float(quantity)
    page.select_option("#overage", "4")
    expect(page.locator("#opt-note")).to_contain_text("quantile was not issued")
    expect(page.locator("#opt-summary strong").nth(2)).to_have_text("—")
    page.select_option("#order-method", "point")
    expect(page.locator("#opt-note")).to_contain_text("retrospective loss")
    page.select_option("#order-method", "direct")
    page.select_option("#shortage", "1")
    page.select_option("#overage", "9")
    expect(page.locator("#opt-summary")).to_contain_text("10.0%")
    expect(page.locator("#opt-summary strong").nth(2)).not_to_have_text("—")
    page.select_option("#comparison", "buffered")
    expect(page.locator("#contrast-note")).to_contain_text("Prespecified controlled primary")
    page.select_option("#contrast-ratio", "2")
    expect(page.locator("#contrast-table")).to_contain_text("Mean order loss")
    page.select_option("#replay-scenario", "l2-r3-b4|complete")
    expect(page.locator("#replay-setting")).to_contain_text("direct protection 5 days")
    page.select_option("#replay-scenario", "l1-r1-b4|terminal_holding")
    expect(page.locator("#pipeline")).to_contain_text("extra terminal charge")
    page.select_option("#aggregate-scenario", "l1-r1-b4|terminal_holding")
    expect(page.locator("#aggregate-note")).to_contain_text("terminal charge")
    page.select_option("#aggregate-sort", "fill")
    expect(page.locator("#aggregate-table")).to_contain_text("Simulated fill")
    page.select_option("#metrics-set", "calibration:3")
    expect(page.locator("#metric-table")).to_contain_text("80% interval coverage")
    expect(page.locator("#official-sort")).to_be_disabled()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8000/")
    parser.add_argument("--channel", default="chrome")
    parser.add_argument("--screenshots", type=Path, default=Path("outputs/verification/screenshots"))
    args = parser.parse_args()
    args.screenshots.mkdir(parents=True, exist_ok=True)
    base = args.base.rstrip("/") + "/"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel, headless=True)
        errors = []
        desktop = browser.new_page(viewport={"width": 1440, "height": 1000})
        desktop.on("pageerror", lambda error: errors.append(str(error)))
        desktop.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
        desktop.on("response", lambda response: errors.append(response.url) if response.status >= 400 else None)
        case_study(desktop, base, args.screenshots)
        demo(desktop, args.screenshots)
        desktop.goto(base + "technical.html")
        expect(desktop.locator("h1")).to_have_text("How the evidence was built")
        check_links(desktop)
        for width in (390, 768):
            mobile = browser.new_page(viewport={"width": width, "height": 844}, has_touch=width == 390)
            mobile.on("pageerror", lambda error: errors.append(str(error)))
            mobile.goto(base, wait_until="networkidle")
            no_page_overflow(mobile)
            expect(mobile.locator("#divergence")).to_contain_text("+10.81%")
            if width == 390:
                mobile.screenshot(path=str(args.screenshots / "case-mobile.png"))
            mobile.goto(base + "demo/")
            expect(mobile.locator("#modules")).to_be_visible()
            no_page_overflow(mobile)
            mobile.select_option("#shortage", "2")
            expect(mobile.locator("#opt-summary")).to_contain_text("66.7%")
            if width == 390:
                mobile.screenshot(path=str(args.screenshots / "demo-mobile.png"))
                mobile.locator("#forecast-chart").screenshot(path=str(args.screenshots / "forecast-mobile.png"))
            mobile.close()
        assert not errors, errors
        broken = browser.new_page()
        broken.route("**/assets/data/*.json", lambda route: route.abort())
        broken.goto(base + "demo/")
        expect(broken.locator("#error")).to_be_visible()
        expect(broken.locator("#modules")).to_be_hidden()
        browser.close()
    print(f"{args.channel}: desktop, 768px and 390px layouts, links, demo controls, keyboard and error state passed")


if __name__ == "__main__":
    main()
