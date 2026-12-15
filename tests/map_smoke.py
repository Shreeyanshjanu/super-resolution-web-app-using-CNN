"""Opt-in live Esri / Earth Search test with a private demo server and no API key."""
import os
import socket
import tempfile
import threading
import time
from pathlib import Path

import uvicorn
from playwright.sync_api import sync_playwright, expect


def main():
    with tempfile.TemporaryDirectory(dir="outputs") as directory, socket.socket() as sock:
        os.environ.update(SRM_DEMO_MODE="1", SRM_DATA_ROOT=str(Path(directory).resolve()))
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config("backend.main:app", log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(150):
                if server.started:
                    break
                time.sleep(.1)
            with sync_playwright() as tools:
                browser = tools.chromium.launch(channel="msedge", headless=True)
                page = browser.new_page(viewport={"width": 1440, "height": 980})
                page.on("pageerror", lambda exc: print(exc, flush=True))
                page.goto(f"http://127.0.0.1:{port}", wait_until="domcontentloaded")
                page.click("#source-map")
                page.wait_for_selector("#picker-esri .leaflet-tile-loaded")
                page.select_option("#map-provider", "google")
                expect(page.locator("#maps-key")).to_be_visible()
                if os.environ.get("SRM_TEST_GOOGLE") == "1":
                    page.on("console", lambda msg: print("Google Maps error:", msg.text.split(" error: ")[1].split()[0])
                            if "Google Maps JavaScript API error: " in msg.text else None)
                    page.click("#load-google")
                    page.wait_for_selector("#picker-google .gm-style", timeout=20000)
                    page.wait_for_timeout(4500)
                    expect(page.locator("#picker-google")).to_be_visible()
                    expect(page.locator("#picker-google .gm-err-container")).to_have_count(0)
                    page.locator("#picker-google").click(position={"x": 340, "y": 280})
                else:
                    page.select_option("#map-provider", "esri")
                    page.locator("#picker-esri").click(position={"x": 340, "y": 280})
                expect(page.locator("#map-lat")).not_to_have_value("12.823")
                page.fill("#map-lat", "12.823")
                page.fill("#map-lng", "80.044")
                page.click("#locate button")
                with page.expect_response("**/api/scenes/from-map", timeout=150000) as response:
                    page.click("#fetch-scene")
                assert response.value.status == 201, response.value.text()
                expect(page.locator("#capture-note")).to_contain_text("Sentinel-2")
                expect(page.locator("#run-btn")).to_be_enabled()
                page.click("#run-btn")
                expect(page.locator("#view-results")).to_be_visible(timeout=30000)
                expect(page.locator("#img-before")).to_be_visible()
                print("Map -> real scene -> demo inference -> results passed.")
                browser.close()
        finally:
            server.should_exit = True
            thread.join(10)


if __name__ == "__main__":
    main()
