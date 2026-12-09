"""Capture dashboard screenshots into ``docs/images/``.

Two figures, from one app session so the ~95 s drilling resample is paid once:
the field overview part-way through a production replay, and the live drilling
panel paused on a flagged event.

Drives the real Streamlit app in an installed Chrome via Playwright, so the
figures in the README are reproducible rather than hand-grabbed. Everything on
screen comes from the persisted artefacts under ``models/`` - nothing is
refitted and no data is read that the app would not read itself.

Not a runtime dependency. Once, into whatever environment you run this from::

    pip install playwright

No browser bundle is downloaded: the script asks Playwright for the Chrome or
Edge already on the machine.

    python scripts/capture_dashboard.py

Opening the drilling panel resamples 419,747 rows, so a run takes a couple of
minutes. The server is started and stopped by this script on a free port, so
it does not disturb a dashboard you already have running.
"""

from __future__ import annotations

import argparse
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "images"

#: Which event to jump to, as typed into the selector's filter box. #7 is the
#: longest at 13 bins, which gives the pause below room to land; the short
#: three-bin events are on screen for barely a second at the default refresh.
EVENT_FILTER = "#7"

#: How many times to re-jump if the pause lands after the banner has gone.
MAX_ATTEMPTS = 3

#: Viewport. Wide enough that the five gauges do not clip their tick labels,
#: and in the same range as the other figures in docs/images. Left in the
#: default light theme, which those figures also use.
VIEWPORT = {"width": 1500, "height": 1400}

#: Sliders in sidebar DOM order. They are ``input[type=range]`` carrying the
#: human label in ``aria-valuetext`` - not ``aria-valuenow``, which reads
#: empty on the select_sliders.
SLIDER_PRODUCTION_SPEED = 0
SLIDER_PRODUCTION_TICKS = 3

#: Replay far enough in that the traffic lights differ. The window runs
#: 2015-01-01 to 2016-09-17 and was chosen because F-14 waters out across it;
#: stopping in the first weeks would show five identical green lights.
#:
#: A date rather than a wall-clock budget, so the figure is the same whatever
#: the machine. Each refresh redraws five gauges and a bar chart, which is the
#: real cost - about a year of replay per two and a half minutes.
FIELD_TARGET_DATE = "2016-01-01"

#: Pause the drilling replay the moment the banner renders. Each flagged bin
#: is on screen for one refresh, so without this the capture is a race the
#: screenshot usually loses.
PAUSE_ON_BANNER_JS = r"""
() => {
  if (window.__capObs) window.__capObs.disconnect();
  window.__capSeen = null;
  window.__capObs = new MutationObserver(() => {
    const t = document.body.innerText;
    const a = t.match(/ANOMALY FLAGGED.*/);
    if (!a || window.__capSeen) return;
    const pause = [...document.querySelectorAll('button')]
      .filter(b => b.innerText.trim() === 'Pause');
    if (pause.length >= 2) { window.__capSeen = a[0]; pause[1].click(); }
  });
  window.__capObs.observe(document.body, {
    childList: true, subtree: true, characterData: true,
  });
}
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_server(port: int, timeout: float = 120.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket() as sock:
            sock.settimeout(1.0)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(1.0)
    raise TimeoutError(f"streamlit did not bind port {port} within {timeout:.0f}s")


def _start_server(port: int) -> subprocess.Popen:
    return subprocess.Popen(
        [
            sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "main.py"),
            "--server.port", str(port),
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false",
        ],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _launch_browser(playwright):
    """Use an installed browser rather than downloading one."""
    errors = []
    for channel in ("chrome", "msedge"):
        try:
            return playwright.chromium.launch(channel=channel, headless=True)
        except Exception as exc:  # noqa: BLE001 - report all attempts together
            errors.append(f"{channel}: {exc}")
    raise RuntimeError(
        "no installed Chrome or Edge found. Either install one, or run "
        "`playwright install chromium` to fetch a bundled browser.\n"
        + "\n".join(errors)
    )


def _scroll_to_top(page) -> None:
    """Put the page back to the top before shooting it.

    Focusing a slider scrolls it into view, which left the first capture
    starting half way down the sidebar with the title cut off. The sidebar
    scrolls in its own container, so the window alone is not enough.
    """
    page.evaluate(
        """() => {
          window.scrollTo(0, 0);
          document.querySelectorAll('*').forEach(el => {
            if (el.scrollTop > 0) el.scrollTop = 0;
          });
        }"""
    )
    page.wait_for_timeout(600)


def _slider_label(page, index: int) -> str:
    """The human label of a sidebar slider.

    Streamlit renders these as ``input[type=range]``; the readable value lives
    in ``aria-valuetext`` ("1 day / sec"), while ``aria-valuenow`` is empty on
    the select_sliders.
    """
    slider = page.get_by_role("slider").nth(index)
    return str(slider.get_attribute("aria-valuetext") or "")


def _set_slider_to_max(page, index: int) -> str:
    """Push a sidebar slider to its maximum.

    Focused rather than clicked: the thumb sits under an overlay div that
    intercepts pointer events, so a click never reaches it.
    """
    page.get_by_role("slider").nth(index).focus()
    page.keyboard.press("End")
    page.wait_for_timeout(1_200)
    return _slider_label(page, index)


def _production_date(page) -> str:
    """The replayed date, read from the panel rather than the sidebar.

    The sidebar redraws only on a full rerun, so its "Sim time" caption and
    tick counter sit frozen at the values they had when Play was pressed while
    the fragment goes on advancing the clock. Polling those reads 0 for ever.
    """
    found = re.search(
        r"Simulated production time: (\d{4}-\d{2}-\d{2})", page.inner_text("body")
    )
    return found.group(1) if found else ""


def capture_field_overview(page, out: Path) -> str:
    """Replay production to a date where the wells differ, then shoot it.

    The panel renders the twin's current snapshot, so it is blank until the
    replay has ticked. It is run at the fastest preset and stopped on a date
    rather than after a fixed wait, so the figure does not depend on how
    quickly the machine happens to run.
    """
    page.get_by_text("Field overview", exact=True).first.click()
    page.wait_for_timeout(1_000)

    speed = _set_slider_to_max(page, SLIDER_PRODUCTION_SPEED)
    # Speed alone is not enough: the per-refresh tick cap binds first. At the
    # default 50 a refresh covers 10 days rather than the 30 the speed asks
    # for, which turns this capture into a four-minute wait.
    ticks = _set_slider_to_max(page, SLIDER_PRODUCTION_TICKS)
    print(f"  production speed {speed}, up to {ticks} ticks per refresh")
    page.get_by_role("button", name="Play").first.click()

    # Generous, because throughput swings by a factor of two with load: two
    # runs of this script covered 510 and 300 days in the same four minutes.
    deadline = time.monotonic() + 600
    last_reported = ""
    while time.monotonic() < deadline:
        current = _production_date(page)
        if current and current >= FIELD_TARGET_DATE:
            break
        if current and current[:7] != last_reported[:7]:
            last_reported = current
            print(f"    {current}")
        page.wait_for_timeout(2_000)
    else:
        raise TimeoutError(
            f"replay never reached {FIELD_TARGET_DATE} "
            f"(stopped at {_production_date(page) or 'no ticks at all'})"
        )

    page.get_by_role("button", name="Pause").first.click()
    page.wait_for_timeout(3_000)  # let the gauges settle after the last tick
    _scroll_to_top(page)

    out.parent.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(out))
    return _production_date(page)


def _select_event(page, wanted: str) -> str:
    """Choose an event in the jump selector, returning its label.

    The sidebar's well selector is a combobox too, so the right one is found
    by what its options look like rather than by position - and the option is
    clicked rather than typed, since typing into the filter box never
    registered the selection.
    """
    combos = page.get_by_role("combobox")
    for index in range(combos.count()):
        combos.nth(index).click()
        page.wait_for_timeout(1_200)
        option = page.get_by_role("option").filter(has_text=wanted)
        if option.count():
            label = option.first.inner_text()
            option.first.click()
            page.wait_for_timeout(1_500)
            return label.strip()
        page.keyboard.press("Escape")
        page.wait_for_timeout(800)
    raise RuntimeError(f"no event matching {wanted!r} in the jump selector")


def _banner_text(page) -> str:
    """The alert currently on screen, or "" if the replay has moved past it."""
    found = page.evaluate(
        "() => (document.body.innerText.match(/ANOMALY FLAGGED.*/) || [''])[0]"
    )
    return str(found)


def capture_drilling_anomaly(page, out: Path) -> str:
    """Open the drilling panel, jump to an event, and shoot the banner."""
    page.get_by_text("Live drilling", exact=True).first.click()
    # First open resamples 419,747 rows (~95 s); the selector is the signal.
    page.get_by_text("Jump to a flagged event").first.wait_for(timeout=300_000)
    page.wait_for_timeout(2_000)

    print(f"  selected {_select_event(page, EVENT_FILTER)}")

    # The pause click can land a refresh or two after the banner appeared, so
    # the banner is re-checked at capture time rather than assumed. Re-jumping
    # is cheap: the seek is O(1) and the resample is already paid for.
    for attempt in range(1, MAX_ATTEMPTS + 1):
        page.evaluate(PAUSE_ON_BANNER_JS)
        page.get_by_role("button", name="Go").click()
        page.get_by_text("ANOMALY FLAGGED").first.wait_for(timeout=120_000)
        page.wait_for_timeout(2_500)  # let the gauges and trend finish drawing

        banner = _banner_text(page)
        if banner:
            _scroll_to_top(page)
            out.parent.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(out))
            return banner
        print(f"  banner gone before the shot, re-jumping ({attempt}/{MAX_ATTEMPTS})")

    raise RuntimeError(
        "the replay never held the banner long enough to capture; try a longer "
        "event or a wider refresh interval"
    )


def main(argv: list[str] | None = None) -> int:
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(
        description="Capture dashboard figures into docs/images/."
    )
    parser.add_argument(
        "figures",
        nargs="*",
        choices=["field", "drilling"],
        default=["field", "drilling"],
        help="which figures to capture (default: both)",
    )
    wanted = set(parser.parse_args(argv).figures)

    port = _free_port()
    field = OUT_DIR / "dashboard_field_overview.png"
    drilling = OUT_DIR / "dashboard_drilling_anomaly.png"
    server = _start_server(port)
    notes: list[tuple[Path, str]] = []
    try:
        _wait_for_server(port)
        with sync_playwright() as playwright:
            browser = _launch_browser(playwright)
            page = browser.new_page(viewport=VIEWPORT)

            # One session for both figures. Reloading would start a fresh
            # Streamlit session, which means paying the drilling resample
            # again and losing the production replay's position.
            page.goto(f"http://127.0.0.1:{port}", wait_until="networkidle")
            # The sidebar paints well after the title does, so wait on its
            # last radio option - clicking too early hits nothing.
            page.get_by_text("Condition indicators", exact=True).first.wait_for(
                timeout=120_000
            )

            # Cheap one first; the drilling panel then pays for the resample.
            if "field" in wanted:
                print("field overview:")
                notes.append(
                    (field, f"replayed to {capture_field_overview(page, field)}")
                )
            if "drilling" in wanted:
                print("drilling anomaly:")
                notes.append((drilling, capture_drilling_anomaly(page, drilling)))

            browser.close()
    finally:
        server.terminate()
        try:
            server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()

    for path, note in notes:
        size_kb = path.stat().st_size / 1024
        print(f"wrote {path.relative_to(ROOT)} ({size_kb:.0f} KB) - {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
