"""Render the SEO report (HTML -> PDF) and before/after screenshots with Playwright."""
from __future__ import annotations

import html
import os
from datetime import date
from pathlib import Path

from playwright.sync_api import sync_playwright


def report_html(audit: dict, narrative, sender: dict) -> str:
    e = html.escape
    score = audit["score"]
    color = "#16a34a" if score >= 80 else "#d97706" if score >= 50 else "#dc2626"
    rows = "".join(
        f"<tr><td>{'✅' if c['passed'] else '❌'}</td><td>{e(c['label'])}</td>"
        f"<td class='sev {c['severity']}'>{c['severity']}</td><td>{e(c['detail'])}</td></tr>"
        for c in sorted(audit["checks"], key=lambda c: (c["passed"], {"high": 0, "medium": 1, "low": 2}[c["severity"]]))
    )
    findings = "".join(
        f"<div class='f'><h3>{e(f.title)} <span class='p {f.priority.lower()}'>{e(f.priority)}</span></h3>"
        f"<p><b>Why it matters:</b> {e(f.why_it_matters)}</p><p><b>Fix:</b> {e(f.fix)}</p></div>"
        for f in narrative.findings
    )
    wins = "".join(f"<li>{e(w)}</li>" for w in narrative.quick_wins)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>SEO report: {e(audit['final_url'])}</title>
<style>
 body{{font-family:Inter,Segoe UI,Helvetica,Arial,sans-serif;color:#1f2937;max-width:820px;margin:40px auto;padding:0 24px;line-height:1.5}}
 header{{display:flex;justify-content:space-between;align-items:center;border-bottom:2px solid #e5e7eb;padding-bottom:16px}}
 .score{{width:110px;height:110px;border-radius:50%;border:10px solid {color};display:flex;align-items:center;justify-content:center;font-size:34px;font-weight:700;color:{color}}}
 h1{{font-size:24px;margin:0}} h2{{margin-top:32px;font-size:18px}} h3{{font-size:15px;margin:0 0 6px}}
 .f{{border:1px solid #e5e7eb;border-radius:10px;padding:14px 16px;margin:10px 0;page-break-inside:avoid}}
 .f p{{margin:4px 0;font-size:14px}}
 .p{{font-size:11px;padding:2px 8px;border-radius:99px;margin-left:6px;vertical-align:middle}}
 .high{{background:#fee2e2;color:#991b1b}} .medium{{background:#fef3c7;color:#92400e}} .low{{background:#e0f2fe;color:#075985}}
 table{{width:100%;border-collapse:collapse;font-size:13px}} td{{border-bottom:1px solid #f1f5f9;padding:6px 4px;vertical-align:top}}
 .sev{{text-transform:capitalize}} footer{{margin-top:40px;font-size:12px;color:#6b7280}}
</style></head><body>
<header><div><h1>Website &amp; SEO report</h1><div>{e(audit['final_url'])}</div>
<div style="color:#6b7280;font-size:13px">{date.today().isoformat()} · prepared by {e(sender['name'])}, {e(sender['company'])}</div></div>
<div class="score">{score}</div></header>
<h2>Summary</h2><p>{e(narrative.summary)}</p>
<h2>Quick wins</h2><ul>{wins}</ul>
<h2>Key findings</h2>{findings}
<h2>All checks</h2><table>{rows}</table>
<footer>Automated technical check of the home page. Load time measured from a single request.
{e(sender['company'])} · {e(sender['website'])}</footer>
</body></html>"""


def _launch(p):
    try:
        return p.chromium.launch()
    except Exception:
        path = os.getenv("CHROMIUM_PATH", "/opt/pw-browsers/chromium")
        if Path(path).is_dir():
            cand = sorted(Path(path).glob("**/chrome")) or sorted(Path(path).glob("**/chromium"))
            path = str(cand[0]) if cand else path
        return p.chromium.launch(executable_path=path, args=["--no-sandbox"])


def render_assets(original_url: str, redesign_file: Path, report_file: Path, out: Path) -> dict:
    """Creates before.png, after.png and seo-report.pdf in `out`."""
    files = {}
    with sync_playwright() as p:
        browser = _launch(p)
        page = browser.new_page(viewport={"width": 1280, "height": 800}, device_scale_factor=1)
        for name, target in (("before", original_url), ("after", redesign_file.resolve().as_uri())):
            try:
                page.goto(target, wait_until="networkidle", timeout=30000)
                page.wait_for_timeout(800)
                f = out / f"{name}.png"
                page.screenshot(path=str(f), full_page=False)
                files[name] = f
            except Exception as ex:  # keep going; a missing screenshot shouldn't kill the lead
                print(f"   ! screenshot '{name}' failed: {ex}")
        page.goto(report_file.resolve().as_uri(), wait_until="load")
        pdf = out / "seo-report.pdf"
        page.pdf(path=str(pdf), format="A4", print_background=True,
                 margin={"top": "12mm", "bottom": "12mm", "left": "0", "right": "0"})
        files["pdf"] = pdf
        browser.close()
    return files
