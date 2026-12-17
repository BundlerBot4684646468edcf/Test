"""Ugly website -> Claude redesign -> SEO report -> cold email.

Usage:
  python run.py --url https://some-site.com --email owner@some-site.com   # one lead, draft only
  python run.py --leads leads.csv                                         # many leads, drafts only
  python run.py --leads leads.csv --send                                  # actually send via SMTP

Without --send nothing is emailed: each lead gets an email.eml draft in out/<domain>/
that you can open in your mail app, check, and send yourself.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

from audit import run_audit  # noqa: E402
import claude  # noqa: E402
from mailer import build_message, send  # noqa: E402
from render import report_html, render_assets  # noqa: E402

ROOT = Path(__file__).parent
OUT = ROOT / "out"
DO_NOT_CONTACT = ROOT / "do_not_contact.txt"


def sender_cfg() -> dict:
    return {
        "name": os.getenv("SENDER_NAME", "Your Name"),
        "company": os.getenv("SENDER_COMPANY", "Your Studio"),
        "website": os.getenv("SENDER_WEBSITE", ""),
        "address": os.getenv("SENDER_ADDRESS", ""),
    }


def blocked(email: str, url: str) -> bool:
    if not DO_NOT_CONTACT.exists():
        return False
    entries = {l.strip().lower() for l in DO_NOT_CONTACT.read_text().splitlines() if l.strip()}
    domain = urlparse(url if "://" in url else "https://" + url).netloc.lower().removeprefix("www.")
    return email.lower() in entries or domain in entries or email.lower().split("@")[-1] in entries


def process(lead: dict, do_send: bool, min_score: int) -> str:
    url, to = lead["url"].strip(), (lead.get("email") or "").strip()
    sender, language = sender_cfg(), os.getenv("OUTREACH_LANGUAGE", "English")
    if to and blocked(to, url):
        return "skipped (do_not_contact)"

    domain = urlparse(url if "://" in url else "https://" + url).netloc.removeprefix("www.").replace(":", "_")
    out = OUT / domain
    out.mkdir(parents=True, exist_ok=True)

    print("   1/5 auditing site…")
    audit = run_audit(url).to_dict()
    (out / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False))
    print(f"       SEO score {audit['score']}/100")
    if audit["score"] > min_score:
        return f"skipped (score {audit['score']} > {min_score}: site is not bad enough to pitch)"

    print("   2/5 Claude is redesigning the site…")
    redesign_file = out / "redesign.html"
    redesign_file.write_text(claude.redesign(audit), encoding="utf-8")

    print("   3/5 writing SEO report…")
    narrative = claude.seo_narrative(audit, language)
    report_file = out / "seo-report.html"
    report_file.write_text(report_html(audit, narrative, sender), encoding="utf-8")

    print("   4/5 rendering screenshots + PDF…")
    assets = render_assets(audit["final_url"], redesign_file, report_file, out)

    print("   5/5 writing cold email…")
    base = os.getenv("PREVIEW_BASE_URL", "").rstrip("/")
    preview_url = f"{base}/{domain}/redesign.html" if base else None
    email = claude.cold_email(audit, lead, sender, preview_url, language)
    (out / "email.txt").write_text(f"Subject: {email.subject}\n\n{email.body}", encoding="utf-8")

    if not to:
        return "done (no email address: drafts saved, nothing sent)"
    preview_png = assets.get("after")
    if preview_png:
        preview_png = preview_png.rename(out / "redesign-preview.png")
    attachments = [assets["pdf"], preview_png]
    msg = build_message(to, email.subject, email.body, sender, attachments, inline_preview=preview_png)
    (out / "email.eml").write_bytes(bytes(msg))
    if do_send:
        send(msg)
        return f"SENT to {to}"
    return f"draft saved: {out / 'email.eml'}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url")
    ap.add_argument("--email", default="")
    ap.add_argument("--company", default="")
    ap.add_argument("--name", default="", help="contact first name")
    ap.add_argument("--leads", help="CSV with columns url,email,company,contact_name")
    ap.add_argument("--send", action="store_true", help="really send via SMTP (default: drafts only)")
    ap.add_argument("--min-score", type=int, default=70,
                    help="only pitch sites scoring at or below this (default 70)")
    ap.add_argument("--delay", type=int, default=90, help="seconds between sends (default 90)")
    a = ap.parse_args()

    if a.leads:
        with open(a.leads, newline="", encoding="utf-8") as f:
            leads = list(csv.DictReader(f))
    elif a.url:
        leads = [{"url": a.url, "email": a.email, "company": a.company, "contact_name": a.name}]
    else:
        ap.error("give --url or --leads")

    if a.send and not os.getenv("SENDER_ADDRESS"):
        sys.exit("Set SENDER_ADDRESS in .env before sending (a postal address is legally required in cold email).")

    results = []
    for i, lead in enumerate(leads, 1):
        print(f"[{i}/{len(leads)}] {lead['url']}")
        try:
            status = process(lead, a.send, a.min_score)
        except Exception as ex:
            status = f"ERROR: {ex}"
        print(f"   -> {status}")
        results.append({**lead, "status": status})
        if a.send and status.startswith("SENT") and i < len(leads):
            time.sleep(a.delay)

    OUT.mkdir(exist_ok=True)
    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print(f"\nSummary written to {OUT / 'results.csv'}")


if __name__ == "__main__":
    main()
