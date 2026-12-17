# Site outreach: ugly website → Claude redesign → SEO report → cold email

For each lead, the pipeline:

1. **Audits** the site (`audit.py`): 19 SEO and technical checks with no AI involved (HTTPS, title and meta description, H1, mobile viewport, alt text, speed, schema.org, sitemap, outdated HTML, and so on), giving a score out of 100.
2. **Redesigns** it with Claude (`claude.py`): one self-contained, responsive HTML page built only from the site's real content, with the SEO problems fixed.
3. **Writes the SEO report**: Claude explains the measured results in plain language, and the report is rendered to `seo-report.pdf`.
4. **Takes screenshots** of the old site and the redesign with Playwright.
5. **Writes the cold email**: a short, personal email naming 2–3 real problems on that site, with the redesign screenshot inline and the PDF attached.

Everything for a lead goes to `out/<domain>/`: `audit.json`, `redesign.html`, `redesign-preview.png`, `before.png`, `seo-report.pdf`, `email.txt` and `email.eml`.

## Setup

```bash
cd site_outreach
pip install -r requirements.txt
playwright install chromium
cp .env.example .env      # then fill it in
ant auth login            # or set ANTHROPIC_API_KEY in .env
```

## Run

```bash
# One site, draft only (open out/<domain>/email.eml in your mail app to check it)
python run.py --url https://some-ugly-site.com --email owner@site.com --name Maria --company "Maria's Bakery"

# A list of leads (columns: url,email,company,contact_name)
python run.py --leads leads.csv

# Actually send through SMTP, 90 s apart
python run.py --leads leads.csv --send
```

Options:
- `--min-score 70`: only sites scoring 70 or less get pitched. Sites that are already good are skipped, so you don't waste credits or emails.
- `--delay 90`: seconds between sends.
- `PREVIEW_BASE_URL` in `.env`: if you upload `out/` somewhere public (Netlify, an S3 bucket, your own server), the email links to the live redesign.
- `OUTREACH_LANGUAGE`: the language for the email and the report (English, German, Italian, ...).

## Staying out of spam and out of trouble

- Drafts are the default. Check the first batch by hand before you use `--send`.
- Every email gets your name, a postal address (`SENDER_ADDRESS`, required to send), a "reply no thanks" opt-out and a `List-Unsubscribe` header.
- Put opted-out emails or domains in `do_not_contact.txt`, one per line. Those leads are skipped.
- Cold email rules depend on the country. In the EU (GDPR / ePrivacy), unsolicited B2B email often needs a legitimate interest or prior consent. Check the rules where your recipients are.
- Send from a warmed-up domain with SPF, DKIM and DMARC set up, and keep daily volume low. A Gmail account sending 200 cold emails a day will get blocked.

## Cost

Each lead makes three Claude calls (`claude-opus-5-5`). The redesign is the large one: roughly 10–25k output tokens, or about $0.20–0.50 per lead. Set `MODEL` in `claude.py` to `claude-sonnet-5-5` to roughly halve that.
