"""Step 1: fetch a website and run deterministic SEO / technical checks.

No AI here: these are facts we measure, so the report never invents numbers.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, asdict
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

UA = "Mozilla/5.0 (compatible; SiteAuditBot/1.0)"


@dataclass
class Check:
    id: str
    label: str
    passed: bool
    severity: str  # "high" | "medium" | "low"
    detail: str


@dataclass
class Audit:
    url: str
    final_url: str
    status_code: int
    load_seconds: float
    html_kb: float
    title: str
    meta_description: str
    headings: dict
    word_count: int
    checks: list[Check] = field(default_factory=list)
    content: dict = field(default_factory=dict)  # text/images/contacts for the redesign

    @property
    def score(self) -> int:
        weights = {"high": 3, "medium": 2, "low": 1}
        total = sum(weights[c.severity] for c in self.checks) or 1
        got = sum(weights[c.severity] for c in self.checks if c.passed)
        return round(100 * got / total)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["score"] = self.score
        return d


def _get(url: str, timeout: int = 20) -> requests.Response:
    return requests.get(url, headers={"User-Agent": UA}, timeout=timeout, allow_redirects=True)


def _exists(url: str) -> bool:
    try:
        r = _get(url, timeout=10)
        return r.status_code == 200 and len(r.text) > 0
    except requests.RequestException:
        return False


def _extract_content(soup: BeautifulSoup, base: str) -> dict:
    """Pull out what a redesign needs: business name, copy, images, contacts."""
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    text_blocks = []
    for el in soup.find_all(["h1", "h2", "h3", "p", "li"]):
        t = " ".join(el.get_text(" ", strip=True).split())
        if 20 <= len(t) <= 600 or el.name.startswith("h") and t:
            text_blocks.append(f"[{el.name}] {t}")
    images = []
    for img in soup.find_all("img"):
        src = img.get("src") or img.get("data-src")
        if src and not src.startswith("data:"):
            images.append({"src": urljoin(base, src), "alt": img.get("alt", "")})
    nav = [" ".join(a.get_text(" ", strip=True).split()) for a in soup.select("nav a, header a")]
    raw = soup.get_text(" ", strip=True)
    emails = sorted(set(re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", raw)))
    phones = sorted(set(m.strip() for m in re.findall(r"\+?\d[\d\s/().-]{7,}\d", raw)))[:5]
    logo = next((i["src"] for i in images if "logo" in (i["src"] + i["alt"]).lower()), None)
    return {
        "text": text_blocks[:120],
        "images": images[:20],
        "nav": [n for n in nav if n][:15],
        "emails": emails[:5],
        "phones": phones,
        "logo": logo,
    }


def run_audit(url: str) -> Audit:
    if not url.startswith("http"):
        url = "https://" + url
    t0 = time.time()
    resp = _get(url)
    load = round(time.time() - t0, 2)
    final = resp.url
    soup = BeautifulSoup(resp.text, "html.parser")
    origin = f"{urlparse(final).scheme}://{urlparse(final).netloc}"

    title = (soup.title.string or "").strip() if soup.title and soup.title.string else ""
    md_tag = soup.find("meta", attrs={"name": re.compile("^description$", re.I)})
    meta_desc = (md_tag.get("content") or "").strip() if md_tag else ""
    headings = {h: [x.get_text(" ", strip=True) for x in soup.find_all(h)][:10] for h in ("h1", "h2", "h3")}
    imgs = soup.find_all("img")
    imgs_no_alt = [i for i in imgs if not (i.get("alt") or "").strip()]
    links = [a.get("href", "") for a in soup.find_all("a")]
    has_viewport = bool(soup.find("meta", attrs={"name": "viewport"}))
    canonical = soup.find("link", rel="canonical")
    og = soup.find("meta", property="og:title")
    lang = (soup.html.get("lang") if soup.html else None) or ""
    schema = bool(soup.find("script", type="application/ld+json"))
    favicon = bool(soup.find("link", rel=lambda v: v and "icon" in " ".join(v).lower()))
    tables_layout = len(soup.find_all("table")) > 3
    old_tags = soup.find_all(["font", "center", "marquee", "frameset"])
    html_kb = round(len(resp.content) / 1024, 1)
    content = _extract_content(BeautifulSoup(resp.text, "html.parser"), final)
    word_count = len(" ".join(content["text"]).split())

    c: list[Check] = []
    add = lambda *a: c.append(Check(*a))
    add("https", "Uses HTTPS", final.startswith("https://"), "high",
        "Served over HTTPS." if final.startswith("https://") else "Site is not on HTTPS; browsers flag it as 'Not secure' and Google ranks it lower.")
    add("status", "Page loads (HTTP 200)", resp.status_code == 200, "high", f"HTTP status {resp.status_code}.")
    add("title", "Title tag 30-60 chars", 30 <= len(title) <= 60, "high",
        f"Title is {len(title)} chars: '{title[:80]}'" if title else "No <title> tag.")
    add("meta_description", "Meta description 70-160 chars", 70 <= len(meta_desc) <= 160, "high",
        f"Meta description is {len(meta_desc)} chars." if meta_desc else "No meta description, so Google writes its own snippet.")
    add("h1", "Exactly one H1", len(headings["h1"]) == 1, "medium", f"Found {len(headings['h1'])} H1 tags.")
    add("viewport", "Mobile viewport tag", has_viewport, "high",
        "Has a viewport tag." if has_viewport else "No viewport tag: the site is not mobile-friendly (Google indexes mobile-first).")
    add("img_alt", "Images have alt text", len(imgs_no_alt) == 0, "medium",
        f"{len(imgs_no_alt)} of {len(imgs)} images lack alt text.")
    add("speed", "Responds in under 2s", load < 2.0, "medium", f"HTML responded in {load}s.")
    add("weight", "HTML under 200 KB", html_kb < 200, "low", f"HTML is {html_kb} KB.")
    add("canonical", "Canonical URL", bool(canonical), "low", "Present." if canonical else "No canonical tag.")
    add("og", "Social share tags (Open Graph)", bool(og), "low",
        "Present." if og else "No Open Graph tags: links shared on WhatsApp/Facebook/LinkedIn show no preview.")
    add("lang", "HTML lang attribute", bool(lang), "low", f"lang='{lang}'." if lang else "No lang attribute.")
    add("schema", "Structured data (schema.org)", schema, "medium",
        "Has JSON-LD." if schema else "No structured data: misses rich results (hours, reviews, address) in Google.")
    add("favicon", "Favicon", favicon, "low", "Present." if favicon else "No favicon.")
    add("content", "At least 300 words of content", word_count >= 300, "medium", f"About {word_count} words of readable text.")
    add("modern_html", "No outdated HTML (font/center/marquee/table layouts)", not old_tags and not tables_layout, "medium",
        "Markup looks modern." if not old_tags and not tables_layout else
        f"Outdated markup found: {len(old_tags)} legacy tags, {len(soup.find_all('table'))} tables.")
    robots, sitemap = _exists(origin + "/robots.txt"), _exists(origin + "/sitemap.xml")
    add("robots", "robots.txt", robots, "low", "Found." if robots else "No /robots.txt file.")
    add("sitemap", "sitemap.xml", sitemap, "medium",
        "Found." if sitemap else "No /sitemap.xml, so Google has to guess which pages exist.")
    add("links", "Has internal links", sum(1 for h in links if h and not h.startswith(("http", "mailto", "tel")) or origin in h) > 2,
        "low", f"{len(links)} links on the page.")

    return Audit(url=url, final_url=final, status_code=resp.status_code, load_seconds=load, html_kb=html_kb,
                 title=title, meta_description=meta_desc, headings=headings, word_count=word_count,
                 checks=c, content=content)
