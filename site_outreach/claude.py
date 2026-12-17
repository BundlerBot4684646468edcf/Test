"""Steps 2-4: the Claude calls (redesign, SEO report text, cold email)."""
from __future__ import annotations

import json
import re

import anthropic
from pydantic import BaseModel

MODEL = "claude-opus-5-5"
# If a request is declined by a safety classifier, the API retries it on a fallback model.
FALLBACK = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

client = anthropic.Anthropic()


def _text(msg) -> str:
    if msg.stop_reason == "refusal":
        raise RuntimeError(f"Claude declined the request: {msg.stop_details}")
    if msg.stop_reason == "max_tokens":
        raise RuntimeError("Claude hit max_tokens before finishing.")
    return "".join(b.text for b in msg.content if b.type == "text")


def _stream(system: str, prompt: str, effort: str, max_tokens: int = 64000) -> str:
    with client.beta.messages.stream(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        output_config={"effort": effort},
        messages=[{"role": "user", "content": prompt}],
        **FALLBACK,
    ) as stream:
        return _text(stream.get_final_message())


# ---------------------------------------------------------------- redesign
REDESIGN_SYSTEM = """You are a senior web designer who rebuilds outdated small-business websites.
You output ONE complete, self-contained HTML file and nothing else: no explanation, no markdown fences.

Requirements:
- Modern, clean, trustworthy design that fits the business type. Pick a tasteful palette and a
  Google Font pairing that suits the brand. Avoid generic purple-gradient "AI" looks.
- Mobile-first and fully responsive; inline <style>, minimal vanilla JS only if useful.
- Use ONLY the business's real content provided: names, services, copy, phone, email, image URLs.
  Tighten and improve the wording, but never invent prices, awards, reviews, staff names or facts.
  Where something important is missing, use a neutral placeholder like "[Opening hours]".
- Fix the SEO issues listed: one H1, good <title> (30-60 chars), meta description (70-160 chars),
  viewport, lang attribute, alt text on every image, Open Graph tags, LocalBusiness JSON-LD
  (only with facts you were given), semantic sections, clear call-to-action above the fold.
- Reference the original image URLs directly; if none are usable, use CSS shapes/gradients, not stock URLs.
- Include a small, unobtrusive banner at the top: "Redesign concept, not the live site"."""


def redesign(audit: dict) -> str:
    failed = [f"- {c['label']}: {c['detail']}" for c in audit["checks"] if not c["passed"]]
    prompt = f"""Redesign this website: {audit['final_url']}

Current title: {audit['title']!r}
Current meta description: {audit['meta_description']!r}

SEO / technical problems to fix:
{chr(10).join(failed) or '- none'}

Content extracted from the current site (JSON):
{json.dumps(audit['content'], ensure_ascii=False, indent=1)}
"""
    html = _stream(REDESIGN_SYSTEM, prompt, effort="high")
    html = re.sub(r"^```(?:html)?\s*|\s*```$", "", html.strip())
    if "<html" not in html.lower():
        raise RuntimeError("Redesign output does not look like HTML.")
    return html


# ---------------------------------------------------------------- SEO report text
class Finding(BaseModel):
    title: str
    why_it_matters: str
    fix: str
    priority: str  # High | Medium | Low


class SeoNarrative(BaseModel):
    summary: str
    findings: list[Finding]
    quick_wins: list[str]


def seo_narrative(audit: dict, language: str) -> SeoNarrative:
    resp = client.beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        output_config={"effort": "medium"},
        system=(
            "You write short, plain-language SEO audits for small-business owners who are not technical. "
            f"Write in {language}. Base every statement strictly on the measured checks given; "
            "do not invent traffic numbers, rankings or competitors. Be specific and kind, never condescending."
        ),
        messages=[{"role": "user", "content": (
            f"Website: {audit['final_url']}\nOverall score: {audit['score']}/100\n"
            f"Measured checks (JSON):\n{json.dumps(audit['checks'], ensure_ascii=False, indent=1)}\n\n"
            "Return: a 2-3 sentence summary, the 5-8 most important findings (failed checks first, "
            "ordered by impact), and 3 quick wins."
        )}],
        output_format=SeoNarrative,
        **FALLBACK,
    )
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        raise RuntimeError(f"SEO narrative failed (stop_reason={resp.stop_reason}).")
    return resp.parsed_output


# ---------------------------------------------------------------- cold email
class ColdEmail(BaseModel):
    subject: str
    body: str


def cold_email(audit: dict, lead: dict, sender: dict, preview_url: str | None, language: str) -> ColdEmail:
    top_issues = [c["detail"] for c in audit["checks"] if not c["passed"] and c["severity"] == "high"][:3]
    if not top_issues:
        top_issues = [c["detail"] for c in audit["checks"] if not c["passed"]][:3]
    resp = client.beta.messages.parse(
        model=MODEL,
        max_tokens=4000,
        output_config={"effort": "medium"},
        system=(
            f"You write short, personal B2B cold emails in {language}. Rules: under 130 words in the body; "
            "plain text, no markdown; friendly and specific, zero hype or fake urgency; mention 2-3 concrete "
            "issues found on THEIR site; say a free redesign concept and a short SEO report are attached"
            + (" and give the preview link" if preview_url else "")
            + "; end with ONE low-pressure question (e.g. a 15-minute call). Do not invent facts, results, "
            "clients or prices. Subject: under 7 words, lowercase-ish, no clickbait. Do not add a signature "
            "or an unsubscribe line; those are appended automatically."
        ),
        messages=[{"role": "user", "content": json.dumps({
            "recipient_name": lead.get("contact_name") or None,
            "company": lead.get("company") or None,
            "website": audit["final_url"],
            "seo_score": audit["score"],
            "top_issues": top_issues,
            "preview_url": preview_url,
            "sender_name": sender["name"],
            "sender_company": sender["company"],
        }, ensure_ascii=False)}],
        output_format=ColdEmail,
        **FALLBACK,
    )
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        raise RuntimeError(f"Email generation failed (stop_reason={resp.stop_reason}).")
    return resp.parsed_output
