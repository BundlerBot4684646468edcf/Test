"""Step 5: build the email (.eml draft) and optionally send it over SMTP."""
from __future__ import annotations

import mimetypes
import os
import smtplib
from email.message import EmailMessage
from email.utils import formataddr, make_msgid
from pathlib import Path


def build_message(to: str, subject: str, body: str, sender: dict, attachments: list[Path],
                  inline_preview: Path | None) -> EmailMessage:
    from_addr = os.getenv("SMTP_FROM") or os.getenv("SMTP_USER") or "you@example.com"
    footer = (
        f"\n\n{sender['name']}\n{sender['company']} · {sender['website']}\n\n"
        f"--\n{sender['address']}\n"
        "Not interested? Just reply \"no thanks\" and I won't email you again."
    )
    msg = EmailMessage()
    msg["From"] = formataddr((sender["name"], from_addr))
    msg["To"] = to
    msg["Subject"] = subject
    msg["List-Unsubscribe"] = f"<mailto:{from_addr}?subject=unsubscribe>"
    msg.set_content(body + footer)

    if inline_preview and inline_preview.exists():
        cid = make_msgid()
        paras = "".join(f"<p>{p.replace(chr(10), '<br>')}</p>" for p in body.split("\n\n"))
        foot = footer.strip().replace("\n", "<br>")
        msg.add_alternative(
            f"<html><body style='font-family:Arial,sans-serif;font-size:15px;color:#222'>{paras}"
            f"<p><img src='cid:{cid[1:-1]}' alt='Redesign concept' style='max-width:560px;width:100%;"
            f"border:1px solid #ddd;border-radius:6px'></p>"
            f"<p style='font-size:13px;color:#555'>{foot}</p></body></html>", subtype="html")
        msg.get_payload()[1].add_related(inline_preview.read_bytes(), "image", "png", cid=cid)

    for f in attachments:
        if f and f.exists():
            ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            maintype, subtype = ctype.split("/", 1)
            msg.add_attachment(f.read_bytes(), maintype=maintype, subtype=subtype, filename=f.name)
    return msg


def send(msg: EmailMessage) -> None:
    host, port = os.environ["SMTP_HOST"], int(os.getenv("SMTP_PORT", "587"))
    with smtplib.SMTP(host, port, timeout=30) as s:
        s.starttls()
        s.login(os.environ["SMTP_USER"], os.environ["SMTP_PASSWORD"])
        s.send_message(msg)
