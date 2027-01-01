"""
Vercel Python Serverless Function: POST /api/contact

Sends portfolio contact form submissions straight to CONTACT_TO_EMAIL via SMTP
(e.g. Gmail + Google App Password). Falls back cleanly with a pre-filled mailto link
if SMTP credentials are not configured yet.
"""

from __future__ import annotations

import json
import os
import re
import smtplib
from email.message import EmailMessage
from http.server import BaseHTTPRequestHandler
from typing import Any, Dict
from urllib.parse import quote

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _allowed_origin(req_origin: str) -> str:
    raw = os.environ.get("ALLOWED_ORIGINS", "*")
    allowed = [o.strip() for o in raw.split(",") if o.strip()]
    if not allowed or "*" in allowed:
        return "*"
    if req_origin in allowed:
        return req_origin
    return allowed[0]


def _send_email(
    host: str,
    port: int,
    user: str,
    password: str,
    to_email: str,
    name: str,
    sender_email: str,
    body_text: str,
) -> None:
    msg = EmailMessage()
    msg["Subject"] = f"Portfolio message from {name}"
    msg["From"] = user
    msg["To"] = to_email
    msg["Reply-To"] = sender_email
    msg.set_content(f"From: {name} <{sender_email}>\n\n{body_text}")

    with smtplib.SMTP(host, port, timeout=15) as server:
        server.starttls()
        server.login(user, password)
        server.send_message(msg)


class handler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, body: Dict[str, Any]) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        origin = _allowed_origin(self.headers.get("Origin", ""))
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        origin = _allowed_origin(self.headers.get("Origin", ""))
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            length = 0
        raw_body = self.rfile.read(min(length, 32768)) if length > 0 else b""
        try:
            payload = json.loads(raw_body.decode("utf-8") or "{}")
        except Exception:
            self._send_json(400, {"detail": "Invalid JSON body."})
            return

        name = str(payload.get("name") or "").strip()[:120]
        sender_email = str(payload.get("email") or "").strip()[:200]
        message = str(payload.get("message") or "").strip()[:4000]

        if not name or not message or not EMAIL_PATTERN.match(sender_email):
            self._send_json(
                400,
                {"detail": "Please enter a valid name, email address, and message."},
            )
            return

        to_email = os.environ.get("CONTACT_TO_EMAIL", "teluguchandrasekhar04@gmail.com").strip()
        smtp_host = os.environ.get("SMTP_HOST", "smtp.gmail.com").strip()
        try:
            smtp_port = int(os.environ.get("SMTP_PORT", "587"))
        except ValueError:
            smtp_port = 587
        smtp_user = os.environ.get("SMTP_USER", "").strip()
        smtp_password = os.environ.get("SMTP_PASSWORD", "").replace(" ", "").strip()

        subject = quote(f"Portfolio enquiry from {name}")
        body = quote(f"From: {name} ({sender_email})\n\n{message}")
        mailto_url = f"mailto:{to_email}?subject={subject}&body={body}"

        if smtp_user and smtp_password:
            try:
                _send_email(
                    host=smtp_host,
                    port=smtp_port,
                    user=smtp_user,
                    password=smtp_password,
                    to_email=to_email,
                    name=name,
                    sender_email=sender_email,
                    body_text=message,
                )
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "email_sent": True,
                        "mailto_url": mailto_url,
                        "message": f"Thanks {name}! Your message has been sent to {to_email}.",
                    },
                )
                return
            except Exception:
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "email_sent": False,
                        "mailto_url": mailto_url,
                        "message": (
                            f"Could not deliver email via SMTP right now. "
                            f"Please click below to send directly to {to_email}."
                        ),
                    },
                )
                return

        self._send_json(
            200,
            {
                "ok": True,
                "email_sent": False,
                "mailto_url": mailto_url,
                "message": (
                    f"Direct email delivery isn't configured yet (set SMTP_USER and SMTP_PASSWORD in Vercel). "
                    f"You can send directly via your email app below to {to_email}."
                ),
            },
        )
