#!/usr/bin/env python3
"""Scout — continuously discovers parks & recreation organizations.

SearXNG (self-hosted) finds candidate pages, trafilatura strips them to text,
a local Qwen model extracts structured contacts, and a deterministic guard
drops any email or phone the model didn't copy verbatim from the page.
Qualified orgs land in SQLite for the drafter to pick up.

Politeness is deliberate: robots.txt is honored and each host is hit at most
once per `per_domain_delay_sec`. These are municipal .gov sites; don't hammer
them.
"""
import argparse
import json
import logging
import re
import sqlite3
import time
import urllib.robotparser
from datetime import datetime, timezone
from urllib.parse import urlparse

import httpx
import trafilatura
import yaml
from openai import OpenAI

log = logging.getLogger("scout")

SCHEMA = """
CREATE TABLE IF NOT EXISTS seen_urls (
    url         TEXT PRIMARY KEY,
    first_seen  TEXT NOT NULL,
    status      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS orgs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    org_name      TEXT NOT NULL,
    org_type      TEXT,
    city          TEXT,
    state         TEXT,
    contact_name  TEXT,
    contact_title TEXT,
    email         TEXT,
    phone         TEXT,
    source_url    TEXT NOT NULL,
    signals       TEXT,
    guard_flags   TEXT,
    found_at      TEXT NOT NULL,
    drafted       INTEGER NOT NULL DEFAULT 0,
    UNIQUE(org_name, state)
);
CREATE INDEX IF NOT EXISTS idx_orgs_undrafted ON orgs(drafted);
"""

EXTRACT_SYSTEM = """You extract structured data about parks & recreation \
organizations from web page text.

Return ONLY a JSON object, no other text:
{"is_parks_rec": true|false, "org_name": str|null, "org_type": str|null,
 "city": str|null, "state": str|null, "contact_name": str|null,
 "contact_title": str|null, "email": str|null, "phone": str|null,
 "signals": [str]}

Rules:
- is_parks_rec is true ONLY for a municipal/county parks & recreation
  department, a park district, or a state parks & rec association. News
  articles, vendors, and job boards are false.
- NEVER guess or invent contact details. Copy them character-for-character
  from the text. If a field does not appear in the text, use null.
- "signals" are short factual notes relevant to facility spending, e.g.
  "passed $2M bond measure", "court resurfacing RFP open", "hiring
  facilities manager". Empty list if none.
"""

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def init_db(path):
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def now_iso():
    return datetime.now(timezone.utc).isoformat()


class Politeness:
    """robots.txt cache + per-host rate limiting."""

    def __init__(self, user_agent, per_domain_delay):
        self.ua = user_agent
        self.delay = per_domain_delay
        self._robots = {}
        self._last_hit = {}

    def allowed(self, url):
        host = urlparse(url).netloc
        if host not in self._robots:
            rp = urllib.robotparser.RobotFileParser()
            scheme = urlparse(url).scheme or "https"
            rp.set_url(f"{scheme}://{host}/robots.txt")
            try:
                rp.read()
            except Exception as e:
                log.debug("robots.txt unreadable for %s (%s); allowing", host, e)
                rp = None
            self._robots[host] = rp
        rp = self._robots[host]
        return True if rp is None else rp.can_fetch(self.ua, url)

    def wait(self, url):
        host = urlparse(url).netloc
        last = self._last_hit.get(host)
        if last is not None:
            elapsed = time.time() - last
            if elapsed < self.delay:
                time.sleep(self.delay - elapsed)
        self._last_hit[host] = time.time()


def search(client, searxng_url, query, max_results):
    resp = client.get(
        f"{searxng_url}/search",
        params={"q": query, "format": "json"},
    )
    resp.raise_for_status()
    results = resp.json().get("results", [])
    return [r["url"] for r in results[:max_results] if r.get("url")]


def fetch_text(client, politeness, url, min_chars):
    if not politeness.allowed(url):
        return None, "robots_disallowed"
    politeness.wait(url)
    try:
        resp = client.get(url, follow_redirects=True)
        resp.raise_for_status()
    except Exception as e:
        return None, f"fetch_error: {type(e).__name__}"
    text = trafilatura.extract(resp.text, include_comments=False)
    if not text or len(text) < min_chars:
        return None, "too_thin"
    return text, "ok"


def llm_extract(oai, model, text):
    # Long pages waste tokens and bury the contact block; the head is where
    # department name and contact info almost always live.
    snippet = text[:6000]
    resp = oai.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": EXTRACT_SYSTEM},
            {"role": "user", "content": snippet},
        ],
        temperature=0.0,
        max_tokens=500,
    )
    raw = resp.choices[0].message.content
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return None


def verbatim_guard(rec, source_text):
    """Drop any contact detail that isn't literally present in the page.

    A 14B model will confidently invent an email address. This is the cheap
    deterministic check that catches it before it reaches a draft.
    """
    flags = []
    src = source_text.lower()
    src_digits = re.sub(r"\D", "", src)

    email = rec.get("email")
    if email:
        if email.lower().strip() not in src:
            flags.append("email_not_in_source")
            rec["email"] = None

    phone = rec.get("phone")
    if phone:
        digits = re.sub(r"\D", "", phone)
        if len(digits) < 10 or digits not in src_digits:
            flags.append("phone_not_in_source")
            rec["phone"] = None

    return rec, flags


def store_org(conn, rec, flags, source_url):
    try:
        conn.execute(
            """INSERT INTO orgs (org_name, org_type, city, state, contact_name,
                                 contact_title, email, phone, source_url,
                                 signals, guard_flags, found_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                rec.get("org_name"), rec.get("org_type"), rec.get("city"),
                rec.get("state"), rec.get("contact_name"), rec.get("contact_title"),
                rec.get("email"), rec.get("phone"), source_url,
                json.dumps(rec.get("signals") or []), json.dumps(flags), now_iso(),
            ),
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False  # already have this org/state pair


def mark_seen(conn, url, status):
    conn.execute(
        "INSERT OR REPLACE INTO seen_urls (url, first_seen, status) VALUES (?,?,?)",
        (url, now_iso(), status),
    )
    conn.commit()


def already_seen(conn, url):
    row = conn.execute("SELECT 1 FROM seen_urls WHERE url = ?", (url,)).fetchone()
    return row is not None


def build_queries(cfg):
    return [
        tmpl.format(state=state)
        for state in cfg["states"]
        for tmpl in cfg["query_templates"]
    ]


def run_cycle(conn, http, oai, cfg):
    crawl = cfg["crawl"]
    politeness = Politeness(crawl["user_agent"], crawl["per_domain_delay_sec"])
    stats = {"urls": 0, "fetched": 0, "qualified": 0, "stored": 0, "guarded": 0}

    for query in build_queries(cfg):
        log.info("query: %s", query)
        try:
            urls = search(http, cfg["searxng_url"], query, crawl["max_results_per_query"])
        except Exception as e:
            log.error("search failed (%s) — is SearXNG up with format:json enabled?", e)
            time.sleep(crawl["between_queries_sec"])
            continue

        for url in urls:
            if already_seen(conn, url):
                continue
            stats["urls"] += 1

            text, status = fetch_text(http, politeness, url, crawl["min_text_chars"])
            if text is None:
                mark_seen(conn, url, status)
                continue
            stats["fetched"] += 1

            rec = llm_extract(oai, cfg["model"]["model"], text)
            if rec is None:
                mark_seen(conn, url, "extract_failed")
                continue
            if not rec.get("is_parks_rec") or not rec.get("org_name"):
                mark_seen(conn, url, "not_parks_rec")
                continue
            stats["qualified"] += 1

            rec, flags = verbatim_guard(rec, text)
            if flags:
                stats["guarded"] += 1
                log.warning("guard stripped %s from %s", flags, url)

            if store_org(conn, rec, flags, url):
                stats["stored"] += 1
                log.info("stored: %s (%s) contact=%s",
                         rec.get("org_name"), rec.get("state"), rec.get("email"))
                mark_seen(conn, url, "stored")
            else:
                mark_seen(conn, url, "duplicate_org")

        time.sleep(crawl["between_queries_sec"])

    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="scout_config.yaml")
    parser.add_argument("--once", action="store_true", help="run one cycle and exit")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    conn = init_db(cfg["db_path"])
    http = httpx.Client(
        timeout=cfg["crawl"]["request_timeout_sec"],
        headers={"User-Agent": cfg["crawl"]["user_agent"]},
    )
    oai = OpenAI(
        base_url=cfg["model"]["base_url"],
        api_key=cfg["model"].get("api_key", "not-needed"),
    )

    while True:
        stats = run_cycle(conn, http, oai, cfg)
        log.info("cycle done: %s", stats)
        if args.once:
            break
        log.info("sleeping %ss", cfg["crawl"]["cycle_interval_sec"])
        time.sleep(cfg["crawl"]["cycle_interval_sec"])


if __name__ == "__main__":
    main()
