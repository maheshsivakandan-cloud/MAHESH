"""
Live news on floods, flash floods and heavy rain in the study area, from Google News RSS (public feed, no key).
Used by the dashboard (cached 30 minutes) and by daily_update.py (to collect flood reports for review).

Only headlines about a flood, flash flood or heavy rain that name a study district or one of the four study states
are kept. Old-event retrospectives, budgets, projects and similar stories are dropped.
"""
import re
import time
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

import pandas as pd
import requests

TZ = "Asia/Kuala_Lumpur"
UA = {"User-Agent": "Mozilla/5.0 (flood-research-dashboard)"}
RSS = "https://news.google.com/rss/search"

# places named in headlines -> study district ("Klang Valley" / "Lembah Klang" are removed before matching)
NEWS_PLACES = {
    "K01": ["kota bharu", "kota baharu"], "K02": ["pasir mas", "rantau panjang"], "K03": ["tanah merah"],
    "K04": ["machang"], "K05": ["kuala krai"], "K06": ["gua musang"], "T01": ["kuala terengganu"],
    "T02": ["hulu terengganu", "kuala berang"], "T03": ["dungun"], "T04": ["besut", "jerteh"],
    "W01": ["klang", "kapar"], "W02": ["petaling", "shah alam", "subang", "puchong", "kelana jaya", "sri muda",
                                       "i-city", "sungai buloh", "seksyen 13", "section 13"],
    "W03": ["kuala lumpur", "kuchai lama", "segambut", "kepong", "setapak", "wangsa maju", "sentul", "bangsar",
            "jalan tun razak", "jalan loke yew", "kampung baru", "dbkl"],
    "W04": ["gombak", "rawang", "selayang", "batu caves"], "L01": ["hulu langat", "kajang", "semenyih", "bangi"],
    "L02": ["sepang", "cyberjaya", "dengkil"], "L03": ["kuala langat", "banting", "jenjarom"]}
STATES = {"Kelantan": ["kelantan"], "Terengganu": ["terengganu"], "Selangor": ["selangor", "lembah klang",
                                                                              "klang valley"],
          "Kuala Lumpur": ["kuala lumpur", "ibu kota"]}
FEED_QUERIES = [
    ('(banjir OR "banjir kilat" OR "hujan lebat" OR "air naik") (Kelantan OR Terengganu OR Selangor OR '
     '"Kuala Lumpur" OR "Shah Alam" OR Klang)', "ms"),
    ('("flash flood" OR "flash floods" OR flood OR floods OR "heavy rain" OR downpour) (Kelantan OR Terengganu OR '
     'Selangor OR "Kuala Lumpur" OR "Shah Alam" OR Klang)', "en")]

FLASH = re.compile(r"flash flood|banjir kilat", re.I)
FLOOD = re.compile(r"flood|banjir|air naik|evacuat|dipindahkan|mangsa|inundat|submerged|waterlogged|dinaiki air|"
                   r"ditenggelami|\bpps\b|pusat pemindahan|relief cent", re.I)
RAIN = re.compile(r"heavy rain|downpour|thunderstorm|hujan lebat|ribut petir|amaran hujan|rain warning|monsoon|"
                  r"monsun|tengkujuh", re.I)
# a flood that actually happened (used for the review list in daily_update.py)
IMPACT = re.compile(r"flash flood|floods? hit|flooded|flooding|evacuat|inundat|submerged|waterlogged|relief cent|"
                    r"victims|banjir kilat|dinaiki air|mangsa|dipindahkan|terjejas|ditenggelami|\bpps\b|"
                    r"pusat pemindahan|dilanda banjir|landa banjir", re.I)
NOT_EVENT = re.compile(r"diramal|ramalan|berisiko|risiko|bersedia|siap ?siaga|persiapan|kesiapsiagaan|forecast|"
                       r"\brisk|prepar|belanjawan|budget|projek|project|mitigasi|mitigation|hotspot|titik banjir|"
                       r"\b2014\b|\b2021\b|anniversary|insurance|insurans|bekalan|supplies|psikolog|latihan|drill",
                       re.I)
# stories that are about floods only in passing (kept out of the live feed)
OFF_TOPIC = re.compile(r"belanjawan|budget|insurance|insurans|anniversary|\b2014\b|\b2021\b|psikolog|latihan|drill|"
                       r"saham|stock|property|hartanah|football|bola sepak|concert|konsert", re.I)


SOCIAL = re.compile(r"facebook|youtube|tiktok|instagram|twitter|^x$|threads|reddit", re.I)


def match_districts(title):
    """Every study district named in a headline, in the order they are mentioned."""
    t = re.sub(r"klang valley|lembah klang|greater kl", " ", title.lower())
    hits = []
    for u, places in NEWS_PLACES.items():
        pos = [m.start() for p in places for m in re.finditer(rf"\b{re.escape(p)}\b", t)]
        if pos:
            hits.append((min(pos), u))
    return [u for _, u in sorted(hits)]


def match_district(title):
    """The first study district named in a headline, or None."""
    hits = match_districts(title)
    return hits[0] if hits else None


def match_state(title):
    t = title.lower()
    for s, words in STATES.items():
        if any(w in t for w in words):
            return s
    return None


def kind(title):
    if FLASH.search(title):
        return "Flash flood"
    if FLOOD.search(title):
        return "Flood"
    if RAIN.search(title):
        return "Heavy rain"
    return None


def search(query, lang, days=2, tries=3):
    """Raw items from one Google News RSS search: headline, outlet, published (MYT), link."""
    p = {"q": f"{query} when:{days}d", "hl": "en-MY" if lang == "en" else "ms", "gl": "MY", "ceid": f"MY:{lang}"}
    for attempt in range(tries):
        try:
            r = requests.get(RSS, params=p, headers=UA, timeout=20)
            root = ET.fromstring(r.content)
            break
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(4 * (attempt + 1))
    out = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        src = (it.findtext("source") or "").strip()
        head = title.rsplit(" - ", 1)[0] if src and title.endswith(src) else title
        if SOCIAL.search(src) or SOCIAL.search(head.split(".")[0]):      # news outlets only
            continue
        pub = it.findtext("pubDate")
        pub = parsedate_to_datetime(pub).astimezone(pd.Timestamp.now(tz=TZ).tzinfo).replace(tzinfo=None) if pub else None
        out.append(dict(headline=head, outlet=src, published=pub, link=it.findtext("link")))
    return out


def latest(days=2, limit=40):
    """Live feed: flood, flash flood and heavy-rain headlines for the study area, newest first."""
    rows = []
    for q, lang in FEED_QUERIES:
        try:
            rows += search(q, lang, days)
        except Exception:
            continue
    rows = [r for r in rows if r["published"] is not None]
    feed = []
    for r in rows:
        h = r["headline"]
        k = kind(h)
        us = match_districts(h)
        s = match_state(h)
        if not k or OFF_TOPIC.search(h) or not (us or s):
            continue
        feed.append(dict(r, kind=k, unit_id=us[0] if us else None, unit_ids=";".join(us), state=s))
    if not feed:
        return pd.DataFrame(columns=["headline", "outlet", "published", "link", "kind", "unit_id", "state"])
    f = pd.DataFrame(feed)
    f["key"] = f.headline.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    f = f.sort_values("published", ascending=False).drop_duplicates("key").drop(columns="key")
    return f.head(limit).reset_index(drop=True)
