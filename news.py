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
        src_el = it.find("source")
        pub = _when(it.findtext("pubDate"))
        out.append(dict(headline=head, outlet=src, published=pub, link=it.findtext("link"), image=None, summary="",
                        site=src_el.get("url", "") if src_el is not None else ""))
    return out


# ------------------------------------------------------------------------------ outlet feeds (photos and summaries)
# Malaysian outlets whose RSS feeds carry a photo and a summary for each story. Each holds only the latest
# 10-50 stories of all kinds; only flood and heavy-rain stories in the study area are kept.
OUTLET_FEEDS = [
    ("Malay Mail", "https://www.malaymail.com/feed/rss/malaysia"),
    ("Free Malaysia Today", "https://www.freemalaysiatoday.com/category/nation/feed/"),
    ("Berita Harian", "https://www.bharian.com.my/feed"),
    ("NST", "https://www.nst.com.my/feed"),
    ("The Sun", "https://thesun.my/rss"),
    ("The Sun", "https://thesun.my/?s=flood&feed=rss2"),                  # search feed: flood stories only
    ("Utusan Malaysia", "https://www.utusan.com.my/feed/"),
    ("Harian Metro", "https://www.hmetro.com.my/feed"),
    ("Kosmo", "https://www.kosmo.com.my/feed/"),
    ("Kosmo", "https://www.kosmo.com.my/?s=banjir&feed=rss2"),            # search feed: banjir stories only
    ("Sinar Harian", "https://www.sinarharian.com.my/rssFeed/211"),
    ("Bernama", "https://www.bernama.com/en/rssfeed.php"),
]
# "KUALA LUMPUR, Nov 19 —", "Kuala Lumpur:", "KOTA BHARU -": up to four words before the separator
DATELINE = re.compile(r"^\s*[A-Z][A-Za-z.'’]*(\s+[A-Z][A-Za-z.'’]*){0,3}(,\s*[A-Z][a-z]{2,8}\.?\s*\d{1,2})?"
                      r"\s*(\(Bernama\))?\s*[:—–-]+\s*")
MEDIA = "{http://search.yahoo.com/mrss/}"
CONTENT = "{http://purl.org/rss/1.0/modules/content/}encoded"


def _when(text):
    if not text:
        return None
    try:
        return parsedate_to_datetime(text).astimezone(pd.Timestamp.now(tz=TZ).tzinfo).replace(tzinfo=None)
    except Exception:
        t = pd.to_datetime(text, errors="coerce", utc=True)
        return None if pd.isna(t) else t.tz_convert(TZ).tz_localize(None)


def _image(it):
    for tag in (f"{MEDIA}content", f"{MEDIA}thumbnail", "enclosure"):
        for el in it.findall(tag):
            u = el.get("url", "")
            if u and (el.get("medium") in (None, "image") or re.search(r"\.(jpe?g|png|webp)", u, re.I)):
                return u
    for field in ("description", CONTENT):
        m = re.search(r'<img[^>]+src="([^"]+)"', it.findtext(field) or "")
        if m:
            return m.group(1)
    return None


def _summary(it, n=220):
    t = re.sub(r"<[^>]+>", " ", it.findtext("description") or "")
    t = re.sub(r"\s+", " ", t.replace("&nbsp;", " ").replace("&amp;", "&")).strip()
    return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + "…"


def outlet_items(name, url):
    r = requests.get(url, headers=UA, timeout=12)
    root = ET.fromstring(r.content)
    site = re.match(r"https?://[^/]+", url).group(0)
    return [dict(headline=(it.findtext("title") or "").strip(), outlet=name, published=_when(it.findtext("pubDate")),
                 link=(it.findtext("link") or "").strip(), image=_image(it), summary=_summary(it), site=site)
            for it in root.iter("item")]


def _all_raw(days):
    """Google News searches plus the outlet feeds, fetched in parallel; a source that fails is skipped."""
    from concurrent.futures import ThreadPoolExecutor
    jobs = [(search, (q, lang, days)) for q, lang in FEED_QUERIES] + \
           [(outlet_items, (n, u)) for n, u in OUTLET_FEEDS]
    rows = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        for fut in [ex.submit(f, *a) for f, a in jobs]:
            try:
                rows += fut.result(timeout=25)
            except Exception:
                continue
    return rows


def latest(days=2, limit=60):
    """Live feed: flood, flash-flood and heavy-rain stories for the study area, newest first, with a photo and a
    summary where the outlet provides them."""
    now = pd.Timestamp.now(tz=TZ).tz_localize(None)
    feed = []
    for r in _all_raw(days):
        h = r["headline"]
        if not h or r["published"] is None or r["published"] < now - pd.Timedelta(days=days):
            continue
        k = kind(h)
        body = DATELINE.sub("", r["summary"] or "")      # "KUALA LUMPUR, Nov 19 —" is where it was written, not where
        text = f"{h} {body}"
        us = match_districts(h) or match_districts(body)
        s = match_state(text)
        if not k or OFF_TOPIC.search(h) or not (us or s):
            continue
        feed.append(dict(r, kind=k, unit_id=us[0] if us else None, unit_ids=";".join(us), state=s))
    cols = ["headline", "outlet", "published", "link", "image", "summary", "site", "kind", "unit_id", "unit_ids",
            "state"]
    if not feed:
        return pd.DataFrame(columns=cols)
    f = pd.DataFrame(feed)[cols]
    f["key"] = f.headline.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    # the same story from Google News and from the outlet's own feed: keep the copy with a photo
    f["has_img"] = f.image.notna()
    f = f.sort_values(["has_img", "published"], ascending=False).drop_duplicates("key")
    f = f.sort_values("published", ascending=False).drop(columns=["key", "has_img"])
    return f.head(limit).reset_index(drop=True)
