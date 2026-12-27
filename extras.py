"""More tools for the assistant: reminders, lists, weather, a calendar, real pictures and voice memos.

Reminders, lists and weather are free. Weather comes from Open-Meteo (free, no key, for
non-commercial use) plus US weather alerts from the National Weather Service. The calendar
reads a member's own secret iCal address, which they paste on a one-time web page.
Real pictures and voice memos need an OpenAI API key (OPENAI_API_KEY in Render); without
it, those two tools simply stay off.
"""

import io
import os
import re
import subprocess
import tempfile
from datetime import date, datetime, timedelta
from urllib.parse import quote, urlparse
from zoneinfo import ZoneInfo

import requests
from PIL import Image

import store

TIMEZONE = os.environ.get("TIMEZONE", "America/New_York")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
IMAGE_MODEL = os.environ.get("IMAGE_MODEL", "gpt-image-2.6-flare").strip()
IMAGE_QUALITY = os.environ.get("IMAGE_QUALITY", "low").strip()
# Real pictures cost money, so each number gets a few a day (the owner gets more).
IMAGE_DAILY_LIMIT = int(os.environ.get("IMAGE_DAILY_LIMIT", "5"))
TRANSCRIBE_MODEL = os.environ.get("TRANSCRIBE_MODEL", "gpt-transcribe").strip()
VOICE_MEMO_DAILY_LIMIT = int(os.environ.get("VOICE_MEMO_DAILY_LIMIT", "20"))
MAX_AUDIO_BYTES = 20 * 1024 * 1024
USER_AGENT = "FlipPhoneAI-SMS/1.0 (weather lookups)"


def _tz(name):
    try:
        return ZoneInfo(name or TIMEZONE)
    except Exception:
        return ZoneInfo(TIMEZONE)


def _today(tz=None):
    return datetime.now(_tz(tz)).strftime("%Y-%m-%d")


# ---------- reminders ----------

REPEATS = ("", "daily", "weekdays", "weekly", "monthly")


def _parse_when(when, tz):
    when = " ".join(str(when or "").replace("T", " ").split())
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %I:%M %p", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(when, fmt)
            if fmt == "%Y-%m-%d":
                dt = dt.replace(hour=9)
            return dt.replace(tzinfo=_tz(tz))
        except ValueError:
            pass
    return None


def next_time(due_at, repeat, tz):
    """The next time a repeating reminder goes off, after due_at (a timestamp)."""
    local = datetime.fromtimestamp(due_at, _tz(tz))
    if repeat == "daily":
        nxt = local + timedelta(days=1)
    elif repeat == "weekdays":
        nxt = local + timedelta(days=1)
        while nxt.weekday() >= 5:
            nxt += timedelta(days=1)
    elif repeat == "weekly":
        nxt = local + timedelta(days=7)
    elif repeat == "monthly":
        month = local.month % 12 + 1
        year = local.year + (local.month == 12)
        day = min(local.day, 28)
        nxt = local.replace(year=year, month=month, day=day)
    else:
        return None
    # Keep the same wall-clock time across daylight saving changes.
    return nxt.replace(tzinfo=None).replace(tzinfo=_tz(tz)).timestamp()


def _describe_time(ts, tz):
    return datetime.fromtimestamp(ts, _tz(tz)).strftime("%a %b %-d at %-I:%M %p")


def set_reminder(phone, args):
    tz = str(args.get("timezone") or TIMEZONE)
    when = _parse_when(args.get("when"), tz)
    message = " ".join(str(args.get("message", "")).split())[:300]
    repeat = str(args.get("repeat") or "").lower()
    if repeat not in REPEATS:
        repeat = ""
    if not when:
        return "Couldn't read that time. Use the format YYYY-MM-DD HH:MM in 24-hour time."
    if not message:
        return "What should the reminder say?"
    if when.timestamp() < datetime.now().timestamp() - 60:
        return "That time has already passed. Ask what time they meant."
    rid = store.add_reminder(phone, when.timestamp(), message, repeat, tz)
    if not rid:
        return f"They already have {store.MAX_REMINDERS} reminders waiting. Cancel one first."
    every = f", repeating {repeat}" if repeat else ""
    return f"Reminder #{rid} set for {_describe_time(when.timestamp(), tz)}{every}: {message}"


def list_reminders(phone):
    items = store.list_reminders(phone)
    if not items:
        return "No reminders waiting."
    return "\n".join(f"#{r['id']} {_describe_time(r['due_at'], r['tz'])}"
                     f"{' (' + r['repeat'] + ')' if r['repeat'] else ''}: {r['body']}" for r in items)


def cancel_reminder(phone, args):
    try:
        rid = int(str(args.get("id", "")).lstrip("#"))
    except ValueError:
        return "Which reminder? Give its number from list_reminders."
    return f"Cancelled reminder #{rid}." if store.cancel_reminder(phone, rid) else f"No waiting reminder #{rid}."


# ---------- lists ----------

def _list_name(name):
    return " ".join(str(name or "").lower().split())[:40] or "list"


def update_list(phone, args):
    name = _list_name(args.get("list"))
    items = store.get_list(phone, name) or []
    if args.get("clear"):
        items = []
    added = [" ".join(str(i).split())[:120] for i in (args.get("add") or []) if str(i).strip()]
    for item in added:
        if item.lower() not in (i.lower() for i in items):
            items.append(item)
    removed = 0
    for item in args.get("remove") or []:
        key = str(item).strip().lower()
        before = len(items)
        items = [i for i in items if i.lower() != key]
        if len(items) == before:  # no exact match: remove the first item that contains it
            for i in items:
                if key and key in i.lower():
                    items.remove(i)
                    break
        removed += before - len(items)
    items = items[:100]
    if not items and args.get("clear") and not added:
        store.delete_list(phone, name)
        return f"Cleared the {name} list."
    if not store.save_list(phone, name, items):
        return f"They already have {store.MAX_LISTS} lists. Clear one first."
    return f"The {name} list now has {len(items)} item(s): " + ("; ".join(items) or "(empty)")


def show_list(phone, args):
    name = args.get("list")
    if not name:
        names = store.list_names(phone)
        return "Lists: " + ", ".join(f"{n} ({c})" for n, c in names) if names else "No lists yet."
    name = _list_name(name)
    items = store.get_list(phone, name)
    if items is None:
        return f"No list called {name}."
    return f"{name}: " + ("; ".join(items) if items else "(empty)")


# ---------- weather ----------

WEATHER_CODES = {
    0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "cloudy", 45: "fog", 48: "freezing fog",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "freezing drizzle", 57: "freezing drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "freezing rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "rain showers",
    81: "rain showers", 82: "heavy rain showers", 85: "snow showers", 86: "heavy snow showers",
    95: "thunderstorms", 96: "thunderstorms with hail", 99: "thunderstorms with hail",
}

US_STATES = {
    "al": "alabama", "ak": "alaska", "az": "arizona", "ar": "arkansas", "ca": "california",
    "co": "colorado", "ct": "connecticut", "de": "delaware", "dc": "district of columbia",
    "fl": "florida", "ga": "georgia", "hi": "hawaii", "id": "idaho", "il": "illinois",
    "in": "indiana", "ia": "iowa", "ks": "kansas", "ky": "kentucky", "la": "louisiana",
    "me": "maine", "md": "maryland", "ma": "massachusetts", "mi": "michigan", "mn": "minnesota",
    "ms": "mississippi", "mo": "missouri", "mt": "montana", "ne": "nebraska", "nv": "nevada",
    "nh": "new hampshire", "nj": "new jersey", "nm": "new mexico", "ny": "new york",
    "nc": "north carolina", "nd": "north dakota", "oh": "ohio", "ok": "oklahoma", "or": "oregon",
    "pa": "pennsylvania", "ri": "rhode island", "sc": "south carolina", "sd": "south dakota",
    "tn": "tennessee", "tx": "texas", "ut": "utah", "vt": "vermont", "va": "virginia",
    "wa": "washington", "wv": "west virginia", "wi": "wisconsin", "wy": "wyoming",
}


def _geocode(place):
    parts = [p.strip() for p in str(place).split(",") if p.strip()]
    if not parts:
        return None
    name, hints = parts[0], [p.lower() for p in parts[1:]]
    hints = [US_STATES.get(h, h) for h in hints]
    zip_match = re.fullmatch(r"\d{5}", name)
    params = {"name": name, "count": 10, "language": "en", "format": "json"}
    if zip_match:
        params["countryCode"] = "US"
    r = requests.get("https://geocoding-api.open-meteo.com/v1/search", params=params, timeout=10)
    r.raise_for_status()
    results = r.json().get("results") or []
    if not results:
        return None

    def score(res):
        fields = " ".join(str(res.get(k, "")) for k in ("admin1", "admin2", "country", "country_code")).lower()
        return sum(h in fields for h in hints)

    best = max(results, key=lambda res: (score(res), res.get("population") or 0))
    label = ", ".join(x for x in (best.get("name"), best.get("admin1"), best.get("country_code")) if x)
    return best["latitude"], best["longitude"], label, best.get("country_code", "")


def _nws_alerts(lat, lon):
    try:
        r = requests.get("https://api.weather.gov/alerts/active", params={"point": f"{lat:.4f},{lon:.4f}"},
                         headers={"User-Agent": USER_AGENT, "Accept": "application/geo+json"}, timeout=8)
        r.raise_for_status()
        events = [f["properties"].get("headline") or f["properties"].get("event")
                  for f in r.json().get("features", [])]
        return [e for e in events if e][:3]
    except Exception:
        return []


def get_weather(args):
    place = str(args.get("place", "")).strip()
    try:
        days = max(1, min(int(args.get("days") or 3), 7))
    except ValueError:
        days = 3
    if not place:
        return "Which place? Ask them, or use where they live if your notes say."
    try:
        found = _geocode(place)
        if not found:
            return f"Couldn't find a place called {place}. Ask for a nearby city or a ZIP code."
        lat, lon, label, country = found
        r = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": days,
            "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m,precipitation",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "temperature_unit": "fahrenheit", "wind_speed_unit": "mph", "precipitation_unit": "inch",
        }, timeout=10)
        r.raise_for_status()
        data = r.json()
    except requests.RequestException:
        return "The weather service didn't answer. Try web search instead."
    cur = data.get("current", {})
    lines = [f"Weather for {label} (Open-Meteo, temps in F):",
             f"Now: {round(cur.get('temperature_2m', 0))}F, feels like {round(cur.get('apparent_temperature', 0))}F, "
             f"{WEATHER_CODES.get(cur.get('weather_code'), 'unknown sky')}, wind {round(cur.get('wind_speed_10m', 0))} mph."]
    d = data.get("daily", {})
    for i, day in enumerate(d.get("time", [])):
        name = datetime.strptime(day, "%Y-%m-%d").strftime("%a %b %-d")
        rain = (d.get("precipitation_probability_max") or [None] * 7)[i]
        lines.append(f"{name}: high {round(d['temperature_2m_max'][i])}F, low {round(d['temperature_2m_min'][i])}F, "
                     f"{WEATHER_CODES.get(d['weather_code'][i], '')}"
                     + (f", {rain}% chance of rain or snow" if rain is not None else ""))
    if country == "US":
        alerts = _nws_alerts(lat, lon)
        if alerts:
            lines.append("Weather alerts (National Weather Service): " + " | ".join(alerts))
    return "\n".join(lines)


# ---------- calendar (read-only, from the member's secret iCal address) ----------

CALENDAR_HOSTS = ("calendar.google.com", "outlook.live.com", "outlook.office365.com", "outlook.office.com")


def clean_calendar_url(url):
    """Return a safe https iCal address, or '' if it isn't one we accept."""
    url = (url or "").strip()
    if url.startswith("webcal://"):
        url = "https://" + url[len("webcal://"):]
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    ok = parsed.scheme == "https" and (host in CALENDAR_HOSTS or re.fullmatch(r"p\d+-caldav\.icloud\.com", host))
    return url if ok and not parsed.username and parsed.port in (None, 443) else ""


def calendar_events(url, args):
    import icalendar
    import recurring_ical_events
    tz = _tz(TIMEZONE)
    try:
        start = datetime.strptime(str(args.get("start_date") or _today()), "%Y-%m-%d").date()
    except ValueError:
        start = date.today()
    try:
        days = max(1, min(int(args.get("days") or 1), 31))
    except ValueError:
        days = 1
    try:
        r = requests.get(url, timeout=15, allow_redirects=False)
        r.raise_for_status()
        cal = icalendar.Calendar.from_ical(r.content)
    except Exception:
        return "Couldn't read their calendar. The link may have been reset; they can text CONNECT CALENDAR again."
    begin = datetime.combine(start, datetime.min.time(), tz)
    events = recurring_ical_events.of(cal).between(begin, begin + timedelta(days=days))
    rows = []
    for ev in events:
        s = ev.get("DTSTART").dt
        title = str(ev.get("SUMMARY") or "(no title)")
        where = str(ev.get("LOCATION") or "")
        if isinstance(s, datetime):
            s = s.astimezone(tz) if s.tzinfo else s.replace(tzinfo=tz)
            when, key = s.strftime("%a %b %-d %-I:%M %p"), s
        else:
            when, key = s.strftime("%a %b %-d") + " (all day)", datetime.combine(s, datetime.min.time(), tz)
        rows.append((key, f"{when}: {title}" + (f" at {where}" if where else "")))
    rows.sort(key=lambda x: x[0])
    span = start.strftime("%b %-d") + (f" to {(start + timedelta(days=days - 1)):%b %-d}" if days > 1 else "")
    if not rows:
        return f"Nothing on their calendar for {span}."
    return f"Calendar for {span}:\n" + "\n".join(r for _, r in rows[:40])


def calendar_add_link(args):
    title = " ".join(str(args.get("title", "")).split())[:120] or "Event"
    tz = str(args.get("timezone") or TIMEZONE)
    start = _parse_when(args.get("start"), tz)
    if not start:
        return "Couldn't read the start time. Use YYYY-MM-DD HH:MM."
    end = _parse_when(args.get("end"), tz) if args.get("end") else start + timedelta(hours=1)
    fmt = "%Y%m%dT%H%M%S"
    link = ("https://calendar.google.com/calendar/render?action=TEMPLATE"
            f"&text={quote(title)}&dates={start.strftime(fmt)}/{end.strftime(fmt)}&ctz={quote(tz)}")
    if args.get("details"):
        link += "&details=" + quote(str(args["details"])[:300])
    return ("Text them this link. Tapping it opens Google Calendar with the event filled in, "
            f"and they tap Save: {link}")


# ---------- real pictures (OpenAI) ----------

def make_image(phone, role, args, pictures):
    if not OPENAI_API_KEY:
        return "Real pictures aren't turned on. Draw one with send_picture instead."
    limit = IMAGE_DAILY_LIMIT * (4 if role == "owner" else 1)
    if not store.bump_usage(phone, "image", _today(), limit):
        return f"They've used today's {limit} real pictures. Offer a drawing instead, or try tomorrow."
    prompt = " ".join(str(args.get("prompt", "")).split())[:2000]
    if not prompt:
        return "Describe the picture to make."
    body = {"model": IMAGE_MODEL, "prompt": prompt, "size": "1024x1024", "n": 1}
    if IMAGE_QUALITY:
        body["quality"] = IMAGE_QUALITY
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}
    try:
        r = requests.post("https://api.openai.com/v1/images/generations", json=body, headers=headers, timeout=120)
        if r.status_code == 400 and "quality" in body and "quality" in r.text:
            body.pop("quality")
            r = requests.post("https://api.openai.com/v1/images/generations", json=body, headers=headers, timeout=120)
        if r.status_code == 400:
            return "The picture service turned that request down. Suggest a different picture."
        r.raise_for_status()
        item = r.json()["data"][0]
        import base64
        raw = base64.b64decode(item["b64_json"]) if item.get("b64_json") else \
            requests.get(item["url"], timeout=30).content
    except Exception:
        return "The picture service didn't work just now. Offer a drawing instead."
    # Phones and carriers handle small JPEGs best.
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    img.thumbnail((1024, 1024))
    out = io.BytesIO()
    img.save(out, "JPEG", quality=82)
    caption = " ".join(str(args.get("caption", "")).split())[:100] or "a picture"
    pictures.append({"id": store.save_media(out.getvalue(), "image/jpeg"), "caption": caption})
    return "Picture ready. It will be attached to your text, so just write a short message to go with it."


# ---------- voice memos (OpenAI) ----------

def _to_mp3(data):
    """Convert any audio (phones often send AMR or 3GPP) to MP3 with a bundled ffmpeg."""
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "in"), os.path.join(d, "out.mp3")
        with open(src, "wb") as f:
            f.write(data)
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", src, "-ac", "1", "-ar", "16000",
                        "-b:a", "48k", dst], check=True, timeout=60)
        with open(dst, "rb") as f:
            return f.read()


def can_transcribe():
    return bool(OPENAI_API_KEY)


def transcribe(phone, data):
    """Turn a voice memo into text. Returns the text, or None if it couldn't be done."""
    if not OPENAI_API_KEY or len(data) > MAX_AUDIO_BYTES:
        return None
    if not store.bump_usage(phone, "voice", _today(), VOICE_MEMO_DAILY_LIMIT):
        return None
    mp3 = _to_mp3(data)
    r = requests.post("https://api.openai.com/v1/audio/transcriptions",
                      headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
                      data={"model": TRANSCRIBE_MODEL, "response_format": "text"},
                      files={"file": ("memo.mp3", mp3, "audio/mpeg")}, timeout=120)
    r.raise_for_status()
    return r.text.strip()


# ---------- tool definitions ----------

REMINDER_TOOLS = [
    {"name": "set_reminder",
     "description": "Text this person a reminder later. Only for reminders they ask for themselves. "
                    "'when' is their local time as YYYY-MM-DD HH:MM (24-hour). Work out the date from "
                    "today's date in the system prompt. Tell them the time you set.",
     "input_schema": {"type": "object", "properties": {
         "when": {"type": "string"}, "message": {"type": "string"},
         "repeat": {"type": "string", "enum": list(REPEATS)},
         "timezone": {"type": "string", "description": "IANA zone, only if they live in another zone"}},
         "required": ["when", "message"]}},
    {"name": "list_reminders", "description": "Show this person's waiting reminders with their numbers.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "cancel_reminder", "description": "Cancel one of this person's reminders by its number.",
     "input_schema": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}},
]

LIST_TOOLS = [
    {"name": "update_list",
     "description": "Add items to, take items off, or clear one of this person's lists (like groceries "
                    "or to-do). A list is made the first time something is added.",
     "input_schema": {"type": "object", "properties": {
         "list": {"type": "string"}, "add": {"type": "array", "items": {"type": "string"}},
         "remove": {"type": "array", "items": {"type": "string"}}, "clear": {"type": "boolean"}},
         "required": ["list"]}},
    {"name": "show_list", "description": "Show one of this person's lists, or leave 'list' out to see all their lists.",
     "input_schema": {"type": "object", "properties": {"list": {"type": "string"}}}},
]

WEATHER_TOOL = {
    "name": "get_weather",
    "description": "Current weather and the daily forecast (up to 7 days) for a place, plus US weather "
                   "alerts. Use this for any weather question instead of web search.",
    "input_schema": {"type": "object", "properties": {
        "place": {"type": "string", "description": "City and state or country, or a US ZIP code"},
        "days": {"type": "integer"}}, "required": ["place"]}}

CALENDAR_TOOLS = [
    {"name": "calendar_events", "description": "Read events on this person's own connected calendar.",
     "input_schema": {"type": "object", "properties": {
         "start_date": {"type": "string", "description": "YYYY-MM-DD, default today"},
         "days": {"type": "integer", "description": "How many days, default 1"}}}},
]

CALENDAR_ADD_TOOL = {
    "name": "calendar_add_link",
    "description": "Make a link that adds an event to Google Calendar when tapped. You can't add events "
                   "yourself, so text them the link. Times are their local time, YYYY-MM-DD HH:MM.",
    "input_schema": {"type": "object", "properties": {
        "title": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"},
        "details": {"type": "string"}, "timezone": {"type": "string"}}, "required": ["title", "start"]}}

IMAGE_TOOL = {
    "name": "make_image",
    "description": "Make a real, photo-like or illustrated picture and text it to them. Use it when they "
                   "want an actual picture; use send_picture for diagrams, charts and simple drawings. "
                   "Never make pictures of real people, sexual content, or anything unsafe.",
    "input_schema": {"type": "object", "properties": {
        "prompt": {"type": "string", "description": "A detailed description of the picture"},
        "caption": {"type": "string"}}, "required": ["prompt"]}}

PROMPT = (
    " You can set reminders that you text them later, keep lists for them, and look up the weather."
    " For weather, use get_weather with the place they name, or where your notes say they live;"
    " if you don't know, ask."
)
CALENDAR_PROMPT = " Their calendar is connected: use calendar_events when they ask what's on it."
NO_CALENDAR_PROMPT = (" Their calendar isn't connected. If they ask about it, tell them to text "
                      "CONNECT CALENDAR to link it (read-only).")


def tools_for(phone, texting, pictures):
    """The extra tools and prompt text for this person."""
    tools = REMINDER_TOOLS + LIST_TOOLS + [WEATHER_TOOL, CALENDAR_ADD_TOOL]
    prompt = PROMPT
    if store.get_calendar(phone):
        tools += CALENDAR_TOOLS
        prompt += CALENDAR_PROMPT
    else:
        prompt += NO_CALENDAR_PROMPT
    if texting and pictures is not None and OPENAI_API_KEY:
        tools.append(IMAGE_TOOL)
        prompt += (" For a real or photo-like picture, use make_image; keep send_picture for diagrams, "
                   "charts and simple drawings.")
    return tools, prompt


TOOL_NAMES = {t["name"] for t in REMINDER_TOOLS + LIST_TOOLS + CALENDAR_TOOLS + [
    WEATHER_TOOL, CALENDAR_ADD_TOOL, IMAGE_TOOL]}


def run_tool(phone, role, name, args, pictures, decrypt):
    if name == "set_reminder":
        return set_reminder(phone, args)
    if name == "list_reminders":
        return list_reminders(phone)
    if name == "cancel_reminder":
        return cancel_reminder(phone, args)
    if name == "update_list":
        return update_list(phone, args)
    if name == "show_list":
        return show_list(phone, args)
    if name == "get_weather":
        return get_weather(args)
    if name == "calendar_add_link":
        return calendar_add_link(args)
    if name == "calendar_events":
        secret = store.get_calendar(phone)
        url = clean_calendar_url(decrypt(secret)) if secret else ""
        return calendar_events(url, args) if url else "Their calendar isn't connected."
    if name == "make_image":
        if pictures is None:
            return "Pictures can only be sent by text."
        return make_image(phone, role, args, pictures)
    return f"Unknown tool {name}."
