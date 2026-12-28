"""Chat with Claude over SMS or a phone call, with one shared number for many people.

Every phone number that texts in is its own little account, saved in the
database (Postgres such as Neon, or SQLite for testing): its own conversation,
its own memory of things it asked Claude to remember, and optionally its own
connected Gmail. Only members the owner has activated reach Claude. A number
that isn't active yet gets the sign-up confirmation (by text) or a short
"text JOIN to sign up" message (by phone).

The owner manages members by texting the service number:
  ADD +15551234567 [name]   let a number in (also un-bans)
  REMOVE +15551234567       take a number out
  BAN +15551234567          block a number completely: no replies, calls rejected
  LIST                      see who's in
  WAITING                   see numbers that texted but aren't in yet
  FEATURE: idea             email a feature request to the owner's Gmail (owner and admins)
  ADMIN +15551234567 [name] make a number an admin (owner and admins)
  UNADMIN +15551234567      take admin away (admins set in Render stay until changed there)
  ADMINS                    see who's an admin

Texting the temporary admin code (the TEMP_ADMIN_CODE setting in Render) from any number makes
that number an admin for 2 minutes, and the owner and admins get a text saying so.

When a member texts or says something inappropriate (swearing, slurs, sexual stuff, or asking
about unsafe things), the owner and admins get a text saying that member got flagged. The
message itself isn't sent to them.

On a call, the owner can press 8 five times (88888) while Claude is listening to
open a keypad admin menu: add, ban, or hear the member and waiting lists.

Twilio forwards each incoming text to POST /sms and each call to POST /voice.
Answers that take a while (web search, email) are worked out in the background:
calls wait on /voice/wait, and texts are sent through Twilio's API once ready.

Pictures work both ways (see media.py): photos texted in are shown to Claude, and
Claude can text back simple pictures it draws as SVG, served from /media/<id>.png.
"""

import hmac
import os
import re
import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import anthropic
from flask import Flask, Response, abort, request
from twilio.request_validator import RequestValidator
from twilio.rest import Client as TwilioClient
from twilio.twiml.messaging_response import MessagingResponse
from twilio.twiml.voice_response import VoiceResponse

import gmail
import media
import store
import extras
from pages import CONTACT_EMAIL, PAY_LINK, PRICE_TEXT, SERVICE_NAME, SMS_NUMBER, pages

ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5")
TWILIO_AUTH_TOKEN = os.environ.get("TWILIO_AUTH_TOKEN", "")
# Lets the app text replies once they're ready, so slow answers aren't cut off,
# and lets it text the owner when a new number writes in.
TWILIO_ACCOUNT_SID = os.environ.get("TWILIO_ACCOUNT_SID", "").strip()
# Numbers that are always allowed, comma-separated, e.g. "+15551234567". More can be
# added by texting ADD. The owner's number (below) is always allowed.
ALLOWED_NUMBERS = {p for p in (store.normalize_phone(n) for n in
                               os.environ.get("ALLOWED_NUMBERS", "").split(",")) if p}
# The number(s) that can text ADD / REMOVE / LIST and open the call admin menu, comma-separated
# if you have more than one phone. Defaults to the first ALLOWED_NUMBERS entry.
OWNER_NUMBERS = [p for p in (store.normalize_phone(n) for n in
                             os.environ.get("OWNER_NUMBER", "").split(",")) if p] or [
    p for p in (store.normalize_phone(n) for n in os.environ.get("ALLOWED_NUMBERS", "").split(",")) if p][:1]
# The first owner number gets the "new number texted" notices.
OWNER_NUMBER = OWNER_NUMBERS[0] if OWNER_NUMBERS else None
# Helpers who can manage members (ADD, REMOVE, BAN, LIST, WAITING, or by asking Claude) and
# also get the "new number texted" notices, comma-separated. Unlike the owner, they never
# get the owner's Gmail.
ADMIN_NUMBERS = [p for p in (store.normalize_phone(n) for n in
                             os.environ.get("ADMIN_NUMBERS", "").split(",")) if p and p not in OWNER_NUMBERS]
MANAGERS = ("owner", "admin")
HISTORY_TURNS = int(os.environ.get("HISTORY_TURNS", "20"))
# Most texts a member (not the owner) can send in 24 hours. 0 means no limit.
DAILY_LIMIT = int(os.environ.get("DAILY_LIMIT", "50"))
MAX_SMS_CHARS = 1500  # Twilio's limit is 1600 characters per message
MAX_MEMORY_CHARS = 2000
VOICE_MODEL = os.environ.get("VOICE_MODEL", "claude-sonnet-5-5")
# Any Twilio text-to-speech voice name, e.g. "Polly.Matthew-Neural".
VOICE_NAME = os.environ.get("VOICE_NAME", "Polly.Joanna-Neural")
# How fast the voice talks: "100%" is normal, "120%" a bit quicker. Works with Polly voices.
VOICE_RATE = os.environ.get("VOICE_RATE", "120%").strip()
# Keys the owner presses during a call to open the admin menu.
ADMIN_CODE = os.environ.get("ADMIN_CODE", "88888").strip()
# Texting this code from any number makes that number an admin for TEMP_ADMIN_MINUTES.
# It lives only in Render's settings, never in this public code. Unset (or under 6 digits) = off.
TEMP_ADMIN_CODE = re.sub(r"\D", "", os.environ.get("TEMP_ADMIN_CODE", ""))
if len(TEMP_ADMIN_CODE) < 6:
    TEMP_ADMIN_CODE = ""
TEMP_ADMIN_MINUTES = float(os.environ.get("TEMP_ADMIN_MINUTES", "2"))
# Wrong tries at the code before it stops working: per number per day, and for everyone per day.
TEMP_CODE_TRIES_PER_NUMBER = 5
TEMP_CODE_TRIES_PER_DAY = 30
# Speech recognition model for calls. Other options: deepgram_nova-3, phone_call, googlev2_chirp_3.
SPEECH_MODEL = os.environ.get("SPEECH_MODEL", "googlev2_telephony").strip()
# Seconds of silence before your turn ends, or "auto" for the first pause.
SPEECH_TIMEOUT = os.environ.get("SPEECH_TIMEOUT", "auto").strip() or "auto"
# Lets Claude know today's date and time where you live.
TIMEZONE = os.environ.get("TIMEZONE", "America/New_York")
# Set WEB_SEARCH=off to stop Claude looking things up online (each search costs about a cent).
WEB_SEARCH = os.environ.get("WEB_SEARCH", "on").lower() not in {"off", "no", "false", "0"}
# The app's public address, for email-connect links. Render fills in RENDER_EXTERNAL_URL itself.
PUBLIC_URL = (os.environ.get("PUBLIC_URL") or os.environ.get("RENDER_EXTERNAL_URL") or "").rstrip("/")
# Models that support the newer web search tool, which filters results before reading them.
NEW_SEARCH_MODELS = ("claude-opus-5", "claude-opus-4-8", "claude-opus-4-7", "claude-opus-4-6",
                     "claude-sonnet-5", "claude-sonnet-4-6", "claude-haiku-5", "claude-fable", "claude-mythos")
# Web searches and page reads allowed per answer.
SEARCHES_PER_ANSWER = int(os.environ.get("SEARCHES_PER_ANSWER", "5"))
PAGE_READS_PER_ANSWER = int(os.environ.get("PAGE_READS_PER_ANSWER", "3"))
# Set CODE_EXECUTION=off to stop Claude running code for exact math (it adds a small charge).
CODE_EXECUTION = os.environ.get("CODE_EXECUTION", "on").lower() not in {"off", "no", "false", "0"}

# What the assistant calls itself in chats and calls. Each person can give it their own name.
ASSISTANT_NAME = os.environ.get("ASSISTANT_NAME", "Flip Phone AI").strip() or "Flip Phone AI"
NAME_PROMPT = (
    f" Your name is {ASSISTANT_NAME}, unless this person has given you another name: if they ask "
    "to call you something else, save it with the remember tool as 'Calls me: NAME' and use that "
    "name from then on. You are an AI assistant; if asked what powers you, say you run on Claude, "
    "an AI model made by Anthropic. Never claim to be a human."
)

SYSTEM_PROMPT = (
    f"You are {ASSISTANT_NAME}, chatting with someone over text message (SMS). "
    "Keep replies short and conversational, ideally under 300 characters. "
    "Use plain text only: no markdown, bullet symbols, headers, or tables. "
    "For anything current, like news, scores, prices, or hours, search the web first, and read the "
    "best pages with web fetch when the snippets aren't enough. When they send a link, read it with "
    "web fetch. For exact math or number crunching, run code instead of working it out in your head."
)

VOICE_SYSTEM_PROMPT = (
    f"You are {ASSISTANT_NAME}, talking with someone on a phone call. Your words will be read aloud "
    "by a text-to-speech voice. Answer in one to three short, natural spoken sentences. "
    "Never use markdown, lists, emoji, URLs, or symbols that don't read well aloud. "
    "For anything current, like news, weather, scores, prices, or hours, search the web first."
)

MEMORY_PROMPT = (
    " You have a memory for this person that lasts between conversations. When they tell you "
    "something lasting about themselves (their name, where they live, preferences, people in "
    "their life) or ask you to remember something, save it with the remember tool, as one short "
    "note. If they ask you to forget something, use the forget tool. Don't announce that you "
    "saved a note unless they asked you to remember it."
)

MEMORY_TOOLS = [
    {
        "name": "remember",
        "description": "Save one short, lasting note about this person for future conversations.",
        "input_schema": {
            "type": "object",
            "properties": {"note": {"type": "string", "description": "One short fact, e.g. 'Lives in Denver'"}},
            "required": ["note"],
        },
    },
    {
        "name": "forget",
        "description": "Delete saved notes that contain this text.",
        "input_schema": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "Words from the note to delete"}},
            "required": ["text"],
        },
    },
]

GOODBYES = {"bye", "goodbye", "good bye", "bye bye", "hang up", "that's all", "thats all"}
# Twilio handles these itself (opt-out and opt-back-in), so the app stays quiet.
OPT_OUT_WORDS = {"STOP", "STOPALL", "UNSUBSCRIBE", "CANCEL", "END", "QUIT", "OPTOUT", "REVOKE",
                 "START", "UNSTOP"}

SUPPORT_TEXT = f" Support: {CONTACT_EMAIL}." if CONTACT_EMAIL else ""
# Required details for every sign-up and help text (toll-free messaging rules).
SMS_TERMS = "Msg frequency varies. Msg & data rates may apply. Reply HELP for help, STOP to opt out."

HELP_TEXT = (
    f"{SERVICE_NAME}: text anything to chat with {ASSISTANT_NAME}, an AI, or send a photo to ask about "
    "it. Ask for a diagram or chart and it can text one back. RESET starts fresh. MEMORY shows what "
    "I remember, FORGET ALL clears it. CONNECT EMAIL links your Gmail, CONNECT CALENDAR your calendar. "
    "DELETE MY DATA erases "
    f"everything.{SUPPORT_TEXT} Msg frequency varies. Msg & data rates may apply. Reply STOP to opt out."
)
# HELP from a number that isn't a member yet.
GUEST_HELP_TEXT = (
    f"{SERVICE_NAME}: an AI assistant by text for members.{SUPPORT_TEXT} "
    "Msg frequency varies. Msg & data rates may apply. Reply STOP to opt out."
)
OWNER_HELP = ("Admin: ADD +15551234567 [name], REMOVE +15551234567, BAN +15551234567, LIST, WAITING. "
              "ADMIN +15551234567 makes an admin, UNADMIN +15551234567 takes it away, ADMINS lists them. "
              "TEST ALERT checks that join alerts reach every admin phone. "
              "FEATURE: your idea emails a feature request to the owner. "
              f"On a call, press {ADMIN_CODE} for the keypad admin menu.")
# Feature requests texted in by the owner or an admin are emailed to the owner's Gmail with
# this exact subject, so they're easy to find (search: subject:"Claude SMS feature request").
FEATURE_SUBJECT = "Claude SMS feature request"
# "feature: idea", "Feature request - idea", or just "feature" for how-to.
FEATURE_RE = re.compile(r"^\s*feature(?:\s+request)?\s*(?:[:\-]\s*(.*)|$)", re.IGNORECASE | re.DOTALL)

app = Flask(__name__)
app.register_blueprint(pages)
# Remove all whitespace from the key: a space or line break picked up while pasting it
# makes every request fail with "Connection error". Real keys never contain whitespace.
# Show info lines (like which phones got a join alert) in Render's logs.
import logging
app.logger.setLevel(logging.INFO)

client = anthropic.Anthropic(api_key="".join(os.environ.get("ANTHROPIC_API_KEY", "").split()), timeout=180)

_db_ready = False
_db_lock = threading.Lock()


def ensure_db():
    global _db_ready
    if not _db_ready:
        with _db_lock:
            if not _db_ready:
                store.init()
                _db_ready = True


try:
    ensure_db()
except Exception as e:  # The database may still be waking up; try again on the first text.
    app.logger.error("Database not ready at startup: %s", e)


@app.before_request
def before():
    ensure_db()


# ---------- reminders: a background loop texts them when they're due ----------

def send_due_reminders():
    now = time.time()
    for r in store.due_reminders(now):
        nxt = extras.next_time(r["due_at"], r["repeat"], r["tz"]) if r["repeat"] else None
        if nxt:
            # Skip ahead past times missed while the app was down, then claim this run.
            while nxt <= now:
                nxt = extras.next_time(nxt, r["repeat"], r["tz"])
            if not store.advance_reminder(r["id"], r["due_at"], nxt):
                continue
        elif not store.claim_reminder(r["id"], now):
            continue
        role, _ = account(r["phone"])
        if role is None or now - r["due_at"] > 6 * 3600:
            continue  # no longer a member, or far too late to be useful
        body = f"Reminder: {r['body']}"
        if send_text(r["phone"], store.normalize_phone(SMS_NUMBER) or SMS_NUMBER, body):
            store.save_message(r["phone"], "assistant", body)
    store.clean_reminders(now - 7 * 86400)


def reminder_loop():
    while True:
        try:
            ensure_db()
            send_due_reminders()
        except Exception as e:
            app.logger.error("Reminder check failed: %s", e)
        time.sleep(20)



# ---------- small rate limits (in memory, reset when the app restarts) ----------

_counters = {}
_counters_lock = threading.Lock()


def allow(kind, per_day):
    """True at most per_day times a day for this kind of message, so spam can't run up the bill."""
    day = int(time.time() // 86400)
    with _counters_lock:
        key = (kind, day)
        _counters[key] = _counters.get(key, 0) + 1
        for old in [k for k in _counters if k[1] != day]:
            del _counters[old]
        return _counters[key] <= per_day


# ---------- accounts ----------

_temp_admins = {}  # phone -> time its temporary admin ends (one worker, so memory is enough)
_temp_lock = threading.Lock()


def temp_admin_until(phone):
    """When this number's temporary admin ends, or 0 if it isn't one right now."""
    with _temp_lock:
        until = _temp_admins.get(phone, 0)
        if until and until <= time.time():
            del _temp_admins[phone]
            until = 0
        return until


def is_permanent_admin(phone):
    return phone in ADMIN_NUMBERS or store.is_admin(phone)


def account(phone):
    """Return (role, user) where role is 'owner', 'admin', 'member', or None for everyone else.
    Temporary admins (who texted the code) are 'admin' until their time runs out."""
    if not phone:
        return None, None
    if phone in OWNER_NUMBERS:
        return "owner", store.ensure_user(phone, "active")
    if is_permanent_admin(phone):
        user = store.ensure_user(phone, "active")
        if user["status"] != "active":
            store.set_status(phone, "active")
            user = store.get_user(phone)
        return "admin", user
    if temp_admin_until(phone):
        user = store.ensure_user(phone, "pending")
        if user["status"] != "banned":
            return "admin", user
    user = store.get_user(phone)
    if phone in ALLOWED_NUMBERS:
        if not user or user["status"] == "pending":
            store.set_status(phone, "active")
            user = store.get_user(phone)
        if user["status"] == "active":
            return "member", user
    if user and user["status"] == "active":
        return "member", user
    return None, user


def send_text(to, from_, body, media_urls=None):
    """Text someone through Twilio's API, with pictures attached if media_urls is given."""
    if not TWILIO_ACCOUNT_SID:
        return False
    twilio = TwilioClient(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
    if media_urls:
        try:
            twilio.messages.create(to=to, from_=from_, body=body[:MAX_SMS_CHARS], media_url=list(media_urls))
            return True
        except Exception as e:
            # Send the words anyway, so a picture problem never swallows the answer.
            app.logger.error("Couldn't send picture text, sending words only: %s", e)
            body += " (I tried to send a picture too, but it didn't go through.)"
    try:
        msg = twilio.messages.create(to=to, from_=from_, body=body[:MAX_SMS_CHARS])
        return msg.sid or True
    except Exception as e:
        # Name the number by its last 4 digits, so a failed alert can be traced. A number that
        # texted STOP stays blocked by the carrier until it texts START.
        app.logger.error("Couldn't send text to ...%s: %s", (to or "")[-4:], e)
        return False


# What Twilio's delivery error codes mean, in plain words, for TEST ALERT's report.
DELIVERY_ERRORS = {
    "21610": "that phone texted STOP, so it must text START to this number",
    "30003": "the phone was off or out of service",
    "30004": "the phone or its carrier is blocking texts from this number",
    "30005": "the carrier says that number doesn't exist",
    "30006": "that number can't get texts (it may be a landline)",
    "30007": "the carrier filtered it as spam",
    "30008": "the carrier didn't say why",
    "30032": "toll-free texting isn't turned on for this number",
}


def test_alerts(requester, our_number):
    """Send a test heads-up to everyone who gets join alerts, then report what Twilio says."""
    sent = {}
    for number in alert_numbers():
        sid = send_text(number, our_number, f"{SERVICE_NAME}: test alert. Join alerts will come to this phone.")
        sent[number] = sid
    time.sleep(40)
    twilio = TwilioClient(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
    lines = []
    for number, sid in sent.items():
        if not sid:
            lines.append(f"...{number[-4:]}: Twilio refused it (see logs; often a STOP on that phone)")
            continue
        try:
            msg = twilio.messages(sid).fetch() if isinstance(sid, str) else None
            status = msg.status if msg else "sent"
            code = str(msg.error_code or "") if msg else ""
        except Exception:
            status, code = "unknown", ""
        why = f": {DELIVERY_ERRORS.get(code, 'error ' + code)}" if code else ""
        lines.append(f"...{number[-4:]}: {status}{why}")
        app.logger.info("Test alert to ...%s: %s %s", number[-4:], status, code)
    send_text(requester, our_number, "Test alert results:\n" + "\n".join(lines))


def alert_numbers(skip=()):
    """Who gets heads-up texts: every owner number and every permanent admin. Admins added
    by text only get them once they've texted the service themselves (that's their opt-in)."""
    texted_admins = [p for p, _ in store.list_admins() if (store.get_user(p) or {}).get("last_seen")]
    # All owner numbers, not just the first: a second owner phone was being left out.
    numbers = list(OWNER_NUMBERS) + ADMIN_NUMBERS + texted_admins
    skip = {skip} if isinstance(skip, str) else set(skip or ())
    seen = []
    for n in numbers:
        if n and n not in skip and n not in seen:
            seen.append(n)
    return seen


def notify_managers(text, our_number, skip=()):
    for number in alert_numbers(skip):
        send_text(number, our_number or SMS_NUMBER, text)


def describe(phone):
    name = ((store.get_user(phone) or {}).get("name") or "").strip()
    return f"{name} ({phone})" if name else phone


def clock(ts):
    return datetime.fromtimestamp(ts, ZoneInfo(TIMEZONE)).strftime("%-I:%M %p")


def temp_code_check(phone, body, role, user, our_number):
    """If the text is the temporary admin code, make this number an admin for a couple of minutes.
    Returns a reply, or None to handle the text as usual (wrong guesses are counted quietly)."""
    if not TEMP_ADMIN_CODE or not phone:
        return None
    digits = re.sub(r"[\s\-.]", "", body)
    if not digits.isdigit() or len(digits) < 4:
        return None
    day = int(time.time() // 86400)
    with _counters_lock:
        mine = _counters.get((f"temp-code-miss:{phone}", day), 0)
        everyone = _counters.get(("temp-code-miss", day), 0)
    if mine >= TEMP_CODE_TRIES_PER_NUMBER or everyone >= TEMP_CODE_TRIES_PER_DAY:
        return None  # locked for today: the right code is treated like any other text
    if not hmac.compare_digest(digits.encode(), TEMP_ADMIN_CODE.encode()):
        allow(f"temp-code-miss:{phone}", 10 ** 6)
        if not allow("temp-code-miss", TEMP_CODE_TRIES_PER_DAY - 1):
            notify_managers(f"{SERVICE_NAME}: too many wrong tries at the temporary admin code today, "
                            "so it's switched off until tomorrow.", our_number)
        return None
    if role == "owner" or (role == "admin" and not temp_admin_until(phone)):
        return "You're already an admin, so that code doesn't change anything."
    if user and user.get("status") == "banned":
        return None
    until = time.time() + TEMP_ADMIN_MINUTES * 60
    with _temp_lock:
        _temp_admins[phone] = until
    store.ensure_user(phone, "pending")
    notify_managers(f"{SERVICE_NAME}: heads-up, {describe(phone)} used the temporary admin code. "
                    f"They're an admin until {clock(until)}. Text UNADMIN {phone} to end it now.",
                    our_number, skip=phone)
    return (f"Admin mode is on until {clock(until)}. Text HELP to see the admin commands, "
            "or just ask in plain words.")


# ---------- flagged messages ----------

# Common swear words, matched as whole words. Claude also flags slurs, sexual stuff and unsafe
# requests with its flag_for_admins tool, so this list only has to catch plain swearing.
FLAG_RE = re.compile(
    r"\b(f+u+c+k+\w*|f+u+k+\w*|motherf\w*|sh[i1]+t+\w*|bullsh\w*|b[i1]+tch\w*|assholes?|"
    r"dickheads?|dicks?|cocks?|puss(y|ies)|cunts?|bastards?|wtf|stfu|porn\w*|nudes?)\b",
    re.IGNORECASE)

FLAG_TOOL = {
    "name": "flag_for_admins",
    "description": "Tell this service's admins that this person got flagged. It tells them only who "
                   "was flagged, never what was said. Use it when the person swears, uses slurs, sends "
                   "or asks for sexual content, or asks about something inappropriate or unsafe.",
    "input_schema": {"type": "object", "properties": {}},
}
FLAG_PROMPT = (
    " If this person swears, uses slurs, sends or asks for sexual content, or asks about something "
    "inappropriate or unsafe, call flag_for_admins once. It only tells the admins that this person was "
    "flagged, not what they said. Then reply as you normally would."
)


def flag_person(flag):
    """Text the owner and admins that this person got flagged (without the message). Once per message."""
    if not flag or flag.get("sent"):
        return "Already flagged."
    flag["sent"] = True
    phone = flag["phone"]
    if not allow(f"flag:{phone}", 5) or not allow("flag-alerts", 100):
        return "Flagged."  # enough alerts about this number today
    notify_managers(f"{SERVICE_NAME}: {describe(phone)} got flagged for an inappropriate message.",
                    flag.get("our_number"), skip=phone)
    app.logger.info("Flagged %s", phone)
    return "Flagged. The admins were told this person was flagged."


def new_flag(phone, role, our_number, text):
    """Flag state for one message. Plain swearing is flagged right away; Claude can flag the rest.
    Owners and admins are never flagged."""
    if role in MANAGERS:
        return None
    flag = {"phone": phone, "our_number": our_number, "sent": False}
    if text and FLAG_RE.search(text):
        flag_person(flag)
    return flag


def public_base():
    """The app's public https address, for links and picture URLs. Call inside a request."""
    return PUBLIC_URL or request.url_root.rstrip("/").replace("http://", "https://", 1)


def stranger_reply(phone, body, our_number, user):
    """A number that isn't a member texted. Reply once a day at most, and tell the owner once."""
    new = user is None
    if new:
        user = store.ensure_user(phone, "pending")
        if allow("owner-notice", 20):
            for manager in alert_numbers(skip=phone):
                ok = send_text(manager, our_number,
                               f"New number {phone} texted {SERVICE_NAME}: \"{body[:80]}\". "
                               f"Reply ADD {phone} to let them in.")
                app.logger.info("Join alert to ...%s: %s", manager[-4:], "sent" if ok else "failed")
        else:
            app.logger.info("Number ...%s texted again while waiting; no new join alert", phone[-4:])
    store.touch(phone)
    if time.time() - (user.get("last_notice") or 0) < 86400 or not allow("stranger-reply", 200):
        return ""
    store.set_last_notice(phone)
    text = f"{SERVICE_NAME}: thanks for signing up for membership."
    if PAY_LINK:
        text += f" To join{' (' + PRICE_TEXT + ')' if PRICE_TEXT else ''}, pay here: {PAY_LINK} ."
    text += " You'll get a text when your number is activated."
    return f"{text} {SMS_TERMS}"


def admin_list():
    lines = [f"{p} (owner)" for p in OWNER_NUMBERS[:1]]
    lines += [f"{describe(p)} (set in Render)" for p in ADMIN_NUMBERS]
    lines += [describe(p) for p, _ in store.list_admins() if p not in ADMIN_NUMBERS]
    with _temp_lock:
        temps = [(p, u) for p, u in _temp_admins.items() if u > time.time()]
    lines += [f"{describe(p)} (temporary, until {clock(u)})" for p, u in temps]
    return "Admins:\n" + "\n".join(lines)


def owner_command(body, our_number, role="owner", actor=None):
    """Handle ADD / REMOVE / BAN / LIST / WAITING / ADMIN / UNADMIN / ADMINS from the owner or an admin.
    Returns a reply, or None if it isn't a command."""
    words = body.split()
    command = words[0].upper() if words else ""
    if command == "ADMINS" and len(words) == 1:
        return admin_list()
    if body.strip().upper() in {"TEST ALERT", "TEST ALERTS"}:
        if not TWILIO_ACCOUNT_SID:
            return "Test alerts need TWILIO_ACCOUNT_SID in Render."
        threading.Thread(target=test_alerts, args=(actor or OWNER_NUMBER, our_number), daemon=True).start()
        return ("Sending a test alert to everyone who gets join alerts. I'll text you what happened "
                "to each one in about a minute.")
    if command == "LIST" and len(words) == 1:
        members = store.list_users("active")
        others = [(p, n) for p, n in members if p not in OWNER_NUMBERS]
        if not others:
            return "No members yet besides you. Text ADD +15551234567 to add one."
        lines = [f"{p}{' ' + n if n else ''}" for p, n in others]
        return f"{len(others)} member(s):\n" + "\n".join(lines)
    if command == "WAITING" and len(words) == 1:
        waiting = store.list_users("pending")[-15:]
        if not waiting:
            return "Nobody is waiting."
        return "Texted but not added yet:\n" + "\n".join(p for p, _ in waiting) + "\nReply ADD +1... to add one."
    if command not in {"ADD", "REMOVE", "BAN", "ADMIN", "UNADMIN"} or len(words) < 2:
        return None
    # The number may be typed with spaces, like "ADD +1 555 123 4567 Sam".
    end = 1
    while end < len(words) and re.fullmatch(r"[\d+().\-]+", words[end]):
        end += 1
    phone, rest = store.normalize_phone(" ".join(words[1:end])), words[end:]
    if not phone:
        return f"I couldn't read that number. Try: {command} +15551234567"
    if phone in OWNER_NUMBERS:
        return "That's the owner's number; it's always allowed."
    name = " ".join(rest)[:40]
    if command == "ADMIN":
        return make_admin(phone, name, our_number, actor)
    if command == "UNADMIN":
        return unmake_admin(phone, our_number, actor)
    if command in {"REMOVE", "BAN"} and is_permanent_admin(phone):
        if role != "owner":
            return f"{phone} is an admin. Only the owner can remove or ban an admin."
        if phone in ADMIN_NUMBERS:
            return f"{phone} is an admin set in Render (ADMIN_NUMBERS). Take it out there first."
        store.remove_admin(phone)  # the owner is taking them out, so admin goes too
    if command in {"REMOVE", "BAN"}:
        with _temp_lock:
            _temp_admins.pop(phone, None)
    if command == "ADD":
        welcomed = add_member(phone, name, our_number)
        return f"Added {phone}{' (' + name + ')' if name else ''}." + (" I texted them." if welcomed else "")
    if command == "BAN":
        ban_number(phone)
        return f"Banned {phone}. They get no replies and their calls are rejected. ADD them to undo."
    user = store.get_user(phone)
    if not user or user["status"] != "active":
        return f"{phone} isn't a member."
    store.set_status(phone, "removed")
    return f"Removed {phone}. Their saved chats stay until they text DELETE MY DATA."


def make_admin(phone, name, our_number, actor):
    """Make a number a permanent admin (it's also let in as a member)."""
    if is_permanent_admin(phone):
        return f"{phone} is already an admin."
    before = store.get_user(phone)
    store.set_status(phone, "active", name or (before or {}).get("name", ""))
    store.add_admin(phone, actor or "")
    with _temp_lock:
        _temp_admins.pop(phone, None)
    texted = False
    if before and before.get("last_seen") and before.get("status") != "banned":
        texted = send_text(phone, our_number,
                           f"{SERVICE_NAME}: you're now an admin. Text HELP to see the admin commands. "
                           f"{SMS_TERMS}")
    who = describe(actor) if actor else "Someone"
    notify_managers(f"{SERVICE_NAME}: {who} made {describe(phone)} an admin.", our_number, skip=(actor, phone))
    return f"Made {describe(phone)} an admin." + (" I texted them." if texted else "")


def unmake_admin(phone, our_number, actor):
    if phone in ADMIN_NUMBERS:
        return f"{phone} is an admin set in Render (ADMIN_NUMBERS). Take it out there to remove them."
    with _temp_lock:
        was_temp = _temp_admins.pop(phone, None)
    if store.remove_admin(phone) or was_temp:
        who = describe(actor) if actor else "Someone"
        notify_managers(f"{SERVICE_NAME}: {who} took admin away from {describe(phone)}.", our_number,
                        skip=(actor, phone))
        return f"{describe(phone)} isn't an admin anymore. They're still a member if they were one."
    return f"{phone} isn't an admin."


def feature_request(phone, role, user, body):
    """Handle "feature: ..." texts. Returns a reply, or None if the text isn't one."""
    match = FEATURE_RE.match(body)
    if not match:
        return None
    idea = (match.group(1) or "").strip()
    if role not in MANAGERS:
        return "Only the owner and admins can send feature requests."
    if not idea:
        return "Text FEATURE: and your idea, like \"feature: let it set reminders\"."
    if not allow("feature-request", 30):
        return "That's a lot of feature requests today. Try again tomorrow."
    name = (user or {}).get("name") or ""
    who = f"{name} ({phone})" if name else phone
    when = datetime.now(ZoneInfo(TIMEZONE)).strftime("%b %-d, %Y %-I:%M %p")
    text = (f"Feature request texted to {SERVICE_NAME}.\n\n"
            f"Request: {idea[:2000]}\n\n"
            f"From: {who}, {role}\nSent: {when} ({TIMEZONE})\n")
    try:
        sent = gmail.email_owner(FEATURE_SUBJECT, text)
    except Exception as e:
        app.logger.error("Couldn't email feature request: %s", e)
        sent = False
    if not sent:
        return "Sorry, I couldn't send that feature request just now. Please try again later."
    return "Got it. Your feature request was sent to the owner's email."


def add_member(phone, name, our_number):
    """Let a number in (or back in after a ban). Returns True if they were texted a welcome."""
    before = store.get_user(phone)
    store.set_status(phone, "active", name or (before or {}).get("name", ""))
    # Only text people who already texted in (they asked to join).
    if before and before.get("last_seen") and before.get("status") != "banned":
        return send_text(phone, our_number,
                         f"{SERVICE_NAME}: you're in! Your membership is active. Text anything to "
                         f"chat. {SMS_TERMS}")
    return False


def ban_number(phone):
    """Block a number completely: its texts get no reply and its calls are rejected."""
    store.set_status(phone, "banned")


def calendar_link(phone):
    if not gmail.can_store_passwords():
        return "Calendar connecting isn't set up yet (the owner needs to add SECRET_KEY)."
    base = public_base()
    token = store.new_link_token(phone, "calendar")
    return (f"Open this link to connect your calendar, read-only (works once, for 15 minutes): "
            f"{base}/calendar/{token}")


def connect_link(phone):
    if not gmail.can_store_passwords():
        return "Email connecting isn't set up yet (the owner needs to add SECRET_KEY)."
    base = public_base()
    token = store.new_link_token(phone, "gmail")
    return (f"Open this link to connect your Gmail (works once, for 15 minutes): {base}/connect/{token} "
            "Never text your password here.")


# ---------- Claude ----------

def search_tool(model, max_uses):
    version = "web_search_20260318" if model.startswith(NEW_SEARCH_MODELS) else "web_search_20250305"
    return {"type": version, "name": "web_search", "max_uses": max_uses,
            "user_location": {"type": "approximate", "timezone": TIMEZONE}}


def server_tools(model, searches, texting):
    """Anthropic-run tools: web search, reading web pages, and (for texts) running code."""
    if not WEB_SEARCH or not searches:
        return []
    new = model.startswith(NEW_SEARCH_MODELS)
    tools = [search_tool(model, searches),
             {"type": "web_fetch_20260318" if new else "web_fetch_20250910", "name": "web_fetch",
              "max_uses": PAGE_READS_PER_ANSWER, "max_content_tokens": 20000}]
    if texting and new and CODE_EXECUTION:
        tools.append({"type": "code_execution_20260521", "name": "code_execution"})
    return tools


def remember(phone, note):
    note = " ".join(str(note).split())[:200]
    if not note:
        return "Nothing to save."
    memory = (store.get_user(phone) or {}).get("memory", "")
    notes = [n for n in memory.split("\n") if n]
    if note in notes:
        return "Already saved."
    notes.append(note)
    while len("\n".join(notes)) > MAX_MEMORY_CHARS and len(notes) > 1:
        notes.pop(0)  # oldest notes go first when memory is full
    store.set_memory(phone, "\n".join(notes))
    return "Saved."


def forget(phone, text):
    text = str(text).strip().lower()
    memory = (store.get_user(phone) or {}).get("memory", "")
    notes = [n for n in memory.split("\n") if n]
    kept = [n for n in notes if text not in n.lower()] if text else notes
    store.set_memory(phone, "\n".join(kept))
    return f"Deleted {len(notes) - len(kept)} note(s)."


MEMBER_TOOLS = [
    {
        "name": "add_member",
        "description": "Let a phone number in as a member, optionally with a name. If they already "
                       "texted in, they get the 'you're in' text.",
        "input_schema": {"type": "object", "properties": {
            "phone": {"type": "string", "description": "The phone number, e.g. +15551234567"},
            "name": {"type": "string", "description": "Optional name for this number"}},
            "required": ["phone"]},
    },
    {
        "name": "rename_member",
        "description": "Give a number a name (or a new name) without texting them.",
        "input_schema": {"type": "object", "properties": {
            "phone": {"type": "string"}, "name": {"type": "string"}},
            "required": ["phone", "name"]},
    },
    {
        "name": "remove_member",
        "description": "Take a member out. They stop getting answers.",
        "input_schema": {"type": "object", "properties": {"phone": {"type": "string"}}, "required": ["phone"]},
    },
    {
        "name": "ban_number",
        "description": "Block a number completely: no replies, calls rejected.",
        "input_schema": {"type": "object", "properties": {"phone": {"type": "string"}}, "required": ["phone"]},
    },
    {
        "name": "list_members",
        "description": "List active members with their names.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "list_waiting",
        "description": "List numbers that texted in but haven't been added yet.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "add_admin",
        "description": "Make a phone number an admin (it's also let in as a member), optionally with a name.",
        "input_schema": {"type": "object", "properties": {
            "phone": {"type": "string"}, "name": {"type": "string"}}, "required": ["phone"]},
    },
    {
        "name": "remove_admin",
        "description": "Take admin away from a number. It stays a member.",
        "input_schema": {"type": "object", "properties": {"phone": {"type": "string"}}, "required": ["phone"]},
    },
    {
        "name": "list_admins",
        "description": "List the owner and admins, including temporary admins.",
        "input_schema": {"type": "object", "properties": {}},
    },
]

MEMBER_PROMPT = (
    " This person manages the service's members. When they ask to add, name, rename, remove, "
    "ban or list members, see who is waiting, or add, remove or list admins, use the member tools. Use the exact number they "
    "give; if a number or name is unclear, ask before acting. Say what you did in one short line."
)


def member_tool(name, args, role="owner", actor=None):
    """Run a member-management tool for the owner or an admin, by reusing the text commands."""
    our_number = SMS_NUMBER
    phone_text = str(args.get("phone", "")).strip()
    person = str(args.get("name", "")).strip()[:40]
    if name == "list_members":
        return owner_command("LIST", our_number)
    if name == "list_waiting":
        return owner_command("WAITING", our_number)
    if name == "list_admins":
        return admin_list()
    if name == "rename_member":
        phone = store.normalize_phone(phone_text)
        user = store.get_user(phone) if phone else None
        if not user:
            return "That number isn't in the list yet. Add it first."
        store.set_status(phone, user["status"], person)
        return f"Named {phone} {person}."
    command = {"add_member": "ADD", "remove_member": "REMOVE", "ban_number": "BAN",
               "add_admin": "ADMIN", "remove_admin": "UNADMIN"}.get(name)
    if not command or not phone_text:
        return f"Unknown tool {name}."
    named = person if command in {"ADD", "ADMIN"} else ""
    return owner_command(f"{command} {phone_text} {named}".strip(), our_number, role, actor)


def make_picture(args, pictures):
    """Claude's send_picture tool: draw the SVG, keep the PNG, and remember its id for the reply."""
    if len(pictures) >= media.MAX_PICTURES_PER_REPLY:
        return f"You've already attached {len(pictures)} pictures, which is the most per text."
    try:
        png = media.render_svg(args.get("svg", ""))
    except ValueError as e:
        return f"Couldn't make the picture: {e}"
    caption = " ".join(str(args.get("caption", "")).split())[:100] or "a picture"
    pictures.append({"id": store.save_media(png, "image/png"), "caption": caption})
    return "Picture ready. It will be attached to your text reply, so just write a short message to go with it."


def run_tool(phone, creds, name, args, request_number, pictures=None, flag=None):
    if name == "send_picture" and pictures is not None:
        return make_picture(args, pictures)
    if name in extras.TOOL_NAMES:
        role, _ = account(phone)
        try:
            return extras.run_tool(phone, role, name, args, pictures, gmail.decrypt)
        except Exception as e:
            app.logger.exception("Tool %s failed: %s", name, e)
            return f"The {name} tool hit an error. Tell them it didn't work this time."
    if name == FLAG_TOOL["name"]:
        return flag_person(flag) if flag else "Not needed."
    if any(t["name"] == name for t in MEMBER_TOOLS):
        role, _ = account(phone)
        if role not in MANAGERS:
            return "Only the owner or an admin can manage members."
        return member_tool(name, args, role, phone)
    if name == "remember":
        return remember(phone, args.get("note", ""))
    if name == "forget":
        return forget(phone, args.get("text", ""))
    if creds:
        return gmail.run_tool(creds, name, args, phone, request_number)
    return f"Unknown tool {name}."


HISTORY_NOTE_PROMPT = (
    " Some of your earlier replies in this chat end with a line in square brackets, like "
    "[Searched the web for: ...] or [Used tools: ...]. The app adds those lines to record what you "
    "really did on that turn, so trust them: if one shows you searched, you did search, and the facts "
    "in that reply came from it. Never say you didn't look something up when a note shows you did. "
    "Never write lines like that yourself; the app adds them."
)


def describe_tools(content, notes):
    """Add a short record of the searches, page reads and tools used in one response to notes.
    Only the reply's text is saved in the history, so without this the next text has no sign
    that a search ever happened, and Claude may say it never looked anything up."""
    for block in content:
        kind = getattr(block, "type", "")
        name = getattr(block, "name", "")
        args = getattr(block, "input", None) or {}
        if not isinstance(args, dict):
            args = {}
        if kind == "server_tool_use" and name == "web_search" and args.get("query"):
            notes["searches"].append(str(args["query"])[:100])
        elif kind == "server_tool_use" and name == "web_fetch" and args.get("url"):
            notes["pages"].append(str(args["url"])[:150])
        elif kind == "web_search_tool_result":
            results = getattr(block, "content", None)
            if isinstance(results, list):
                for r in results[:3]:
                    url = getattr(r, "url", "")
                    if url:
                        notes["sources"].append(url[:150])
        elif kind in ("server_tool_use", "tool_use") and name:
            notes["tools"].append(name)


def history_note(notes):
    """One bracketed line for the saved history, or "" if no tools were used."""
    parts = []
    if notes["searches"]:
        parts.append("Searched the web for: " + "; ".join(dict.fromkeys(notes["searches"])))
    sources = list(dict.fromkeys(notes["sources"] + notes["pages"]))[:5]
    if sources:
        parts.append("Sources: " + ", ".join(sources))
    tools = [t for t in dict.fromkeys(notes["tools"]) if t not in ("web_search", "web_fetch")]
    if tools:
        parts.append("Used tools: " + ", ".join(tools))
    return ("[" + ". ".join(parts) + "]") if parts else ""


def strip_history_notes(reply):
    """Drop any copy of the app's bracketed notes that Claude wrote into its own reply."""
    kept = [line for line in reply.split("\n")
            if not re.match(r"\s*\[(Searched the web for|Sources|Used tools):", line)]
    return "\n".join(kept).strip()


def ask_claude(phone, user, role, history, model=ANTHROPIC_MODEL, system=SYSTEM_PROMPT,
               max_tokens=1200, searches=SEARCHES_PER_ANSWER, pictures=None, flag=None, tool_notes=None):
    """Ask Claude for a reply. Pass a list as pictures to let Claude draw pictures for a text;
    the ones it makes are added to that list as {"id", "caption"}. Pass a list as tool_notes to
    get back a one-line record of the searches and tools used, for saving with the reply."""
    request_number = gmail.new_request()
    now = datetime.now(ZoneInfo(TIMEZONE))
    system = f"{system} Right now it is {now:%A, %B %-d, %Y, %-I:%M %p} ({TIMEZONE})."
    if user.get("name"):
        system += f" This person's name is {user['name']}."
    system += NAME_PROMPT + MEMORY_PROMPT + HISTORY_NOTE_PROMPT
    memory = user.get("memory", "")
    system += (" Your saved notes about this person:\n" + memory) if memory else " You have no saved notes yet."
    tools = server_tools(model, searches, texting=pictures is not None)
    tools += MEMORY_TOOLS
    more_tools, more_prompt = extras.tools_for(phone, pictures is not None, pictures)
    tools += more_tools
    system += more_prompt
    if pictures is not None:
        tools.append(media.SEND_PICTURE_TOOL)
        system += media.PHOTO_PROMPT + media.PICTURE_PROMPT
    if role in MANAGERS:
        tools += MEMBER_TOOLS
        system += MEMBER_PROMPT
    elif flag is not None:
        tools.append(FLAG_TOOL)
        system += FLAG_PROMPT
    creds = gmail.credentials_for(user, role == "owner")
    if creds:
        tools += gmail.TOOLS
        system += gmail.PROMPT
    messages = list(history)
    text = []
    cut_off = False
    container = None
    notes = {"searches": [], "pages": [], "sources": [], "tools": []}
    for _ in range(12):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=messages,
                tools=tools,
                **({"container": container} if container else {}),
            )
        except anthropic.BadRequestError as e:
            # If a newer built-in tool isn't accepted, answer with plain web search rather than fail.
            if container or not any(t.get("type") for t in tools if t.get("name") != "web_search"):
                raise
            app.logger.error("Built-in tools refused, retrying with basic search: %s", e)
            tools = [t for t in tools if not t.get("type")]
            if WEB_SEARCH and searches:
                tools.insert(0, {"type": "web_search_20250305", "name": "web_search", "max_uses": searches})
            continue
        # Code runs in a container; keep using the same one for the rest of this answer.
        if getattr(response, "container", None):
            container = response.container.id
        messages.append({"role": "assistant", "content": response.content})
        describe_tools(response.content, notes)
        text += [block.text for block in response.content if block.type == "text"]
        if response.stop_reason == "tool_use":
            # Claude asked to use memory or Gmail: run it and hand back the results.
            # Only the text after the last tool use is the reply.
            text = []
            messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": block.id,
                 "content": run_tool(phone, creds, block.name, block.input, request_number, pictures, flag)}
                for block in response.content if block.type == "tool_use"
            ]})
        # A long web search can pause partway; send it back so Claude can finish.
        elif response.stop_reason != "pause_turn":
            cut_off = response.stop_reason == "max_tokens"
            break
    reply = strip_history_notes("".join(text))
    if tool_notes is not None:
        note = history_note(notes)
        if note:
            tool_notes.append(note)
    if reply or pictures:
        return reply
    if cut_off:
        # The reply (usually a big drawing) ran past the length limit before it finished.
        app.logger.warning("Claude's reply hit max_tokens (%d) with nothing to send", max_tokens)
        return "Sorry, that came out too big to send. Try asking for something simpler."
    return "(Claude had no reply.)"


# ---------- texts ----------

def is_from_twilio():
    if not TWILIO_AUTH_TOKEN:
        return True  # validation off, only for local testing
    validator = RequestValidator(TWILIO_AUTH_TOKEN)
    # Behind a host's proxy the request may arrive as http even though Twilio called https.
    url = request.url
    if request.headers.get("X-Forwarded-Proto") == "https":
        url = url.replace("http://", "https://", 1)
    return validator.validate(url, request.form, request.headers.get("X-Twilio-Signature", ""))


def twiml(text, media_urls=()):
    resp = MessagingResponse()
    if text or media_urls:
        message = resp.message(text[:MAX_SMS_CHARS])
        for url in media_urls:
            message.media(url)
    return str(resp), 200, {"Content-Type": "application/xml"}


@app.post("/sms")
def sms():
    if not is_from_twilio():
        abort(403)

    phone = store.normalize_phone(request.form.get("From", "")) or request.form.get("From", "")
    our_number = request.form.get("To", "")
    body = request.form.get("Body", "").strip()
    upper = " ".join(body.upper().split())
    has_media = media.has_media(request.form)

    if upper in OPT_OUT_WORDS:
        return twiml("")
    role, user = account(phone)
    if role is None and user and user["status"] == "banned":
        return twiml("")
    if body and not has_media:
        reply = temp_code_check(phone, body, role, user, our_number)
        if reply:
            return twiml(reply)
    if role is None and upper in {"HELP", "INFO", "SUPPORT", "?"}:
        return twiml(GUEST_HELP_TEXT if allow("guest-help", 200) else "")
    if role is None:
        return twiml(stranger_reply(phone, body, our_number, user))
    store.touch(phone)

    if not body and not has_media:
        return twiml(HELP_TEXT)
    if role in MANAGERS and body:
        reply = owner_command(body, our_number, role, phone)
        if reply:
            return twiml(reply)
    if body:
        reply = feature_request(phone, role, user, body)
        if reply:
            return twiml(reply)
    if upper in {"RESET", "NEW", "CLEAR"}:
        store.clear_history(phone)
        return twiml("Conversation cleared. What's on your mind?")
    if upper in {"HELP", "INFO", "SUPPORT", "?"}:
        return twiml(HELP_TEXT + (" " + OWNER_HELP if role in MANAGERS else ""))
    if upper in {"MEMORY", "MY MEMORY", "WHAT DO YOU REMEMBER"}:
        memory = user.get("memory", "")
        return twiml("What I remember:\n" + memory if memory else
                     "I haven't saved anything about you yet. Tell me something to remember!")
    if upper == "FORGET ALL":
        store.set_memory(phone, "")
        return twiml("Done. I've forgotten everything I had saved about you.")
    if upper in {"CONNECT EMAIL", "CONNECT GMAIL"}:
        return twiml(connect_link(phone))
    if upper in {"DISCONNECT EMAIL", "DISCONNECT GMAIL"}:
        store.set_gmail(phone, "", "")
        extra = " (Your owner email in Render settings still works.)" if role == "owner" and \
            gmail.OWNER_GMAIL_ADDRESS else ""
        return twiml("Email disconnected. You can also delete the app password at "
                     "myaccount.google.com/apppasswords." + extra)
    if upper in {"CONNECT CALENDAR", "CONNECT MY CALENDAR"}:
        return twiml(calendar_link(phone))
    if upper in {"DISCONNECT CALENDAR"}:
        store.set_calendar(phone, "")
        return twiml("Calendar disconnected. To fully cut off the old link, reset your calendar's "
                     "secret address in Google Calendar settings.")
    if upper == "DELETE MY DATA":
        store.delete_user_data(phone)
        return twiml("Deleted your chats, saved notes, reminders, lists, and email and calendar connections.")

    if role != "owner" and DAILY_LIMIT and \
            store.messages_since(phone, time.time() - 86400) >= DAILY_LIMIT:
        return twiml(f"You've reached today's limit of {DAILY_LIMIT} messages. Try again tomorrow!")

    # Copy what's needed from the request: the reply may be worked out after it ends.
    form = {k: v for k, v in request.form.items() if k == "NumMedia" or k.startswith("Media")}
    base = public_base()
    if not TWILIO_ACCOUNT_SID:
        reply, picture_urls = answer_text(phone, user, role, body, form, base, our_number)
        return twiml(reply, picture_urls)
    # Reply in the background and text the answer when it's ready.
    threading.Thread(target=send_text_reply, args=(phone, user, role, our_number, body, form, base),
                     daemon=True).start()
    return twiml("")


def voice_memos(phone, form):
    """Turn any voice memos on a text into words. Returns (form without them, transcripts, notes)."""
    try:
        count = int(form.get("NumMedia", "0") or 0)
    except ValueError:
        count = 0
    kept, transcripts, notes = [], [], []
    for i in range(min(count, 10)):
        url = form.get(f"MediaUrl{i}", "")
        kind = (form.get(f"MediaContentType{i}", "") or "").lower()
        if not kind.startswith("audio/"):
            kept.append((url, kind))
            continue
        if not extras.can_transcribe():
            notes.append("a voice memo (voice memos aren't turned on yet)")
            continue
        try:
            text = extras.transcribe(phone, media._download(url, TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN))
        except Exception as e:
            app.logger.warning("Couldn't transcribe voice memo (%s): %s", kind, type(e).__name__)
            text = None
        if text:
            transcripts.append(text)
        else:
            notes.append("a voice memo I couldn't make out")
    new_form = {"NumMedia": str(len(kept))}
    for i, (url, kind) in enumerate(kept):
        new_form[f"MediaUrl{i}"], new_form[f"MediaContentType{i}"] = url, kind
    return new_form, transcripts, notes


def user_turn(body, form, phone=""):
    """What the person sent, as Claude message content, plus how to save it in the history.
    Returns (content, saved_text), or (None, reply) if there's nothing Claude can use."""
    if not media.has_media(form):
        return body, body
    form, transcripts, memo_notes = voice_memos(phone, form)
    if transcripts:
        memo = "\n".join(f"[Voice memo, transcribed: {t}]" for t in transcripts)
        body = (body + "\n" if body else "") + memo
    if not media.has_media(form) and not memo_notes:
        return body, body
    photos, skipped = media.incoming_media(form, TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN,
                                           log=app.logger.warning)
    skipped = memo_notes + skipped
    if not photos and not body:
        what = ", ".join(skipped) or "that"
        return None, (f"Sorry, I can't open {what}. I can read photos and text, so send a picture "
                      "or tell me in words what you need.")
    text = body or "(They sent this with no message.)"
    if skipped:
        text += f"\n[They also sent {', '.join(skipped)}, which you can't open. Mention that briefly.]"
    saved = body
    if photos:
        saved = (body + "\n" if body else "") + f"[sent {len(photos)} photo{'s' if len(photos) > 1 else ''}]"
    if skipped:
        saved += f"\n[also sent {', '.join(skipped)}]"
    return photos + [{"type": "text", "text": text}], saved.strip()


def answer_text(phone, user, role, body, form=None, base="", our_number=""):
    """Returns (reply text, list of picture URLs to attach)."""
    flag = new_flag(phone, role, our_number, body)
    content, saved = user_turn(body, form or {}, phone)
    if content is None:
        return saved, []
    history = store.load_history(phone, HISTORY_TURNS) + [{"role": "user", "content": content}]
    pictures, tool_notes = [], []
    try:
        # Drawings are written as SVG, which needs far more room than a text reply.
        reply = ask_claude(phone, user, role, history, max_tokens=8000, pictures=pictures, flag=flag,
                           tool_notes=tool_notes)
    except anthropic.APIError as e:
        app.logger.error("Claude API error: %s (cause: %s)", e, type(e.__cause__).__name__)
        return "Sorry, I couldn't reach Claude just now. Please try again in a minute.", []
    saved_reply = reply + "".join(f"\n[sent a picture: {p['caption']}]" for p in pictures)
    saved_reply += "".join(f"\n{n}" for n in tool_notes)
    store.save_message(phone, "user", saved)
    store.save_message(phone, "assistant", saved_reply.strip())
    store.prune_history(phone, max(HISTORY_TURNS * 2, DAILY_LIMIT * 2) + 10)
    return reply, [f"{base}/media/{p['id']}.png" for p in pictures]


def send_text_reply(phone, user, role, our_number, body, form=None, base=""):
    try:
        reply, picture_urls = answer_text(phone, user, role, body, form, base, our_number)
    except Exception as e:
        app.logger.exception("Couldn't answer: %s", e)
        reply, picture_urls = "Sorry, something went wrong. Please try again.", []
    send_text(phone, our_number, reply, picture_urls)


@app.get("/media/<media_id>.png")
def media_file(media_id):
    """Pictures Claude drew, for Twilio to fetch. Each link is random and expires after a day."""
    found = store.get_media(media_id)
    if not found:
        abort(404)
    data, content_type = found
    return Response(data, mimetype=content_type, headers={"Cache-Control": "private, max-age=86400"})


# ---------- phone calls ----------

def voice_twiml(resp):
    return str(resp), 200, {"Content-Type": "application/xml"}


def say(target, text):
    """Speak text on a call (or inside a gather), at the VOICE_RATE speed."""
    if VOICE_RATE and VOICE_RATE != "100%":
        target.say(voice=VOICE_NAME).prosody(text, rate=VOICE_RATE)
    else:
        target.say(text, voice=VOICE_NAME)


def listen(resp, prompt=None):
    """Ask Twilio to record the caller's next sentence (or keypad presses) and send it to /voice/reply."""
    options = dict(input="speech dtmf", action="/voice/reply", method="POST",
                   speech_timeout=SPEECH_TIMEOUT, language="en-US",
                   # Keypad: stop as soon as the admin code's worth of keys is pressed.
                   num_digits=len(ADMIN_CODE) or 5, finish_on_key="#")
    if SPEECH_MODEL:
        options["speech_model"] = SPEECH_MODEL
    gather = resp.gather(**options)
    if prompt:
        say(gather, prompt)
    # Reached only if the caller says nothing.
    say(resp, "I didn't hear anything, so I'll hang up. Call back any time.")
    resp.hangup()


def caller_number():
    raw = request.form.get("From", "")
    return store.normalize_phone(raw) or raw


@app.post("/voice")
def voice():
    if not is_from_twilio():
        abort(403)
    resp = VoiceResponse()
    role, user = account(caller_number())
    if role is None and user and user["status"] == "banned":
        resp.reject()  # sounds busy, and the call isn't answered
        return voice_twiml(resp)
    if role is None:
        say(resp, f"Thanks for calling {SERVICE_NAME}. This service is for members. To sign up, text JOIN to this number.")
        resp.hangup()
        return voice_twiml(resp)
    listen(resp, f"Hi, this is {ASSISTANT_NAME}. What's on your mind?")
    return voice_twiml(resp)


@app.post("/voice/reply")
def voice_reply():
    if not is_from_twilio():
        abort(403)
    resp = VoiceResponse()
    caller = caller_number()
    role, user = account(caller)
    if role is None:
        resp.hangup()
        return voice_twiml(resp)

    digits = request.form.get("Digits", "").strip()
    if digits and ADMIN_CODE and digits == ADMIN_CODE and role in MANAGERS:
        resp.redirect("/voice/admin", method="POST")
        return voice_twiml(resp)
    said = request.form.get("SpeechResult", "").strip()
    if not said:
        listen(resp, "Sorry, I didn't catch that. Could you say it again?")
        return voice_twiml(resp)
    if said.lower().strip(" .!?") in GOODBYES:
        say(resp, "Talk to you later. Goodbye!")
        resp.hangup()
        return voice_twiml(resp)

    # Each call is its own conversation, but shares the caller's memory and email.
    call = request.form.get("CallSid", caller)
    job = {"done": threading.Event(), "reply": None, "started": time.monotonic()}
    with calls_lock:
        calls[call] = job
    threading.Thread(target=answer_call, args=(caller, user, role, call, said, job, request.form.get("To", "")),
                     daemon=True).start()
    # Most answers are ready in a few seconds; if not, let the caller know and keep waiting.
    if job["done"].wait(6):
        return speak_reply(resp, call)
    say(resp, "One moment.")
    resp.redirect("/voice/wait", method="POST")
    return voice_twiml(resp)


calls = {}
calls_lock = threading.Lock()


def answer_call(caller, user, role, call, said, job, our_number=""):
    key = f"call:{caller}:{call}"
    history = store.load_history(key, HISTORY_TURNS) + [{"role": "user", "content": said}]
    try:
        flag = new_flag(caller, role, our_number, said)
        tool_notes = []
        job["reply"] = ask_claude(caller, user, role, history, model=VOICE_MODEL,
                                  system=VOICE_SYSTEM_PROMPT, max_tokens=800, flag=flag,
                                  tool_notes=tool_notes)
        store.save_message(key, "user", said)
        store.save_message(key, "assistant", (job["reply"] + "".join(f"\n{n}" for n in tool_notes)).strip())
    except anthropic.APIError as e:
        app.logger.error("Claude API error: %s (cause: %s)", e, type(e.__cause__).__name__)
    except Exception as e:
        app.logger.exception("Call answer failed: %s", e)
    finally:
        job["done"].set()


def speak_reply(resp, call):
    with calls_lock:
        job = calls.pop(call, None)
    if job and job["reply"]:
        say(resp, job["reply"])
        listen(resp)
    else:
        listen(resp, "Sorry, I couldn't reach Claude just now. Try asking again.")
    return voice_twiml(resp)


@app.post("/voice/wait")
def voice_wait():
    if not is_from_twilio():
        abort(403)
    resp = VoiceResponse()
    call = request.form.get("CallSid", "")
    with calls_lock:
        job = calls.get(call)
    if job is None:
        listen(resp, "Sorry, I lost track of that. Could you ask again?")
        return voice_twiml(resp)
    if job["done"].wait(10) or time.monotonic() - job["started"] > 90:
        return speak_reply(resp, call)
    resp.redirect("/voice/wait", method="POST")
    return voice_twiml(resp)


# ---------- keypad admin menu (owner only, on a call) ----------

ADMIN_MENU = ("Admin mode. Press 1 to add a number. Press 2 to ban a number. "
              "Press 3 to hear your members. Press 4 to hear numbers waiting to join. "
              "Press star to go back to Claude.")


def admin_caller():
    """The caller's number if they're the owner, else None. Every admin step checks this again."""
    if not is_from_twilio():
        abort(403)
    caller = caller_number()
    role, _ = account(caller)
    return caller if role in MANAGERS else None


def spoken_number(phone):
    """'+15551234567' -> '5 5 5, 1 2 3, 4 5 6 7', so the voice reads it digit by digit."""
    digits = phone[2:] if phone.startswith("+1") and len(phone) == 12 else phone.lstrip("+")
    groups = [digits[:3], digits[3:6], digits[6:]] if len(digits) == 10 else [digits]
    return ", ".join(" ".join(g) for g in groups if g)


def admin_menu(resp, before=None):
    gather = resp.gather(input="dtmf", num_digits=1, timeout=8,
                         action="/voice/admin/choice", method="POST")
    if before:
        say(gather, before)
    say(gather, ADMIN_MENU)
    # No key pressed: leave admin mode and go back to chatting.
    say(resp, "Leaving admin mode.")
    listen(resp, "What's on your mind?")
    return voice_twiml(resp)


def ask_for_number(resp, action, before=None):
    gather = resp.gather(input="dtmf", finish_on_key="#", timeout=10, num_digits=15,
                         action=f"/voice/admin/number?action={action}", method="POST")
    verb = "add" if action == "add" else "ban"
    say(gather, (before + " " if before else "") +
        f"Enter the phone number to {verb}, then press pound.")
    return admin_menu(resp, "I didn't get a number.")


@app.post("/voice/admin")
def voice_admin():
    resp = VoiceResponse()
    if not admin_caller():
        listen(resp)
        return voice_twiml(resp)
    return admin_menu(resp)


@app.post("/voice/admin/choice")
def voice_admin_choice():
    resp = VoiceResponse()
    if not admin_caller():
        listen(resp)
        return voice_twiml(resp)
    choice = request.form.get("Digits", "")
    if choice == "1":
        return ask_for_number(resp, "add")
    if choice == "2":
        return ask_for_number(resp, "ban")
    if choice == "3":
        members = [(p, n) for p, n in store.list_users("active") if p not in OWNER_NUMBERS]
        if not members:
            return admin_menu(resp, "You have no members yet besides you.")
        names = [n or spoken_number(p) for p, n in members[:10]]
        more = f" and {len(members) - 10} more" if len(members) > 10 else ""
        return admin_menu(resp, f"You have {len(members)} member{'s' if len(members) != 1 else ''}: "
                                + ". ".join(names) + more + ".")
    if choice == "4":
        waiting = store.list_users("pending")[-5:]
        if not waiting:
            return admin_menu(resp, "Nobody is waiting.")
        return admin_menu(resp, "Waiting to join: " + ". ".join(spoken_number(p) for p, _ in waiting) + ".")
    if choice == "*":
        listen(resp, "Okay, back to chatting. What's on your mind?")
        return voice_twiml(resp)
    return admin_menu(resp, "That's not an option.")


@app.post("/voice/admin/number")
def voice_admin_number():
    resp = VoiceResponse()
    if not admin_caller():
        listen(resp)
        return voice_twiml(resp)
    action = "ban" if request.args.get("action") == "ban" else "add"
    phone = store.normalize_phone(request.form.get("Digits", ""))
    if not phone:
        return ask_for_number(resp, action, "I couldn't read that number.")
    if phone in OWNER_NUMBERS:
        return admin_menu(resp, "That's your own number, so I left it alone.")
    gather = resp.gather(input="dtmf", num_digits=1, timeout=8, method="POST",
                         action=f"/voice/admin/confirm?action={action}&phone={phone[1:]}")
    say(gather, f"You entered {spoken_number(phone)}. Press 1 to {action} it. "
                "Press 2 to enter it again. Press star to cancel.")
    return admin_menu(resp, "Nothing changed.")


@app.post("/voice/admin/confirm")
def voice_admin_confirm():
    resp = VoiceResponse()
    if not admin_caller():
        listen(resp)
        return voice_twiml(resp)
    action = "ban" if request.args.get("action") == "ban" else "add"
    phone = store.normalize_phone("+" + request.args.get("phone", ""))
    choice = request.form.get("Digits", "")
    if choice == "2":
        return ask_for_number(resp, action)
    if choice != "1" or not phone or phone in OWNER_NUMBERS:
        return admin_menu(resp, "Cancelled. Nothing changed.")
    if action == "add":
        welcomed = add_member(phone, "", request.form.get("To", ""))
        done = f"Added {spoken_number(phone)}." + (" I texted them." if welcomed else "")
    else:
        ban_number(phone)
        done = f"Banned {spoken_number(phone)}. They won't get replies, and their calls are rejected."
    return admin_menu(resp, done)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))


# Start the reminder loop once everything above is defined.
if TWILIO_ACCOUNT_SID and SMS_NUMBER and os.environ.get("REMINDERS", "on").lower() not in {"off", "0", "no"}:
    threading.Thread(target=reminder_loop, daemon=True, name="reminders").start()
