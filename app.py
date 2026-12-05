"""
Cloud Based Attendance System using Face Recognition
A case study of Rahamaniya Fertilizer Company

Streamlit front end  +  Supabase (PostgreSQL) database  +  FaceNet face recognition.

Who uses it
-----------
* Employees   - no account. They clock in or out by looking at the camera
                of the company's attendance kiosk (the gate device).
* Supervisors - sign in, enrol employees, view reports.
* Admins      - everything a supervisor can do, plus manage users,
                activate/deactivate employees and change company settings.
"""

import base64
import csv
import hashlib
import hmac
import html as htmllib
import io
import os
import re
import textwrap
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from supabase import create_client, Client


# ============================================================
# CONFIGURATION
# ============================================================

COMPANY_NAME = "Rahamaniya Fertilizer Company"
SYSTEM_NAME = "Cloud Based Attendance System"
BRAND_INITIALS = "RFC"

try:
    TIMEZONE = ZoneInfo("Africa/Lagos")
except Exception:  # tzdata missing (e.g. some Windows installs)
    TIMEZONE = timezone(timedelta(hours=1))  # Nigeria is UTC+1, no DST

FACE_THRESHOLD = 0.6          # lower = stricter matching
MIN_FACE_CONFIDENCE = 0.85    # how sure the detector must be that it sees a face
MIN_PHOTOS = 5                # photos needed to enrol an employee
MAX_PHOTOS = 8
MIN_MINUTES_BETWEEN_PUNCHES = 5   # stops an accidental instant clock-out
MIN_PASSWORD_LENGTH = 6

DEPARTMENTS = [
    "Production",
    "Warehouse / Store",
    "Quality Control",
    "Logistics / Transport",
    "Maintenance",
    "Sales & Marketing",
    "Accounts & Finance",
    "Administration",
    "Security",
    "Other",
]

DEFAULT_SETTINGS = {
    "work_start": "08:00",
    "grace_minutes": "15",
}

ROLE_LABELS = {
    "admin": "Administrator",
    "supervisor": "Supervisor",
    "kiosk": "Attendance Kiosk (gate device)",
}
STATUS_LABELS = {"on_time": "On time", "late": "Late"}

BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "assets" / "logo.png"


# ============================================================
# PAGE CONFIG  (must be the first Streamlit call)
# ============================================================

st.set_page_config(
    page_title=f"{COMPANY_NAME} | Attendance",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# STYLE
# ============================================================

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --g900:#052e16; --g800:#14532d; --g700:#15803d; --g600:#16a34a;
    --g100:#dcfce7; --g50:#f0fdf4;
    --ink:#0f172a; --muted:#64748b; --line:#e2e8f0;
}

.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp button, .stApp input, .stApp textarea {
    font-family: 'Inter', -apple-system, 'Segoe UI', Roboto, sans-serif;
}
.stApp {
    background:
        radial-gradient(900px 420px at 100% -8%, #dcfce7 0%, rgba(220,252,231,0) 65%),
        #f3f7f4;
    color: var(--ink);
}

/* Keep the top bar (it holds the button that opens the sidebar on phones)
   and hide only the Deploy button and the three-dot menu. */
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer,
[data-testid="stMainMenu"], [data-testid="stAppDeployButton"], .stDeployButton {
    visibility: hidden;
}
[data-testid="stDecoration"] { display: none; }

.block-container { padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1200px; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(185deg, #052e16 0%, #14532d 100%);
}
section[data-testid="stSidebar"] * { color: #ffffff; }
.sidebar-brand { text-align: center; padding: 8px 6px 20px 6px; }
.sidebar-title { font-size: 17px; font-weight: 800; margin-top: 10px; line-height: 1.25; }
.sidebar-subtitle { font-size: 11px; opacity: 0.7; margin-top: 4px; letter-spacing: .03em; }
.user-card {
    display: flex; align-items: center; gap: 12px;
    background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.14);
    border-radius: 14px; padding: 12px 14px; margin-bottom: 18px;
}
.user-avatar {
    width: 38px; height: 38px; border-radius: 50%; flex: none;
    background: #16a34a; display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 14px;
}
.user-name { font-weight: 700; line-height: 1.2; }
.user-role { font-size: 12px; opacity: 0.75; }

/* ---------- headings ---------- */
.eyebrow {
    font-size: 11px; letter-spacing: .14em; text-transform: uppercase;
    font-weight: 700; color: var(--g700); margin-bottom: 4px;
}
.page-title { font-size: 28px; font-weight: 800; color: var(--ink); letter-spacing: -0.01em; }
.page-subtitle { color: var(--muted); font-size: 15px; margin: 2px 0 22px 0; }

/* ---------- hero ---------- */
.hero {
    background:
        radial-gradient(circle at 92% 18%, rgba(255,255,255,0.16), rgba(255,255,255,0) 42%),
        linear-gradient(135deg, #15803d, #14532d);
    color: #ffffff; padding: 28px 30px; border-radius: 22px; margin-bottom: 22px;
    box-shadow: 0 14px 34px rgba(21,128,61,0.22);
}
.hero-chip {
    display: inline-block; background: rgba(255,255,255,0.16); color: #ffffff;
    border-radius: 999px; padding: 4px 12px; font-size: 12px; font-weight: 600; margin-bottom: 10px;
}
.hero-title { font-size: 28px; font-weight: 800; color: #ffffff; }
.hero-text { opacity: 0.9; margin-top: 4px; font-size: 15px; color: #ffffff; }

/* ---------- stat cards ---------- */
.metric-card {
    background: #ffffff; border: 1px solid var(--line); border-radius: 16px;
    padding: 18px 20px; box-shadow: 0 6px 20px rgba(15,23,42,0.05);
    min-height: 108px; transition: transform .15s ease, box-shadow .15s ease;
}
.metric-card:hover { transform: translateY(-2px); box-shadow: 0 12px 26px rgba(15,23,42,0.09); }
.metric-label { color: var(--muted); font-size: 13px; font-weight: 600; letter-spacing: .02em; }
.metric-value { color: var(--ink); font-size: 32px; font-weight: 800; margin-top: 6px; line-height: 1.1; }
.metric-note { color: var(--muted); font-size: 12px; margin-top: 4px; }
.tone-green { border-top: 4px solid #16a34a; }
.tone-amber { border-top: 4px solid #f59e0b; }
.tone-blue  { border-top: 4px solid #3b82f6; }
.tone-slate { border-top: 4px solid #94a3b8; }

.info-card {
    background: #ffffff; border: 1px solid var(--line); border-radius: 16px;
    padding: 20px 22px; margin-bottom: 18px; box-shadow: 0 4px 14px rgba(15,23,42,0.04);
}
.info-title { color: var(--ink); font-size: 17px; font-weight: 750; }
.info-text { color: #475569; line-height: 1.65; margin-top: 6px; }

/* ---------- login ---------- */
.brand-panel {
    background:
        radial-gradient(circle at 85% 12%, rgba(255,255,255,0.18), rgba(255,255,255,0) 45%),
        linear-gradient(160deg, #15803d 0%, #052e16 100%);
    color: #ffffff; border-radius: 24px; padding: 40px 36px; min-height: 440px;
    box-shadow: 0 20px 44px rgba(5,46,22,0.25);
}
.brand-logo { margin-bottom: 20px; }
.brand-name { font-size: 28px; font-weight: 800; line-height: 1.2; color: #ffffff; }
.brand-tag { font-size: 15px; opacity: 0.85; margin-top: 8px; color: #ffffff; }
.brand-points { list-style: none; padding: 0; margin: 28px 0 0 0; }
.brand-points li { margin: 12px 0; font-size: 15px; color: #ffffff; opacity: 0.95; }
.brand-points li::before {
    content: ""; display: inline-block; width: 9px; height: 9px; border-radius: 50%;
    background: #86efac; margin-right: 12px;
}
.logo-fallback {
    display: inline-block; background: #16a34a; color: #ffffff; font-weight: 900;
    border-radius: 50%; text-align: center;
}

/* ---------- pills, avatars, tables ---------- */
.pill { display: inline-block; padding: 3px 11px; border-radius: 999px; font-size: 12px; font-weight: 700; }
.pill-ok    { background: #dcfce7; color: #166534; }
.pill-late  { background: #fef3c7; color: #92400e; }
.pill-muted { background: #f1f5f9; color: #475569; }
.muted { color: var(--muted); }

.avatar {
    width: 34px; height: 34px; border-radius: 50%; flex: none; background: #dcfce7; color: #166534;
    font-weight: 800; font-size: 12px; display: inline-flex; align-items: center; justify-content: center;
}
.emp { display: flex; align-items: center; gap: 10px; }
.emp-name { font-weight: 650; line-height: 1.2; }
.emp-id { font-size: 12px; color: var(--muted); }

.table-wrap {
    overflow-x: auto; background: #ffffff; border: 1px solid var(--line);
    border-radius: 16px; box-shadow: 0 4px 14px rgba(15,23,42,0.04);
}
table.pretty { width: 100%; border-collapse: collapse; font-size: 14px; }
table.pretty th {
    text-align: left; background: #f8fafc; color: #475569; font-size: 11px; font-weight: 700;
    text-transform: uppercase; letter-spacing: .06em; padding: 12px 16px; border-bottom: 1px solid var(--line);
}
table.pretty td { padding: 12px 16px; border-bottom: 1px solid #f1f5f9; white-space: nowrap; color: var(--ink); }
table.pretty tbody tr:last-child td { border-bottom: none; }
table.pretty tbody tr:hover { background: #f7fdf9; }

/* ---------- kiosk ---------- */
.clock-card {
    background: linear-gradient(135deg, #14532d, #15803d); border-radius: 20px;
    padding: 20px 22px; margin-bottom: 18px; text-align: center;
    box-shadow: 0 12px 30px rgba(21,128,61,0.22);
}
.clock-time { font-size: 42px; font-weight: 800; color: #ffffff; line-height: 1.1; }
.clock-date { color: #dcfce7; margin-top: 4px; }

.result-card {
    background: #ffffff; border: 1px solid var(--line); border-radius: 22px;
    padding: 30px 20px; text-align: center; box-shadow: 0 14px 34px rgba(15,23,42,0.09);
}
.result-success { border-top: 6px solid #16a34a; }
.result-warning { border-top: 6px solid #f59e0b; }
.result-error   { border-top: 6px solid #dc2626; }
.result-avatar {
    width: 88px; height: 88px; border-radius: 50%; margin: 0 auto 14px auto;
    display: flex; align-items: center; justify-content: center; font-size: 30px; font-weight: 800;
}
.result-success .result-avatar { background: #dcfce7; color: #166534; }
.result-warning .result-avatar { background: #fef3c7; color: #92400e; }
.result-error   .result-avatar { background: #fee2e2; color: #b91c1c; }
.result-title { font-size: 14px; font-weight: 700; text-transform: uppercase; letter-spacing: .1em; color: var(--muted); }
.result-name { font-size: 28px; font-weight: 800; margin-top: 6px; color: var(--ink); }
.result-meta { color: var(--muted); margin-top: 2px; }
.result-message { font-size: 17px; margin-top: 10px; color: #334155; }
.result-time { font-size: 38px; font-weight: 800; margin: 12px 0 8px 0; color: var(--ink); }

/* ---------- status banners (enrolment etc.) ---------- */
.status-success { background:#ecfdf5; color:#047857; border:1px solid #a7f3d0; padding:18px; border-radius:14px; font-weight:600; line-height:1.7; }
.status-warning { background:#fffbeb; color:#b45309; border:1px solid #fde68a; padding:18px; border-radius:14px; font-weight:600; line-height:1.7; }
.status-error   { background:#fef2f2; color:#b91c1c; border:1px solid #fecaca; padding:18px; border-radius:14px; font-weight:600; line-height:1.7; }
.status-title { font-size: 20px; font-weight: 800; }

/* ---------- buttons & inputs ---------- */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
    background-color: #ffffff !important; color: #14532d !important;
    border: 1px solid #15803d !important; border-radius: 10px; font-weight: 700;
    box-shadow: none !important; transition: transform .12s ease, box-shadow .12s ease, background-color .12s ease;
}
.stButton > button p, .stDownloadButton > button p, .stFormSubmitButton > button p { color: inherit !important; }
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
    background-color: #ecfdf5 !important; border-color: #15803d !important; color: #14532d !important;
    transform: translateY(-1px); box-shadow: 0 6px 14px rgba(21,128,61,0.15) !important;
}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
    background-color: #15803d !important; color: #ffffff !important; border-color: #15803d !important;
}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
    background-color: #166534 !important; color: #ffffff !important;
}
section[data-testid="stSidebar"] .stButton > button {
    background-color: rgba(255,255,255,0.07) !important; color: #ffffff !important;
    border: 1px solid rgba(255,255,255,0.18) !important; justify-content: flex-start; padding: .55rem .9rem;
}
section[data-testid="stSidebar"] .stButton > button:hover {
    background-color: rgba(255,255,255,0.16) !important; box-shadow: none !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background-color: #16a34a !important; border-color: #22c55e !important;
}

.stTextInput input, .stNumberInput input, .stTextArea textarea { border-radius: 10px; }
.stTextInput input:focus, .stNumberInput input:focus, .stTextArea textarea:focus {
    border-color: #16a34a !important; box-shadow: 0 0 0 1px #16a34a !important;
}
div[data-baseweb="select"] { border-radius: 10px; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { padding: 8px 18px; font-weight: 600; }
.stTabs [aria-selected="true"] { color: #15803d; }

/* ---------- phone menu (shown only on small screens) ---------- */
.st-key-mobile_nav { display: none; }

@media (max-width: 768px) {
    .st-key-mobile_nav { display: block; }
    .block-container { padding: 3.4rem 1rem 3rem 1rem; }
    .page-title, .hero-title { font-size: 23px; }
    .hero { padding: 22px; }
    .metric-card { min-height: 92px; }
    .metric-value { font-size: 27px; }
    .brand-panel { padding: 26px 22px; min-height: 0; }
    .brand-name { font-size: 23px; }
    .clock-time { font-size: 34px; }
    .result-name { font-size: 24px; }
    .result-time { font-size: 32px; }
}
</style>
"""

st.html(CSS)


# ============================================================
# SMALL HELPERS
# ============================================================

def html(content):
    """Render HTML without Streamlit treating indentation as a code block."""
    st.html(textwrap.dedent(content).strip())


def esc(value):
    """Escape text that came from a user before putting it in HTML."""
    return htmllib.escape(str(value if value is not None else ""))


def _call_wide(fn, *args, **kwargs):
    """
    Call a Streamlit widget so it fills its container, working across
    Streamlit versions (newer: width="stretch", older: use_container_width).
    """
    try:
        return fn(*args, width="stretch", **kwargs)
    except TypeError:
        pass
    try:
        return fn(*args, use_container_width=True, **kwargs)
    except TypeError:
        return fn(*args, **kwargs)


def wide_button(label, **kwargs):
    return _call_wide(st.button, label, **kwargs)


def wide_submit(label, **kwargs):
    return _call_wide(st.form_submit_button, label, **kwargs)


def wide_download(label, data, **kwargs):
    return _call_wide(st.download_button, label, data, **kwargs)


def show_table(rows):
    return _call_wide(st.dataframe, rows, hide_index=True)


# ---------------- logo ----------------

_LOGO_CACHE = {}


def get_logo_base64():
    if "b64" in _LOGO_CACHE:
        return _LOGO_CACHE["b64"]
    if not LOGO_PATH.exists():
        return None
    b64 = base64.b64encode(LOGO_PATH.read_bytes()).decode("utf-8")
    _LOGO_CACHE["b64"] = b64
    return b64


def logo_img_tag(size=64):
    """Company logo as an <img>, or initials in a circle if no logo file yet."""
    b64 = get_logo_base64()
    if b64:
        return (
            f'<img src="data:image/png;base64,{b64}" '
            f'style="width:{size}px;height:{size}px;object-fit:contain;">'
        )
    return (
        f'<div class="logo-fallback" style="width:{size}px;height:{size}px;'
        f'line-height:{size}px;font-size:{int(size * 0.34)}px;">{BRAND_INITIALS}</div>'
    )


# ---------------- time ----------------

def now_local():
    return datetime.now(TIMEZONE)


def parse_ts(value):
    """Parse a timestamp string from the database into an aware datetime."""
    if not value:
        return None
    text = str(value).replace("Z", "+00:00").replace(" ", "T", 1)
    # Normalise fractional seconds to 6 digits (older Pythons are strict)
    text = re.sub(r"\.(\d+)", lambda m: "." + m.group(1).ljust(6, "0")[:6], text)
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def to_local(value):
    dt = parse_ts(value)
    return dt.astimezone(TIMEZONE) if dt else None


def fmt_time(value):
    dt = to_local(value)
    return dt.strftime("%I:%M %p") if dt else "-"


def fmt_date(value):
    try:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d").strftime("%d %b %Y")
    except ValueError:
        return str(value or "")


def parse_clock(value, fallback="08:00"):
    for candidate in (str(value), fallback):
        try:
            hour, minute = candidate.split(":")[:2]
            return dtime(int(hour), int(minute))
        except (ValueError, AttributeError):
            continue
    return dtime(8, 0)


def compute_status(now, settings):
    """'late' if the employee clocks in after start time + grace period."""
    start = parse_clock(settings.get("work_start", DEFAULT_SETTINGS["work_start"]))
    try:
        grace = int(settings.get("grace_minutes", DEFAULT_SETTINGS["grace_minutes"]))
    except (TypeError, ValueError):
        grace = int(DEFAULT_SETTINGS["grace_minutes"])
    limit = datetime.combine(now.date(), start, tzinfo=TIMEZONE) + timedelta(minutes=grace)
    return "late" if now > limit else "on_time"


def hours_worked(record):
    cin, cout = parse_ts(record.get("clock_in")), parse_ts(record.get("clock_out"))
    if not cin or not cout:
        return None
    return round((cout - cin).total_seconds() / 3600, 2)


# ============================================================
# SESSION STATE
# ============================================================

ROOT_PAGES = {"login", "dashboard"}

DEFAULT_STATE = {
    "logged_in": False,
    "username": None,
    "name": None,
    "role": None,
    "page": "login",
    "_last_page": None,
    "_going_back": False,
    "_started": False,
    "_admin_checked": False,
    "kiosk_result": None,
    "kiosk_key": 0,
    "enroll_for": None,
    "enroll_done": None,
}

for _key, _value in DEFAULT_STATE.items():
    if _key not in st.session_state:
        st.session_state[_key] = _value

if "nav_history" not in st.session_state:
    st.session_state.nav_history = []
if "enroll_images" not in st.session_state:
    st.session_state.enroll_images = []



# ============================================================
# PASSWORDS  (salted PBKDF2 - never stored in plain text)
# ============================================================

PBKDF2_ITERATIONS = 200_000


def hash_password(password):
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password, stored):
    try:
        scheme, iterations, salt_hex, digest_hex = str(stored).split("$")
        if scheme != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            int(iterations),
        )
        return hmac.compare_digest(digest.hex(), digest_hex)
    except (ValueError, TypeError, AttributeError):
        return False


# ============================================================
# DATABASE  (Supabase)
# ============================================================

@st.cache_resource
def init_supabase() -> Client:
    return create_client(st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"])


try:
    supabase = init_supabase()
except Exception:
    st.error(
        "The system could not connect to its database. "
        "Add SUPABASE_URL and SUPABASE_KEY to the app's secrets."
    )
    st.stop()


def fetch_all(build_query, page_size=1000):
    """Read every row of a query (Supabase returns at most 1000 per request)."""
    rows, start = [], 0
    while True:
        batch = build_query().range(start, start + page_size - 1).execute().data or []
        rows.extend(batch)
        if len(batch) < page_size:
            return rows
        start += page_size


# ---------------- users ----------------

def get_user(username):
    res = (
        supabase.table("users").select("*")
        .eq("username", username.strip().lower()).limit(1).execute()
    )
    return res.data[0] if res.data else None


def authenticate(username, password):
    user = get_user(username)
    if user and verify_password(password, user["password_hash"]):
        return user
    return None


def list_users():
    return fetch_all(
        lambda: supabase.table("users")
        .select("id,username,name,role,created_at").order("id")
    )


def create_user(name, username, password, role):
    supabase.table("users").insert(
        {
            "username": username.strip().lower(),
            "password_hash": hash_password(password),
            "name": name.strip(),
            "role": role,
        }
    ).execute()


def update_password(username, new_password):
    supabase.table("users").update(
        {"password_hash": hash_password(new_password)}
    ).eq("username", username).execute()


def delete_user(username):
    supabase.table("users").delete().eq("username", username).execute()


def ensure_default_admin():
    """First run: create the admin account if the users table is empty."""
    res = supabase.table("users").select("id").limit(1).execute()
    if not res.data:
        try:
            initial = st.secrets.get("ADMIN_PASSWORD", "admin123")
        except Exception:
            initial = "admin123"
        create_user("System Administrator", "admin", str(initial), "admin")


# ---------------- settings ----------------

@st.cache_data(ttl=30, show_spinner=False)
def get_settings():
    values = dict(DEFAULT_SETTINGS)
    try:
        for row in supabase.table("settings").select("*").execute().data or []:
            values[row["key"]] = row["value"]
    except Exception:
        pass
    return values


def save_settings(values):
    supabase.table("settings").upsert(
        [{"key": k, "value": str(v)} for k, v in values.items()],
        on_conflict="key",
    ).execute()
    get_settings.clear()


# ---------------- employees ----------------

def list_employees(active_only=False):
    def build():
        query = supabase.table("employees").select("*").order("name")
        return query.eq("status", "active") if active_only else query

    return fetch_all(build)


def get_employee(employee_id):
    res = (
        supabase.table("employees").select("*")
        .eq("employee_id", employee_id).limit(1).execute()
    )
    return res.data[0] if res.data else None


def upsert_employee(employee_id, name, department, position):
    # "status" is left out on purpose: new employees default to active and
    # re-enrolling an existing employee never silently reactivates them.
    supabase.table("employees").upsert(
        {
            "employee_id": employee_id,
            "name": name,
            "department": department,
            "position": position or None,
        },
        on_conflict="employee_id",
    ).execute()


def set_employee_status(employee_id, status):
    supabase.table("employees").update({"status": status}).eq(
        "employee_id", employee_id
    ).execute()


# ---------------- face embeddings ----------------

@st.cache_data(ttl=120, show_spinner=False)
def load_embeddings():
    """All saved faces as (employee ids, matrix of embeddings)."""
    rows = fetch_all(
        lambda: supabase.table("face_embeddings")
        .select("employee_id,embedding").order("employee_id")
    )
    ids, vectors = [], []
    for row in rows:
        vector = row.get("embedding")
        if vector:
            ids.append(row["employee_id"])
            vectors.append(vector)
    matrix = (
        np.array(vectors, dtype=np.float32)
        if vectors else np.zeros((0, 512), dtype=np.float32)
    )
    return ids, matrix


def save_embedding(employee_id, vector):
    supabase.table("face_embeddings").upsert(
        {
            "employee_id": employee_id,
            "embedding": [float(x) for x in vector],
            "updated_at": now_local().isoformat(),
        },
        on_conflict="employee_id",
    ).execute()
    load_embeddings.clear()


# ---------------- attendance ----------------

def get_record(employee_id, day):
    res = (
        supabase.table("attendance").select("*")
        .eq("employee_id", employee_id).eq("work_date", day).limit(1).execute()
    )
    return res.data[0] if res.data else None


def attendance_between(start, end, department=None):
    def build():
        query = (
            supabase.table("attendance").select("*")
            .gte("work_date", start.isoformat())
            .lte("work_date", end.isoformat())
            .order("id", desc=True)  # unique ordering keeps paging stable
        )
        if department and department != "All":
            query = query.eq("department", department)
        return query

    rows = fetch_all(build)
    rows.sort(
        key=lambda r: (str(r.get("work_date", "")), str(r.get("clock_in", ""))),
        reverse=True,
    )
    return rows


def insert_clock_in(employee, now, status, distance):
    supabase.table("attendance").insert(
        {
            "employee_id": employee["employee_id"],
            "name": employee["name"],
            "department": employee.get("department"),
            "work_date": now.date().isoformat(),
            "clock_in": now.isoformat(),
            "status": status,
            "distance_in": round(float(distance), 4),
        }
    ).execute()


def update_clock_out(record_id, now, distance):
    supabase.table("attendance").update(
        {
            "clock_out": now.isoformat(),
            "distance_out": round(float(distance), 4),
        }
    ).eq("id", record_id).execute()


# ============================================================
# FACE RECOGNITION
# ============================================================

@st.cache_resource(show_spinner="Loading face recognition models...")
def load_face_models():
    from facenet_pytorch import MTCNN, InceptionResnetV1

    mtcnn = MTCNN(image_size=240, keep_all=True, min_face_size=60)
    resnet = InceptionResnetV1(pretrained="vggface2").eval()
    return mtcnn, resnet


def get_face_embedding(image):
    """Return (unit-length embedding, None) or (None, reason it failed)."""
    import torch

    mtcnn, resnet = load_face_models()

    try:
        image = image.convert("RGB")
    except Exception:
        return None, "The photo could not be read."

    faces, probabilities = mtcnn(image, return_prob=True)

    if faces is None:
        return None, "No face detected. Face the camera in good light."
    if len(faces) != 1:
        return None, "Please make sure only one face is in the photo."
    if probabilities[0] is None or probabilities[0] < MIN_FACE_CONFIDENCE:
        return None, "The face is not clear enough. Try better lighting."

    with torch.no_grad():
        embedding = resnet(faces)

    vector = embedding.squeeze(0).numpy().astype(np.float32)
    norm = float(np.linalg.norm(vector))
    return (vector / norm if norm > 0 else vector), None


def recognize_face(image):
    vector, error = get_face_embedding(image)
    if vector is None:
        return {"success": False, "message": error}

    ids, matrix = load_embeddings()
    if not ids:
        return {"success": False, "message": "No employees have been enrolled yet."}

    distances = np.linalg.norm(matrix - vector, axis=1)
    best = int(np.argmin(distances))
    distance = float(distances[best])

    if distance <= FACE_THRESHOLD:
        return {"success": True, "employee_id": ids[best], "distance": distance}

    return {
        "success": False,
        "message": "Please try again in good light, or contact your supervisor.",
        "distance": distance,
    }


def build_enrollment_embedding(photos):
    """Average the embeddings of the usable photos. Returns (vector, usable, total)."""
    vectors = []
    for data in photos:
        try:
            image = Image.open(io.BytesIO(data))
        except Exception:
            continue
        vector, _ = get_face_embedding(image)
        if vector is not None:
            vectors.append(vector)

    if not vectors:
        return None, 0, len(photos)

    average = np.mean(np.stack(vectors), axis=0)
    norm = float(np.linalg.norm(average))
    return (average / norm if norm > 0 else average), len(vectors), len(photos)


# ============================================================
# CLOCK IN / CLOCK OUT
# ============================================================

def punch(employee, distance):
    """
    Decide whether this face scan is a clock-in or a clock-out and record it.
    Returns a dict the kiosk screen can display.
    """
    settings = get_settings()
    now = now_local()
    day = now.date().isoformat()
    base = {
        "name": employee["name"],
        "employee_id": employee["employee_id"],
        "department": employee.get("department") or "-",
    }

    record = get_record(employee["employee_id"], day)

    # ----- first scan of the day: clock in -----
    if record is None:
        status = compute_status(now, settings)
        try:
            insert_clock_in(employee, now, status, distance)
        except Exception:
            # Two scans at once: the other one won, so treat this as a repeat.
            record = get_record(employee["employee_id"], day)
            if record is None:
                raise
        else:
            return {**base, "kind": "in", "time": fmt_time(now.isoformat()), "status": status}

    # ----- already clocked in: clock out -----
    if record.get("clock_out") is None:
        clocked_in = to_local(record["clock_in"])
        if clocked_in and now - clocked_in < timedelta(minutes=MIN_MINUTES_BETWEEN_PUNCHES):
            return {
                **base,
                "kind": "info",
                "title": "Already clocked in",
                "message": (
                    f"You clocked in at {fmt_time(record['clock_in'])}. "
                    f"You can clock out after {MIN_MINUTES_BETWEEN_PUNCHES} minutes."
                ),
            }
        update_clock_out(record["id"], now, distance)
        record["clock_out"] = now.isoformat()
        hours = hours_worked(record)
        return {
            **base,
            "kind": "out",
            "time": fmt_time(now.isoformat()),
            "clock_in": fmt_time(record["clock_in"]),
            "hours": hours,
        }

    # ----- both punches already recorded today -----
    return {
        **base,
        "kind": "info",
        "title": "Attendance already complete",
        "message": (
            f"Today you clocked in at {fmt_time(record['clock_in'])} and out at "
            f"{fmt_time(record['clock_out'])}."
        ),
    }


def process_kiosk_photo(photo_bytes):
    try:
        image = Image.open(io.BytesIO(photo_bytes)).convert("RGB")
    except Exception:
        return {"kind": "error", "title": "Photo problem", "message": "The photo could not be read. Please try again."}

    match = recognize_face(image)
    if not match["success"]:
        return {"kind": "error", "title": "Face not recognised", "message": match["message"]}

    employee = get_employee(match["employee_id"])
    if not employee:
        return {"kind": "error", "title": "Face not recognised", "message": "This face is not linked to an employee record."}
    if employee.get("status") != "active":
        return {"kind": "error", "title": "Account inactive", "message": "Your attendance account is inactive. Please contact the administrator."}

    return punch(employee, match["distance"])


# ============================================================
# NAVIGATION
# ============================================================

def track_navigation():
    """Remember the page the user just left so the Back button can return to it."""
    current = st.session_state.page
    last = st.session_state._last_page

    if current in ROOT_PAGES:
        st.session_state.nav_history = []
    elif last is not None and last != current:
        if not st.session_state._going_back:
            st.session_state.nav_history.append(last)
            st.session_state.nav_history = st.session_state.nav_history[-20:]

    st.session_state._going_back = False
    st.session_state._last_page = current


def go_to(page):
    st.session_state.page = page
    st.rerun()


def go_back():
    history = st.session_state.nav_history
    if history:
        st.session_state._going_back = True
        st.session_state.page = history.pop()
    st.rerun()


def back_button():
    if st.session_state.nav_history:
        if st.button("Back", key=f"back_{st.session_state.page}"):
            go_back()


# ============================================================
# UI PIECES
# ============================================================

def page_header(title, subtitle=""):
    back_button()
    html(
        f"""
        <div class="eyebrow">{esc(SYSTEM_NAME)}</div>
        <div class="page-title">{esc(title)}</div>
        <div class="page-subtitle">{esc(subtitle)}</div>
        """
    )


def metric_card(label, value, tone="green", note=""):
    note_html = f'<div class="metric-note">{esc(note)}</div>' if note else ""
    html(
        f"""
        <div class="metric-card tone-{tone}">
            <div class="metric-label">{esc(label)}</div>
            <div class="metric-value">{esc(value)}</div>
            {note_html}
        </div>
        """
    )


def status_banner(kind, title, lines=()):
    css = {"success": "status-success", "warning": "status-warning", "error": "status-error"}[kind]
    body = "".join(f"<br>{line}" for line in lines)
    html(f'<div class="{css}"><span class="status-title">{esc(title)}</span>{body}</div>')


def attendance_rows(records):
    """Turn raw attendance records into display rows."""
    rows = []
    for r in records:
        hours = hours_worked(r)
        rows.append(
            {
                "Date": fmt_date(r.get("work_date")),
                "Employee ID": r.get("employee_id", ""),
                "Name": r.get("name", ""),
                "Department": r.get("department") or "-",
                "Clock In": fmt_time(r.get("clock_in")),
                "Clock Out": fmt_time(r.get("clock_out")) if r.get("clock_out") else "Still in",
                "Hours": f"{hours:.2f}" if hours is not None else "-",
                "Status": STATUS_LABELS.get(r.get("status"), r.get("status", "")),
            }
        )
    return rows


def rows_to_csv(rows):
    buffer = io.StringIO()
    if rows:
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")  # utf-8-sig opens cleanly in Excel


def report_html(title, subtitle, rows):
    """A printable, branded report sheet."""
    logo = logo_img_tag(70)
    body = ""
    for index, row in enumerate(rows, start=1):
        body += (
            "<tr>"
            f"<td>{index}</td>"
            + "".join(f"<td>{esc(row[k])}</td>" for k in row)
            + "</tr>"
        )
    if not body:
        body = '<tr><td colspan="9" style="text-align:center;">No attendance records for this selection.</td></tr>'

    headers = "".join(f"<th>{esc(k)}</th>" for k in (rows[0].keys() if rows else []))
    generated = now_local().strftime("%d %b %Y, %I:%M %p")

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8">
    <title>Attendance Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; color:#000; background:#fff; margin:0; padding:24px; }}
        .head {{ text-align:center; margin-bottom:16px; }}
        .head h1 {{ margin:6px 0 2px; font-size:20px; }}
        .head h2 {{ margin:2px 0; font-size:15px; color:#15803d; }}
        .meta {{ font-size:13px; margin-bottom:12px; }}
        table {{ width:100%; border-collapse:collapse; }}
        th, td {{ border:1px solid #333; padding:6px 7px; font-size:12px; text-align:left; }}
        th {{ background:#e8f5e9; }}
        .btn {{ background:#15803d; color:#fff; border:0; padding:12px 24px; border-radius:6px;
                font-weight:bold; cursor:pointer; margin-top:18px; }}
        @media print {{ .btn {{ display:none; }} body {{ padding:0; }} }}
    </style>
    </head>
    <body>
        <div class="head">
            {logo}
            <h1>{esc(COMPANY_NAME)}</h1>
            <h2>{esc(title)}</h2>
        </div>
        <div class="meta">
            <div><strong>Period / filter:</strong> {esc(subtitle)}</div>
            <div><strong>Records:</strong> {len(rows)}</div>
            <div><strong>Generated:</strong> {esc(generated)}</div>
        </div>
        <table>
            <thead><tr><th>#</th>{headers}</tr></thead>
            <tbody>{body}</tbody>
        </table>
        <button class="btn" onclick="window.print()">Print Report</button>
    </body>
    </html>
    """


# ---------------- prettier pieces ----------------

def initials(name):
    parts = [p for p in re.split(r"\s+", str(name or "").strip()) if p]
    if not parts:
        return "?"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def status_pill(status):
    if status == "late":
        return '<span class="pill pill-late">Late</span>'
    if status == "on_time":
        return '<span class="pill pill-ok">On time</span>'
    return f'<span class="pill pill-muted">{esc(status)}</span>'


def attendance_html_table(records, limit=60):
    """A styled table (initials badge + status pill) for the dashboard."""
    if not records:
        return ""

    heads = ["Employee", "Department", "Clock in", "Clock out", "Hours", "Status"]
    head_html = "".join(f"<th>{h}</th>" for h in heads)

    body = ""
    for r in records[:limit]:
        hours = hours_worked(r)
        hours_text = f"{hours:.2f}" if hours is not None else "-"
        if r.get("clock_out"):
            out_html = esc(fmt_time(r.get("clock_out")))
        else:
            out_html = '<span class="muted">Still in</span>'
        person = (
            '<div class="emp">'
            f'<span class="avatar">{esc(initials(r.get("name")))}</span>'
            f'<div><div class="emp-name">{esc(r.get("name"))}</div>'
            f'<div class="emp-id">{esc(r.get("employee_id"))}</div></div>'
            "</div>"
        )
        body += (
            "<tr>"
            f"<td>{person}</td>"
            f'<td>{esc(r.get("department") or "-")}</td>'
            f'<td>{esc(fmt_time(r.get("clock_in")))}</td>'
            f"<td>{out_html}</td>"
            f"<td>{hours_text}</td>"
            f'<td>{status_pill(r.get("status"))}</td>'
            "</tr>"
        )

    return (
        '<div class="table-wrap"><table class="pretty">'
        f"<thead><tr>{head_html}</tr></thead><tbody>{body}</tbody>"
        "</table></div>"
    )


def kiosk_result_card(result):
    """The big card shown on the kiosk after a scan."""
    kind = result["kind"]

    if kind == "in":
        tone = "warning" if result["status"] == "late" else "success"
        title = "Clock In Successful"
        detail = (
            f'<div class="result-time">{esc(result["time"])}</div>'
            f'{status_pill(result["status"])}'
        )
    elif kind == "out":
        tone, title = "success", "Clock Out Successful"
        hours = result.get("hours")
        worked = f"{hours:.2f} hours worked" if hours is not None else ""
        detail = (
            f'<div class="result-time">{esc(result["time"])}</div>'
            f'<div class="result-meta">Clocked in at {esc(result["clock_in"])}</div>'
            f'<div class="result-meta"><strong>{esc(worked)}</strong></div>'
        )
    elif kind == "info":
        tone, title = "warning", result["title"]
        detail = f'<div class="result-message">{esc(result["message"])}</div>'
    else:
        tone, title = "error", result["title"]
        detail = f'<div class="result-message">{esc(result["message"])}</div>'

    if kind in ("in", "out", "info"):
        avatar = esc(initials(result["name"]))
        who = (
            f'<div class="result-name">{esc(result["name"])}</div>'
            f'<div class="result-meta">{esc(result["employee_id"])} &middot; {esc(result["department"])}</div>'
        )
    else:
        avatar, who = "!", ""

    return (
        f'<div class="result-card result-{tone}">'
        f'<div class="result-avatar">{avatar}</div>'
        f'<div class="result-title">{esc(title)}</div>'
        f"{who}{detail}</div>"
    )


def daily_counts(records, today, days=7):
    """On-time / late counts for each of the last `days` days (for the chart)."""
    import pandas as pd

    day_list = [today - timedelta(days=days - 1 - i) for i in range(days)]
    on_time = {d.isoformat(): 0 for d in day_list}
    late = {d.isoformat(): 0 for d in day_list}
    for r in records:
        key = str(r.get("work_date"))[:10]
        if key in on_time:
            if r.get("status") == "late":
                late[key] += 1
            else:
                on_time[key] += 1

    return pd.DataFrame(
        {
            "On time": [on_time[d.isoformat()] for d in day_list],
            "Late": [late[d.isoformat()] for d in day_list],
        },
        index=pd.to_datetime([d.isoformat() for d in day_list]),
    )


def safe_bar_chart(frame):
    colours = ["#16a34a", "#f59e0b"]
    for kwargs in ({"color": colours, "height": 260}, {"color": colours}, {}):
        try:
            return st.bar_chart(frame, **kwargs)
        except TypeError:
            continue


def mobile_menu():
    """
    A menu at the top of each page that is only visible on phones, so staff
    can always navigate even if the sidebar button is hard to find.
    """
    role = st.session_state.role
    items = MENU.get(role, [])
    mapping = {label: page for label, page in items}
    mapping["Attendance Kiosk"] = "kiosk_view"
    labels = list(mapping.keys()) + ["Logout"]

    page = st.session_state.page
    current = next((label for label, p in mapping.items() if p == page), labels[0])

    def on_change():
        choice = st.session_state.get(f"mobile_menu_{page}")
        if choice == "Logout":
            reset_session()
        elif choice in mapping:
            st.session_state.page = mapping[choice]

    try:
        holder = st.container(key="mobile_nav")
    except TypeError:
        holder = st.container()

    with holder:
        st.selectbox(
            "Menu",
            labels,
            index=labels.index(current),
            key=f"mobile_menu_{page}",
            on_change=on_change,
        )


# ============================================================
# SIDEBAR
# ============================================================

MENU = {
    "admin": [
        ("Dashboard", "dashboard"),
        ("Register Employee", "enroll"),
        ("Employees", "employees"),
        ("Attendance Reports", "reports"),
        ("Manage Users", "users"),
        ("Settings", "settings"),
        ("Change Password", "password"),
    ],
    "supervisor": [
        ("Dashboard", "dashboard"),
        ("Register Employee", "enroll"),
        ("Employees", "employees"),
        ("Attendance Reports", "reports"),
        ("Change Password", "password"),
    ],
}


def reset_session():
    for key in ("logged_in", "username", "name", "role"):
        st.session_state[key] = DEFAULT_STATE[key]
    st.session_state.page = "login"
    st.session_state.kiosk_result = None
    st.session_state.enroll_images = []
    st.session_state.enroll_for = None
    st.session_state.enroll_done = None


def logout():
    reset_session()
    st.rerun()


def show_sidebar():
    role = st.session_state.role

    with st.sidebar:
        html(
            f"""
            <div class="sidebar-brand">
                {logo_img_tag(70)}
                <div class="sidebar-title">{esc(COMPANY_NAME)}</div>
                <div class="sidebar-subtitle">{esc(SYSTEM_NAME)}</div>
            </div>
            """
        )
        html(
            f"""
            <div class="user-card">
                <div class="user-avatar">{esc(initials(st.session_state.name or st.session_state.username))}</div>
                <div>
                    <div class="user-name">{esc(st.session_state.name or st.session_state.username)}</div>
                    <div class="user-role">{esc(ROLE_LABELS.get(role, role))}</div>
                </div>
            </div>
            """
        )

        for label, page in MENU.get(role, []):
            is_current = st.session_state.page == page
            if wide_button(
                label,
                key=f"nav_{page}",
                type="primary" if is_current else "secondary",
            ):
                go_to(page)

        st.divider()
        if wide_button("Open Attendance Kiosk", key="nav_kiosk_open"):
            st.session_state.kiosk_result = None
            go_to("kiosk_view")

        if wide_button("Logout", key="nav_logout"):
            logout()


# ============================================================
# LOGIN
# ============================================================

def login_page():
    left, right = st.columns([1.15, 1], gap="large")

    with left:
        html(
            f"""
            <div class="brand-panel">
                <div class="brand-logo">{logo_img_tag(84)}</div>
                <div class="brand-name">{esc(COMPANY_NAME)}</div>
                <div class="brand-tag">{esc(SYSTEM_NAME)}</div>
                <ul class="brand-points">
                    <li>Clock in and out with face recognition</li>
                    <li>Live attendance and late-arrival tracking</li>
                    <li>Printable reports and Excel export</li>
                </ul>
            </div>
            """
        )

    with right:
        st.write("")
        with st.container(border=True):
            st.subheader("Staff sign in")
            st.caption("Sign in to register employees and view attendance.")
            with st.form("login_form"):
                username = st.text_input("Username", placeholder="Enter your username")
                password = st.text_input("Password", type="password", placeholder="Enter your password")
                submitted = wide_submit("Sign in", type="primary")

            if submitted:
                if not username or not password:
                    st.warning("Please enter your username and password.")
                else:
                    user = authenticate(username, password)
                    if user:
                        st.session_state.logged_in = True
                        st.session_state.username = user["username"]
                        st.session_state.name = user["name"]
                        st.session_state.role = user["role"]
                        st.session_state.kiosk_result = None
                        st.session_state.page = (
                            "kiosk_view" if user["role"] == "kiosk" else "dashboard"
                        )
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")

        st.caption("Employees clock in and out at the company's attendance kiosk.")


# ============================================================
# ATTENDANCE KIOSK  (public - no login)
# ============================================================

def kiosk_page():
    page_header("Attendance Kiosk", "Look at the camera to clock in or clock out.")

    now = now_local()
    html(
        f"""
        <div class="clock-card">
            <div class="clock-time">{esc(now.strftime('%I:%M %p'))}</div>
            <div class="clock-date">{esc(now.strftime('%A, %d %B %Y'))}</div>
        </div>
        """
    )

    result = st.session_state.kiosk_result

    if result:
        html(kiosk_result_card(result))
        st.write("")
        if wide_button("Next Employee", type="primary", key="kiosk_next"):
            st.session_state.kiosk_result = None
            st.session_state.kiosk_key += 1
            st.rerun()
        return

    picture = st.camera_input(
        "Take a clear photo of your face",
        key=f"kiosk_cam_{st.session_state.kiosk_key}",
    )

    if picture:
        with st.spinner("Checking your face..."):
            st.session_state.kiosk_result = process_kiosk_photo(picture.getvalue())
        st.rerun()


# ============================================================
# DASHBOARD
# ============================================================

def dashboard_page():
    now = now_local()
    today = now.date()
    page_header("Dashboard", now.strftime("%A, %d %B %Y"))

    employees = list_employees(active_only=True)
    week_records = attendance_between(today - timedelta(days=6), today)
    today_key = today.isoformat()
    today_records = [r for r in week_records if str(r.get("work_date"))[:10] == today_key]
    present_ids = {r["employee_id"] for r in today_records}
    late_count = sum(1 for r in today_records if r.get("status") == "late")
    absent = [e for e in employees if e["employee_id"] not in present_ids]

    if st.session_state.role == "admin":
        user = get_user(st.session_state.username)
        if user and verify_password("admin123", user["password_hash"]):
            st.warning(
                "You are still using the default password. "
                "Open Change Password and set a new one."
            )

    html(
        f"""
        <div class="hero">
            <div class="hero-chip">{esc(now.strftime('%d %B %Y'))}</div>
            <div class="hero-title">Welcome, {esc(st.session_state.name or st.session_state.username)}</div>
            <div class="hero-text">Live attendance for {esc(COMPANY_NAME)}.</div>
        </div>
        """
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Active Employees", len(employees), tone="blue")
    with c2:
        metric_card("Present Today", len(present_ids), tone="green")
    with c3:
        metric_card("Late Today", late_count, tone="amber")
    with c4:
        metric_card("Not Yet In", len(absent), tone="slate")

    st.write("")
    main_col, side_col = st.columns([1.7, 1], gap="large")

    with main_col:
        st.subheader("Today's attendance")
        if today_records:
            html(attendance_html_table(today_records))
            if len(today_records) > 60:
                st.caption("Showing the first 60. Open Attendance Reports to see everyone.")
        else:
            st.info("Nobody has clocked in yet today.")

        if absent:
            st.write("")
            with st.expander(f"Employees not yet clocked in ({len(absent)})"):
                show_table(
                    [
                        {"Employee ID": e["employee_id"], "Name": e["name"], "Department": e["department"]}
                        for e in absent
                    ]
                )

    with side_col:
        if wide_button("Register Employee", type="primary", key="dash_enroll"):
            go_to("enroll")
        if wide_button("Attendance Reports", key="dash_reports"):
            go_to("reports")
        st.write("")
        st.subheader("Last 7 days")
        safe_bar_chart(daily_counts(week_records, today))
        st.caption("Green = on time, amber = late.")


# ============================================================
# REGISTER EMPLOYEE
# ============================================================

def enroll_page():
    page_header(
        "Register Employee",
        "Enrol an employee and capture their face for attendance.",
    )

    done = st.session_state.enroll_done
    if done:
        status_banner(
            "success",
            "Registration Successful",
            [
                f"<strong>Name:</strong> {esc(done['name'])}",
                f"<strong>Employee ID:</strong> {esc(done['employee_id'])}",
                f"<strong>Department:</strong> {esc(done['department'])}",
                f"<strong>Photos used:</strong> {done['usable']} of {done['total']}",
            ],
        )
        st.write("")
        if wide_button("Register Another Employee", type="primary", key="enroll_another"):
            st.session_state.enroll_done = None
            st.rerun()
        return

    html(
        """
        <div class="info-card">
            <div class="info-title">Before you start</div>
            <div class="info-text">
                Register employees in person so you know the face matches the
                person. Take at least 5 clear photos: facing the camera, good
                light, only one face in each photo, slightly different angles.
            </div>
        </div>
        """
    )

    c1, c2 = st.columns(2)
    with c1:
        raw_id = st.text_input("Employee ID", placeholder="e.g. RFC-001")
        name = st.text_input("Full name")
    with c2:
        department = st.selectbox("Department", DEPARTMENTS)
        position = st.text_input("Position / job title")

    employee_id = raw_id.strip().upper()
    name = name.strip()

    if not employee_id or not name:
        st.info("Enter the employee ID and full name to start capturing photos.")
        return

    if not re.fullmatch(r"[A-Z0-9][A-Z0-9\-_/]*", employee_id):
        st.error("Employee ID can only contain letters, numbers, - _ and /.")
        return

    if st.session_state.enroll_for != employee_id:
        st.session_state.enroll_images = []
        st.session_state.enroll_for = employee_id

    photos = st.session_state.enroll_images
    existing = get_employee(employee_id)
    if existing:
        st.warning(
            f"{existing['name']} is already registered with this ID. "
            "Registering again will replace their saved face."
        )

    count = len(photos)

    if count < MAX_PHOTOS:
        st.subheader(f"Capture photo {count + 1}")
        picture = st.camera_input(
            "Take a clear photo of the employee's face",
            key=f"enroll_cam_{employee_id}_{count}",
        )
        if picture:
            photos.append(picture.getvalue())
            st.rerun()

    st.progress(min(count / MIN_PHOTOS, 1.0))
    st.write(f"Captured: **{count}** (minimum {MIN_PHOTOS})")

    if photos:
        columns = st.columns(min(len(photos), 8))
        for column, data in zip(columns, photos):
            with column:
                st.image(data, width=90)

        a, b = st.columns(2)
        with a:
            if wide_button("Remove last photo", key="enroll_undo"):
                photos.pop()
                st.rerun()
        with b:
            if wide_button("Clear all photos", key="enroll_clear"):
                st.session_state.enroll_images = []
                st.rerun()

    if count >= MIN_PHOTOS:
        if wide_button("Register Employee", type="primary", key="enroll_submit"):
            with st.spinner("Processing face photos..."):
                vector, usable, total = build_enrollment_embedding(photos)

            if vector is None or usable < MIN_PHOTOS:
                st.error(
                    f"Only {usable} of {total} photos had one clear face. "
                    f"At least {MIN_PHOTOS} are needed. Clear the photos and retake them in better light."
                )
                return

            ids, matrix = load_embeddings()
            if ids:
                distances = np.linalg.norm(matrix - vector, axis=1)
                for index in np.where(distances <= FACE_THRESHOLD)[0]:
                    other = ids[int(index)]
                    if other != employee_id:
                        match = get_employee(other)
                        who = match["name"] if match else other
                        st.error(
                            f"This face already matches {who} ({other}). "
                            "The same person cannot be registered under two IDs."
                        )
                        return

            upsert_employee(employee_id, name, department, position.strip())
            save_embedding(employee_id, vector)

            st.session_state.enroll_done = {
                "name": name,
                "employee_id": employee_id,
                "department": department,
                "usable": usable,
                "total": total,
            }
            st.session_state.enroll_images = []
            st.session_state.enroll_for = None
            st.rerun()


# ============================================================
# EMPLOYEES
# ============================================================

def employees_page():
    page_header("Employees", "Everyone registered in the attendance system.")

    employees = list_employees()
    if not employees:
        st.info("No employees have been registered yet.")
        return

    enrolled_ids = set(load_embeddings()[0])

    c1, c2 = st.columns([2, 1])
    with c1:
        search = st.text_input("Search by name or ID", placeholder="Type to search")
    with c2:
        department = st.selectbox("Department", ["All"] + DEPARTMENTS)

    shown = [
        e for e in employees
        if (department == "All" or e.get("department") == department)
        and (
            not search.strip()
            or search.strip().lower() in e["name"].lower()
            or search.strip().lower() in e["employee_id"].lower()
        )
    ]

    show_table(
        [
            {
                "Employee ID": e["employee_id"],
                "Name": e["name"],
                "Department": e.get("department") or "-",
                "Position": e.get("position") or "-",
                "Status": "Active" if e.get("status") == "active" else "Inactive",
                "Face Enrolled": "Yes" if e["employee_id"] in enrolled_ids else "No",
                "Registered": fmt_date(e.get("registered_at")),
            }
            for e in shown
        ]
    )
    st.caption(f"Showing {len(shown)} of {len(employees)} employees.")

    if st.session_state.role == "admin":
        st.write("")
        with st.container(border=True):
            st.subheader("Activate or deactivate an employee")
            st.caption(
                "A deactivated employee can no longer clock in. "
                "Their past attendance records are kept."
            )
            options = {
                f"{e['name']} ({e['employee_id']}) - {'Active' if e.get('status') == 'active' else 'Inactive'}": e
                for e in employees
            }
            chosen = options[st.selectbox("Employee", list(options.keys()))]
            is_active = chosen.get("status") == "active"
            if wide_button(
                "Deactivate" if is_active else "Reactivate",
                key="employee_toggle",
                type="primary" if not is_active else "secondary",
            ):
                set_employee_status(chosen["employee_id"], "inactive" if is_active else "active")
                st.rerun()


# ============================================================
# REPORTS
# ============================================================

def reports_page():
    page_header("Attendance Reports", "View, export and print attendance records.")

    today = now_local().date()
    tab_today, tab_range = st.tabs(["Today", "Date range"])

    with tab_today:
        records = attendance_between(today, today)
        rows = attendance_rows(records)
        employees = list_employees(active_only=True)
        present_ids = {r["employee_id"] for r in records}

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("Present", len(present_ids), tone="green")
        with c2:
            metric_card("Late", sum(1 for r in records if r.get("status") == "late"), tone="amber")
        with c3:
            metric_card("Still In", sum(1 for r in records if not r.get("clock_out")), tone="blue")
        with c4:
            metric_card("Not Yet In", sum(1 for e in employees if e["employee_id"] not in present_ids), tone="slate")

        st.write("")
        if rows:
            show_table(rows)
            if wide_button("Print today's report", key="print_today"):
                components.html(
                    report_html("Daily Attendance Report", fmt_date(today.isoformat()), rows),
                    height=700,
                    scrolling=True,
                )
        else:
            st.info("Nobody has clocked in yet today.")

    with tab_range:
        c1, c2, c3 = st.columns(3)
        with c1:
            start = st.date_input("From", value=today.replace(day=1), key="rep_from")
        with c2:
            end = st.date_input("To", value=today, key="rep_to")
        with c3:
            department = st.selectbox("Department", ["All"] + DEPARTMENTS, key="rep_dept")

        search = st.text_input("Search by name or employee ID (optional)", key="rep_search")

        if start > end:
            st.error("The start date must not be after the end date.")
            return

        records = attendance_between(start, end, department)
        needle = search.strip().lower()
        if needle:
            records = [
                r for r in records
                if needle in str(r.get("name", "")).lower()
                or needle in str(r.get("employee_id", "")).lower()
            ]
        rows = attendance_rows(records)

        m1, m2, m3 = st.columns(3)
        with m1:
            metric_card("Records", len(records), tone="blue")
        with m2:
            metric_card("On Time", sum(1 for r in records if r.get("status") == "on_time"), tone="green")
        with m3:
            metric_card("Late", sum(1 for r in records if r.get("status") == "late"), tone="amber")

        st.write("")
        if not rows:
            st.info("No attendance records for this selection.")
            return

        show_table(rows)

        subtitle = f"{fmt_date(start.isoformat())} to {fmt_date(end.isoformat())}"
        if department != "All":
            subtitle += f" | {department}"
        if needle:
            subtitle += f" | Search: {search.strip()}"

        a, b = st.columns(2)
        with a:
            wide_download(
                "Download as CSV (Excel)",
                rows_to_csv(rows),
                file_name=f"attendance_{start.isoformat()}_to_{end.isoformat()}.csv",
                mime="text/csv",
                key="download_range",
            )
        with b:
            if wide_button("Print this report", key="print_range"):
                components.html(
                    report_html("Attendance Report", subtitle, rows),
                    height=700,
                    scrolling=True,
                )


# ============================================================
# MANAGE USERS  (admin)
# ============================================================

def users_page():
    page_header("Manage Users", "Staff who can sign in to this system.")

    with st.container(border=True):
        st.subheader("Add a user")
        c1, c2 = st.columns(2)
        with c1:
            name = st.text_input("Full name", key="new_user_name")
            username = st.text_input("Username", key="new_user_username")
            role = st.selectbox(
                "Role",
                list(ROLE_LABELS.keys()),
                format_func=lambda r: ROLE_LABELS[r],
                key="new_user_role",
            )
        with c2:
            password = st.text_input("Password", type="password", key="new_user_pw")
            confirm = st.text_input("Confirm password", type="password", key="new_user_pw2")

        if wide_button("Add user", type="primary", key="add_user"):
            if not name.strip() or not username.strip() or not password:
                st.warning("Please complete all fields.")
            elif not re.fullmatch(r"[A-Za-z0-9._-]+", username.strip()):
                st.error("Username can only contain letters, numbers, dots, dashes and underscores.")
            elif len(password) < MIN_PASSWORD_LENGTH:
                st.error(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
            elif password != confirm:
                st.error("Passwords do not match.")
            elif get_user(username):
                st.error("That username already exists.")
            else:
                create_user(name, username, password, role)
                st.success("User created.")
                st.rerun()

    st.write("")
    users = list_users()
    st.subheader("Current users")
    show_table(
        [
            {
                "Name": u["name"],
                "Username": u["username"],
                "Role": ROLE_LABELS.get(u["role"], u["role"]),
                "Created": fmt_date(u.get("created_at")),
            }
            for u in users
        ]
    )

    st.write("")
    left, right = st.columns(2)

    with left:
        with st.container(border=True):
            st.subheader("Reset a password")
            target = st.selectbox(
                "User", [u["username"] for u in users], key="reset_target"
            )
            new_pw = st.text_input("New password", type="password", key="reset_pw")
            if wide_button("Reset password", key="reset_btn"):
                if len(new_pw) < MIN_PASSWORD_LENGTH:
                    st.error(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
                else:
                    update_password(target, new_pw)
                    st.success(f"Password reset for {target}.")

    with right:
        with st.container(border=True):
            st.subheader("Remove a supervisor or kiosk account")
            supervisors = [u["username"] for u in users if u["role"] in ("supervisor", "kiosk")]
            if not supervisors:
                st.caption("There are no supervisor or kiosk accounts to remove.")
            else:
                victim = st.selectbox("Account", supervisors, key="remove_target")
                sure = st.checkbox("I understand this cannot be undone", key="remove_sure")
                if wide_button("Remove account", key="remove_btn"):
                    if not sure:
                        st.warning("Tick the box to confirm.")
                    else:
                        delete_user(victim)
                        st.success(f"{victim} was removed.")
                        st.rerun()


# ============================================================
# SETTINGS  (admin)
# ============================================================

def settings_page():
    page_header("Settings", "Company working hours used to mark late arrivals.")

    settings = get_settings()

    with st.container(border=True):
        start = st.time_input(
            "Official start time", value=parse_clock(settings.get("work_start"))
        )
        grace = st.number_input(
            "Grace period (minutes)",
            min_value=0,
            max_value=180,
            value=int(settings.get("grace_minutes", 15)),
            help="Employees who clock in within this many minutes after the start time are still on time.",
        )

        limit = datetime.combine(date.today(), start) + timedelta(minutes=int(grace))
        st.caption(
            f"Anyone clocking in after {limit.strftime('%I:%M %p')} is marked Late."
        )

        if wide_button("Save settings", type="primary", key="save_settings"):
            save_settings(
                {"work_start": start.strftime("%H:%M"), "grace_minutes": int(grace)}
            )
            st.success("Settings saved.")

    st.write("")
    html(
        """
        <div class="info-card">
            <div class="info-title">Setting up the gate device</div>
            <div class="info-text">
                Clock-in only works on a device that is signed in to a
                <strong>kiosk account</strong>, so employees cannot clock in
                from home. Create one in <strong>Manage Users</strong> (role:
                Attendance Kiosk), sign in with it once on the gate tablet, and
                leave the page open. Keep that password to yourself. If the
                tablet is restarted, sign in again. If the password leaks,
                reset it in Manage Users.
            </div>
        </div>
        """
    )


# ============================================================
# CHANGE PASSWORD
# ============================================================

def password_page():
    page_header("Change Password", "Choose a new password for your account.")

    with st.container(border=True):
        current = st.text_input("Current password", type="password", key="pw_current")
        new = st.text_input("New password", type="password", key="pw_new")
        confirm = st.text_input("Confirm new password", type="password", key="pw_confirm")

        if wide_button("Update password", type="primary", key="pw_save"):
            user = get_user(st.session_state.username)
            if not user or not verify_password(current, user["password_hash"]):
                st.error("Your current password is not correct.")
            elif len(new) < MIN_PASSWORD_LENGTH:
                st.error(f"New password must be at least {MIN_PASSWORD_LENGTH} characters.")
            elif new != confirm:
                st.error("The new passwords do not match.")
            else:
                update_password(st.session_state.username, new)
                st.success("Password updated.")


# ============================================================
# ROUTER
# ============================================================

PAGES = {
    "dashboard": dashboard_page,
    "enroll": enroll_page,
    "employees": employees_page,
    "reports": reports_page,
    "users": users_page,
    "settings": settings_page,
    "password": password_page,
}


def main():
    if not st.session_state._admin_checked:
        ensure_default_admin()
        st.session_state._admin_checked = True

    track_navigation()
    page = st.session_state.page

    # ----- not signed in: the only thing visible is the login page -----
    if not st.session_state.logged_in:
        login_page()
        return

    # ----- the gate device: a kiosk account can ONLY clock employees in/out -----
    if st.session_state.role == "kiosk":
        st.session_state.page = "kiosk_view"
        kiosk_page()
        return

    # ----- admins and supervisors -----
    show_sidebar()
    mobile_menu()

    if page == "kiosk_view":
        kiosk_page()
        return

    allowed = {p for _, p in MENU.get(st.session_state.role, [])}
    if page not in allowed:
        st.session_state.page = page = "dashboard"

    PAGES[page]()


if __name__ == "__main__":
    main()
