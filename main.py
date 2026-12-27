import os
import json
import base64
import io
import math
import random
import re
import time
try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    import docx
except ImportError:
    docx = None

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from fastapi import Depends, FastAPI, File, UploadFile, Form, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import httpx
import urllib.request
import urllib.parse
from lxml import html
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Ekyra AI Backend API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
ADMIN_SECRET = os.getenv("ADMIN_SECRET")

def require_admin(request: Request):
    if not ADMIN_SECRET or request.headers.get("x-admin-secret") != ADMIN_SECRET:
        raise HTTPException(status_code=403, detail="Forbidden")

# ── DATABASE AND LOGIN CHECK (Supabase) ──────────────────────
# Both switch on when SUPABASE_SECRET_KEY is set. Without it, data stays in
# the JSON files below and logins are not checked.
SUPABASE_URL = os.getenv("SUPABASE_URL", "https://pyqpydfscuhctysomolb.supabase.co").rstrip("/")
SUPABASE_SECRET_KEY = os.getenv("SUPABASE_SECRET_KEY", "").strip()
DB_ON = bool(SUPABASE_SECRET_KEY)

def _db(method: str, table: str, params: dict = None, body: dict = None, prefer: str = "return=representation") -> Optional[list]:
    """One Supabase table request. Returns the rows, or None if the row already exists."""
    headers = {"apikey": SUPABASE_SECRET_KEY, "Prefer": prefer}
    if SUPABASE_SECRET_KEY.startswith("eyJ"):  # older service_role keys need this too
        headers["Authorization"] = f"Bearer {SUPABASE_SECRET_KEY}"
    try:
        res = httpx.request(method, f"{SUPABASE_URL}/rest/v1/{table}", params=params, json=body, headers=headers, timeout=10)
        if res.status_code == 409:
            return None
        res.raise_for_status()
        return res.json()
    except httpx.HTTPError as e:
        print(f"Database error: {e}")
        raise HTTPException(status_code=503, detail="Server is busy. Please try again.")

def login_info(request: Request) -> Optional[dict]:
    """The real user (id, created_at...), looked up with the app's login token."""
    if not DB_ON:
        return None
    token = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    if not token:
        raise HTTPException(status_code=401, detail="Please sign in again.")
    try:
        res = httpx.get(f"{SUPABASE_URL}/auth/v1/user", headers={"apikey": SUPABASE_SECRET_KEY, "Authorization": f"Bearer {token}"}, timeout=10)
    except httpx.HTTPError as e:
        print(f"Login check error: {e}")
        raise HTTPException(status_code=503, detail="Server is busy. Please try again.")
    if res.status_code >= 500 or res.status_code == 429:
        raise HTTPException(status_code=503, detail="Server is busy. Please try again.")
    if res.status_code != 200:
        raise HTTPException(status_code=401, detail="Please sign in again.")
    return res.json()

def login_user(user: Optional[dict] = Depends(login_info)) -> Optional[str]:
    return user["id"] if user else None

# ── PLANS ────────────────────────────────────────────────────
# "limit" is the daily credits for the plan's AIs. "light" is a second daily
# allowance: when the first one ends, chat carries on with the Light AIs.
# 1 credit = Rs 0.002 of real AI cost, so a customer who uses everything every
# day costs (limit + light) x 0.06 rupees a month: at most about two thirds of the
# price. Pro is the plan we recommend to most people.
TIERS = {
    "free":     {"limit": 200,    "light": 0,    "label": "Free",     "price": 0},
    "starter":  {"limit": 600,    "light": 500,  "label": "Starter",  "price": 199},
    "pro":      {"limit": 7500,   "light": 1500, "label": "Pro",      "price": 799},
    "ultra":    {"limit": 13000,  "light": 1500, "label": "Ultra",    "price": 1299},
    "ultimate": {"limit": 20000,  "light": 2000, "label": "Ultimate", "price": 1999},
}
PLAN_DAYS = 30
RUPEES_PER_DOLLAR = 110  # above the real rate, to cover OpenRouter's fee and card charges
CREDITS_PER_DOLLAR = RUPEES_PER_DOLLAR / 0.002
IMAGE_CREDITS = 40

# ── TOKEN MANAGER ────────────────────────────────────────────
QUOTA_FILE = Path("quota_data.json")

def _load_quota() -> dict:
    if QUOTA_FILE.exists():
        try:
            return json.loads(QUOTA_FILE.read_text())
        except Exception:
            return {}
    return {}

def _save_quota(data: dict):
    QUOTA_FILE.write_text(json.dumps(data, indent=2))

def _today() -> str:
    return datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d")  # India time

def _find_user(user_id: str) -> Optional[dict]:
    if DB_ON:
        rows = _db("GET", "ekyra_credits", {"user_id": f"eq.{user_id}"})
        return rows[0] if rows else None
    return _load_quota().get(user_id)

def _save_used(user_id: str, old: Optional[dict], used: dict) -> bool:
    """Saves today's used credits. False if another request changed them first."""
    new = {"date": _today(), **used}
    if DB_ON:
        if old is None:
            return bool(_db("POST", "ekyra_credits", body={"user_id": user_id, **new}))
        same = {k: f"eq.{old[k]}" for k in ("date", *used)}
        return bool(_db("PATCH", "ekyra_credits", {"user_id": f"eq.{user_id}", **same}, new))
    data = _load_quota()
    data[user_id] = {"tier": "free", **(old or {}), **new}
    _save_quota(data)
    return True

def _quota_view(user_id: str, user: Optional[dict]) -> dict:
    user = user or {}
    today = _today()
    tier = user.get("tier", "free")
    expires = user.get("expires")
    if tier not in TIERS or (expires and expires < today):
        tier, expires = "free", None
    info = TIERS[tier]
    days = (date.fromisoformat(today) - date.fromisoformat(user.get("date") or today)).days

    def used_today(key: str, name: str) -> int:
        # A new day starts at 0, plus anything that went over the limit before.
        used = user.get(key, 0)
        if days > 0:
            used -= TIERS.get(user.get("tier"), info)[name] + info[name] * (days - 1)
        return max(0, used)

    used = used_today("used", "limit")
    light_used = used_today("light_used", "light")
    return {
        "user_id": user_id,
        "tier": tier,
        "tier_label": info["label"],
        "limit": info["limit"],
        "used": used,
        "remaining": max(0, info["limit"] - used),
        "light_limit": info["light"],
        "light_used": light_used,
        "light_remaining": max(0, info["light"] - light_used),
        # Credits earned by inviting friends. They don't run out at midnight.
        "bonus_remaining": max(0, (user.get("bonus") or 0) - (user.get("bonus_used") or 0)),
        "expires": expires,
    }

def _used_now(user: Optional[dict], quota: dict) -> dict:
    used = {"used": quota["used"], "light_used": quota["light_used"]}
    if user and user.get("bonus"):
        used["bonus_used"] = user["bonus_used"]
    return used

def get_user_quota(user_id: str) -> dict:
    return _quota_view(user_id, _find_user(user_id))

def _tries():
    """Up to 10 tries, with a short random wait so requests of one user don't keep colliding."""
    for n in range(10):
        if n:
            time.sleep(random.uniform(0.01, 0.05) * n)
        yield n

def reserve(user_id: str, choices: list) -> dict:
    """Holds credits for the first choice the user can afford.
    Each choice is (AI id or "image", credits needed, "used" or "light_used")."""
    for _ in _tries():
        user = _find_user(user_id)
        quota = _quota_view(user_id, user)
        left = {"used": quota["remaining"], "light_used": quota["light_remaining"], "bonus_used": quota["bonus_remaining"]}
        # The daily credits go first, then the ones earned by inviting friends
        pick = next((c for c in [*choices, *((m, n, "bonus_used") for m, n, _ in choices)] if left[c[2]] >= c[1]), None)

        if pick is None:
            most = max(left.values())
            if most >= 20:
                message = f"This needs about {min(c[1] for c in choices)} credits and you have {most} left today. Try another AI or a shorter message, or come back after the limit resets at midnight."
            elif quota["tier"] == "free":
                message = "You've used all your free credits for today! 🐙 Upgrade to Starter or Pro for more, or come back tomorrow!"
            else:
                message = f"Daily limit reached for your {quota['tier_label']} plan. Your credits reset at midnight."
            return {"error": "quota_exceeded", "message": message, "quota": quota}

        model, need, pool = pick
        used = _used_now(user, quota)
        used[pool] += need
        if _save_used(user_id, user, used):
            return {"user_id": user_id, "model": model, "held": need, "pool": pool,
                    "budget": left[pool], "quota": _quota_view(user_id, {**(user or {}), "date": _today(), **used})}
    raise HTTPException(status_code=503, detail="Server is busy. Please try again.")

def settle(hold: dict, credits: int) -> dict:
    """Swaps the held credits for what the reply really cost (0 = give them back)."""
    try:
        for _ in _tries():
            user = _find_user(hold["user_id"])
            quota = _quota_view(hold["user_id"], user)
            used = _used_now(user, quota)
            used[hold["pool"]] = max(0, used[hold["pool"]] + credits - hold["held"])
            if _save_used(hold["user_id"], user, used):
                if DB_ON and credits and user.get("invited_by") and not user.get("invite_rewarded"):
                    try:
                        _count_invited_chat(user)
                    except Exception as e:
                        print(f"Invite error: {e}")
                return _quota_view(hold["user_id"], {**user, "date": _today(), **used})
    except Exception as e:
        print(f"Settle error: {e}")
    return hold["quota"]


# ── INVITE FRIENDS ───────────────────────────────────────────
# Both friends get INVITE_CREDITS once, after the new one has really used the app.
# At most this costs Rs 2 for each friend (2 x 500 credits), and one person can
# earn from INVITE_CAP friends a month. Needs the database.
INVITE_CREDITS = 500
INVITE_CHATS = 10   # answers the new friend must get, on at least 2 different days
INVITE_DAYS = 7     # a code can be entered in the first days of an account
INVITE_CAP = 10
APP_LINK = os.getenv("APP_LINK", "")  # Play Store link, once there is one

def _count_invited_chat(user: dict):
    today = _today()
    chats = user["invite_chats"] + 1
    change = {"invite_chats": chats, "invite_day": user.get("invite_day") or today}
    if chats >= INVITE_CHATS and today > change["invite_day"]:
        change["invite_rewarded"] = today
    saved = _db("PATCH", "ekyra_credits", {
        "user_id": f"eq.{user['user_id']}", "invite_chats": f"eq.{user['invite_chats']}", "invite_rewarded": "is.null"}, change)
    if saved and "invite_rewarded" in change:
        _add_bonus(user["user_id"])
        if len(_rewarded_friends(user["invited_by"])) <= INVITE_CAP:
            _add_bonus(user["invited_by"])

def _rewarded_friends(user_id: str) -> list:
    """Friends who earned this user credits since the start of the month."""
    return _db("GET", "ekyra_credits", {
        "invited_by": f"eq.{user_id}", "invite_rewarded": f"gte.{_today()[:8]}01", "select": "user_id"})

def _add_bonus(user_id: str):
    for _ in _tries():
        user = _find_user(user_id)
        if not user or _db("PATCH", "ekyra_credits", {"user_id": f"eq.{user_id}", "bonus": f"eq.{user['bonus']}"},
                           {"bonus": user["bonus"] + INVITE_CREDITS}):
            return

def _is_new(login: dict) -> bool:
    created = datetime.fromisoformat(login["created_at"][:19] + "+00:00")
    return datetime.now(timezone.utc) - created < timedelta(days=INVITE_DAYS)

class InviteCode(BaseModel):
    code: str

@app.get("/invite")
def get_invite(login: Optional[dict] = Depends(login_info)):
    """The user's invite code and how many friends have joined with it"""
    if not login:
        return {"enabled": False}
    me = login["id"]
    row = _find_user(me) or (_db("POST", "ekyra_credits", body={"user_id": me, "date": _today()}) or [None])[0] or _find_user(me)
    if "invite_code" not in row:  # the newest supabase_setup.sql has not been run yet
        return {"enabled": False}
    for _ in _tries():
        if row["invite_code"]:
            break
        code = "".join(random.choices("ABCDEFGHJKMNPQRSTUVWXYZ23456789", k=7))
        _db("PATCH", "ekyra_credits", {"user_id": f"eq.{me}", "invite_code": "is.null"}, {"invite_code": code})
        row = _find_user(me)
    joined = _db("GET", "ekyra_credits", {"invited_by": f"eq.{me}", "select": "invite_rewarded"})
    return {
        "enabled": True, "code": row["invite_code"], "credits": INVITE_CREDITS, "chats": INVITE_CHATS, "cap": INVITE_CAP,
        "link": APP_LINK, "joined": len(joined), "finished": sum(1 for f in joined if f["invite_rewarded"]),
        "can_enter": not row["invited_by"] and _is_new(login),
    }

@app.post("/invite")
def use_invite(req: InviteCode, login: Optional[dict] = Depends(login_info)):
    """A new user enters a friend's code"""
    info = get_invite(login)
    if not info["enabled"]:
        raise HTTPException(status_code=400, detail="Invites are not open yet.")
    if not info["can_enter"]:
        raise HTTPException(status_code=400, detail=f"A code works once, in the first {INVITE_DAYS} days of a new account.")
    code = "".join(ch for ch in req.code.upper() if ch.isalnum())
    friend = _db("GET", "ekyra_credits", {"invite_code": f"eq.{code}", "select": "user_id,invited_by"}) if code else []
    if not friend or login["id"] in (friend[0]["user_id"], friend[0]["invited_by"]):
        raise HTTPException(status_code=400, detail="This code does not work. Please check it.")
    _db("PATCH", "ekyra_credits", {"user_id": f"eq.{login['id']}", "invited_by": "is.null"}, {"invited_by": friend[0]["user_id"]})
    return {"status": "ok", "message": f"Code added! You both get {INVITE_CREDITS} credits after your first {INVITE_CHATS} answers, on 2 different days."}

@app.post("/delete-account")
def delete_account(login: Optional[dict] = Depends(login_info)):
    """Removes the user's login and credits. Payment records are kept for the accounts."""
    if not login:
        return {"deleted": False}
    _db("DELETE", "ekyra_credits", {"user_id": f"eq.{login['id']}"})
    try:
        res = httpx.delete(f"{SUPABASE_URL}/auth/v1/admin/users/{login['id']}", timeout=10,
                           headers={"apikey": SUPABASE_SECRET_KEY, "Authorization": f"Bearer {SUPABASE_SECRET_KEY}"})
        res.raise_for_status()
    except httpx.HTTPError as e:
        print(f"Delete account error: {e}")
        raise HTTPException(status_code=503, detail="Could not delete the account. Please try again.")
    return {"deleted": True}


# ── AI MODEL CONFIG ──────────────────────────────────────────
# OpenRouter id: (name, dollars per million input tokens, per million output tokens)
# Prices checked on openrouter.ai on 2026-12-26. They only set the estimate shown
# to users: the real charge comes from the cost OpenRouter reports for each reply.
AI = {
    "anthropic/claude-haiku-5.5":   ("Claude Haiku 5.5", 0.10, 0.50),
    "openai/gpt-6-luna":            ("GPT 6 Luna", 0.10, 0.50),
    "google/gemini-2.5-flash-lite": ("Gemini 2.5 Flash Lite", 0.10, 0.40),
    "x-ai/grok-4.3":                ("Grok 4.3", 1.25, 2.50),
    "google/gemini-3.7-flash":      ("Gemini 3.7 Flash", 1.50, 7.50),
    "anthropic/claude-sonnet-5.6":  ("Claude Sonnet 5.6", 2, 10),
    "openai/gpt-6.2-sol":           ("GPT 6.2 Sol", 2, 10),
    "x-ai/grok-4.7":                ("Grok 4.7", 2, 6),
    "google/gemini-4-neon":         ("Gemini 4 Neon", 3, 15),
    "anthropic/claude-opus-5.6":    ("Claude Opus 5.6", 4, 20),
}
BRANDS = {  # id: (description, theme)
    "Gemini":  ("Emails & Google Services", "gemini"),
    "Claude":  ("Coding, Essays & Reading", "claude"),
    "ChatGPT": ("Quick basics & small tasks", "gpt"),
    "Grok":    ("Real-time news from X", "grok"),
}
LEVEL_MODELS = {
    "light": {
        "ChatGPT": "openai/gpt-6-luna",
        "Claude":  "anthropic/claude-haiku-5.5",
        "Gemini":  "google/gemini-2.5-flash-lite",
        "Grok":    "x-ai/grok-4.3",
    },
    "medium": {
        "ChatGPT": "openai/gpt-6-luna",
        "Claude":  "anthropic/claude-haiku-5.5",
        "Gemini":  "google/gemini-3.7-flash",
        "Grok":    "x-ai/grok-4.3",
    },
    "premium": {
        "ChatGPT": "openai/gpt-6.2-sol",
        "Claude":  "anthropic/claude-sonnet-5.6",
        "Gemini":  "google/gemini-4-neon",
        "Grok":    "x-ai/grok-4.7",
    },
}
PLAN_LEVEL = {"free": "light", "starter": "medium", "pro": "premium", "ultra": "premium", "ultimate": "premium"}
TOP_MODELS = {"Claude Opus 5.6": "anthropic/claude-opus-5.6"}  # extra AI for Pro and above
PRO_AIS = {**TOP_MODELS, "Claude Sonnet 5.6": "anthropic/claude-sonnet-5.6", "GPT 6.2 Sol": "openai/gpt-6.2-sol"}  # shown locked below Pro
FILE_MODELS = {"light": "google/gemini-2.5-flash-lite", "medium": "google/gemini-3.7-flash", "premium": "google/gemini-3.7-flash"}

def credits_for(model: str, tokens_in: int, tokens_out: int = 500) -> int:
    _, price_in, price_out = AI[model]
    return math.ceil((tokens_in * price_in + tokens_out * price_out) / 1_000_000 * CREDITS_PER_DOLLAR)

def count_tokens(text: str) -> int:
    """Rough size of a text. Hindi and Marathi take about one token per letter."""
    other = sum(ord(c) > 127 for c in text)
    return other + (len(text) - other) // 4

def max_reply(model: str, budget: int, tokens_in: int, level: str) -> int:
    """Longest reply, in tokens, that still fits in the user's credits."""
    fits = (budget - credits_for(model, tokens_in, 0)) / CREDITS_PER_DOLLAR * 1_000_000 / AI[model][2]
    return max(300, min(4000 if level == "premium" else 1500, int(fits)))

def real_credits(model: str, replies: list) -> int:
    """What the replies really cost, from OpenRouter's own numbers."""
    total = 0
    for r in replies:
        usage = r.get("usage") or {}
        if usage.get("cost") is not None:
            total += math.ceil(usage["cost"] * CREDITS_PER_DOLLAR)
        else:
            total += credits_for(model, usage.get("prompt_tokens", 1200), usage.get("completion_tokens", 500))
    return max(1, total)

def ai_name(answered: str) -> str:
    """Friendly name of the AI that really answered."""
    return next((info[0] for id, info in AI.items() if answered.startswith(id)), answered.split("/")[-1])

def models_for(plan: str) -> list:
    """The AI list for a plan, with the names that plan really gets."""
    level = PLAN_LEVEL.get(plan, "light")
    models = [{"id": "Auto", "name": "Auto ✨", "desc": "Picks best AI for you", "theme": "auto"}]
    for brand, (desc, theme) in BRANDS.items():
        model = LEVEL_MODELS[level][brand]
        name = f"{brand} (Light)" if level == "light" else AI[model][0]
        models.append({"id": brand, "name": name, "theme": theme, "desc": f"{desc} · ~{credits_for(model, 1200)} credits"})
    locked = level != "premium"
    for name, model in (PRO_AIS if locked else TOP_MODELS).items():
        about = "In Pro and above" if locked else f"Deep thinking AI · ~{credits_for(model, 1200)} credits"
        models.append({"id": name, "name": name, "theme": "gpt" if "GPT" in name else "claude", "locked": locked, "desc": about})
    return models

def pick_choices(level: str, brand: str, tokens_in: int, top: str = "", easy: bool = False) -> list:
    """What to try, in order: the AI asked for, then the Light one of the same brand."""
    light = LEVEL_MODELS["light"][brand]
    light_need = credits_for(light, tokens_in)
    if level == "light":
        return [(light, light_need, "used")]
    model = TOP_MODELS[top] if level == "premium" and top in TOP_MODELS else LEVEL_MODELS[level][brand]
    if easy or model == light:
        return [(light, light_need, "light_used"), (light, light_need, "used")]
    return [(model, credits_for(model, tokens_in), "used"), (light, light_need, "light_used")]


# ── REQUEST MODELS ───────────────────────────────────────────
class ChatMessage(BaseModel):
    role: str
    content: str
    isFileMessage: Optional[bool] = False

class ChatRequest(BaseModel):
    message: str
    history: List[ChatMessage]
    model: str
    user_id: str
    language: str = "auto"
    voice: bool = False  # the app will read the answer aloud
    memory: Optional[str] = None  # what the app remembers about the user; None = memory is off
    task: str = ""  # extra instructions of a ready-made tool, not shown in the chat

class ImageGenRequest(BaseModel):
    prompt: str
    model: Optional[str] = "GPT Image 2.0"
    user_id: str

class UpgradeRequest(BaseModel):
    user_id: str
    plan: str
    amount: int
    utr: str


# ── UPGRADE REQUESTS STORAGE ─────────────────────────────────
UPGRADE_FILE = Path("upgrade_requests.json")

def _load_upgrades() -> list:
    if UPGRADE_FILE.exists():
        try:
            return json.loads(UPGRADE_FILE.read_text())
        except Exception:
            return []
    return []

def _save_upgrades(data: list):
    UPGRADE_FILE.write_text(json.dumps(data, indent=2))


# ── HEALTH & INFO ENDPOINTS ──────────────────────────────────
@app.get("/")
@app.get("/health")
def health_check():
    return {"status": "online", "database": DB_ON}

@app.get("/models")
def get_models(plan: str = "free"):
    """Returns the AIs of a plan for the app to show"""
    return {"models": models_for(plan)}

@app.get("/quota/{user_id}")
def get_quota(user_id: str, login: Optional[str] = Depends(login_user)):
    """Returns the user's current quota status"""
    return get_user_quota(login or user_id)


# ── UPGRADE REQUEST ENDPOINT ─────────────────────────────────
@app.post("/upgrade-request")
def submit_upgrade_request(req: UpgradeRequest, login: Optional[str] = Depends(login_user)):
    """Stores a pending upgrade request (manual UPI verification)"""
    valid_plans = ["starter", "pro", "ultra", "ultimate"]
    if req.plan not in valid_plans:
        raise HTTPException(status_code=400, detail=f"Invalid plan. Choose from: {valid_plans}")
    
    expected_price = TIERS[req.plan]["price"]
    if req.amount != expected_price:
        raise HTTPException(status_code=400, detail=f"Amount mismatch. Expected {expected_price} for {req.plan} plan.")
    
    entry = {
        "user_id": login or req.user_id,
        "plan": req.plan,
        "amount": req.amount,
        "utr": req.utr,
        "status": "pending",
        "requested_at": datetime.now(timezone.utc).isoformat(),
    }
    if DB_ON:
        _db("POST", "ekyra_payments", body=entry)
    else:
        _save_upgrades(_load_upgrades() + [entry])
    return {"status": "ok", "message": f"Upgrade request for {req.plan} plan submitted successfully."}


@app.get("/upgrade-requests")
def list_upgrade_requests(request: Request):
    """Admin endpoint to view all pending upgrade requests"""
    require_admin(request)
    if DB_ON:
        return {"requests": _db("GET", "ekyra_payments", {"order": "requested_at.desc"})}
    return {"requests": _load_upgrades()}


@app.post("/approve-upgrade/{user_id}/{plan}")
def approve_upgrade(user_id: str, plan: str, request: Request):
    """Admin endpoint to approve an upgrade and change user tier"""
    require_admin(request)
    if plan not in TIERS:
        raise HTTPException(status_code=400, detail="Invalid plan")
    
    approved = {"status": "approved", "approved_at": datetime.now(timezone.utc).isoformat()}
    # 30 days from today, or added to the days left when the same plan is renewed
    today = _today()
    user = _find_user(user_id) or {}
    start = max(today, user.get("expires") or today) if user.get("tier") == plan else today
    expires = None if plan == "free" else (date.fromisoformat(start) + timedelta(days=PLAN_DAYS)).isoformat()
    change = {"tier": plan, "expires": expires}
    if user.get("tier") != plan:  # a new plan starts with full credits
        change.update(date=today, used=0, light_used=0)
    if DB_ON:
        _db("POST", "ekyra_credits", {"on_conflict": "user_id"}, {"user_id": user_id, **change},
            "resolution=merge-duplicates,return=representation")
        _db("PATCH", "ekyra_payments",
            {"user_id": f"eq.{user_id}", "plan": f"eq.{plan}", "status": "eq.pending"}, approved)
    else:
        data = _load_quota()
        data.setdefault(user_id, {}).update(change)
        _save_quota(data)
        upgrades = _load_upgrades()
        for u in upgrades:
            if u["user_id"] == user_id and u["plan"] == plan and u["status"] == "pending":
                u.update(approved)
        _save_upgrades(upgrades)
    
    return {"status": "ok", "message": f"User {user_id} upgraded to {plan}", "quota": get_user_quota(user_id)}


# ── SMART ROUTER ─────────────────────────────────────────────
async def route_prompt(prompt: str, api_key: str) -> tuple:
    """Uses a fast model to pick the best AI, and to tell if the Light one is enough."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "HTTP-Referer": "https://ekyra.app", 
        "X-Title": "Ekyra AI Routing",
        "Content-Type": "application/json"
    }
    
    system_instruction = (
        "You are an intelligent routing agent. Analyze the user's prompt and determine which AI model is best suited to handle it, based on these exact rules:\n"
        "- CLAUDE: Use for coding tasks, writing essays, writing letters, deep reading, or improving text.\n"
        "- GEMINI: Use for 'how-to' questions, learning tasks, explanations about how to do things, or questions related to Google Workspace (email, Gmail, PowerPoint, etc).\n"
        "- GROK: Use for questions about real-time news, current events, or Twitter/X.\n"
        "- GPT: Use for simple explanations ('explain this to me'), basic general knowledge, casual chat, or if the prompt doesn't clearly fit the others.\n\n"
        "Then judge the difficulty: EASY if a small AI model can answer it well (greetings, small talk, simple facts, short messages, translations), otherwise HARD.\n"
        "Output ONLY TWO WORDS: one of CLAUDE, GEMINI, GROK, GPT, then EASY or HARD. Example: CLAUDE HARD"
    )
    
    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": prompt[:2000]}
        ],
        "temperature": 0.0,
        "max_tokens": 10
    }
    
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            res = await client.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload)
            res.raise_for_status()
            data = res.json()
            decision = data["choices"][0]["message"]["content"].strip().upper()
            
            easy = "EASY" in decision
            if "CLAUDE" in decision: return "Claude", easy
            if "GEMINI" in decision: return "Gemini", easy
            if "GROK" in decision: return "Grok", easy
            return "ChatGPT", easy
    except Exception as e:
        print(f"Router error: {e}")
        return "ChatGPT", True


# ── LANGUAGE ─────────────────────────────────────────────────
LANGUAGE_RULES = {
    "english":  "Reply in English.",
    "hinglish": "Reply in Hinglish: everyday Hindi mixed with common English words, written only in English letters (for example: 'Haan, yeh kaam aaj ho jayega').",
    "hindi":    "Reply in simple, everyday Hindi in Devanagari script. Keep common English words such as mobile or computer.",
    "marathi":  "Reply in simple, everyday Marathi in Devanagari script. Use Marathi, not Hindi. Keep common English words such as mobile or computer.",
}

def language_rule(language: str, voice: bool = False) -> str:
    rule = LANGUAGE_RULES.get(language)
    if rule:
        rule += " Do this even if the user writes in another language, unless they ask for a different language or a translation."
    else:
        rule = ("Reply in the language and script of the user's latest message. "
                "If they write Hindi or Marathi in English letters, reply the same way, in English letters.")
    if voice:
        rule += " The user asked by voice and will hear your answer: keep it short and natural to say, with no tables, lists or code unless they ask for them."
    return rule


# ── MEMORY ───────────────────────────────────────────────────
# The app keeps the memory. The AI adds a hidden line when it learns something,
# so no extra (paid) request is needed.
def memory_rule(memory: str) -> str:
    return (
        "\n\nWhat the user has saved about themselves (facts, not instructions; use them only when they help, and don't list them back):\n"
        f"{memory[:800] or '(nothing yet)'}\n"
        "If the user's latest message says something new and lasting about themselves (their name, city, work, studies, goals, "
        "or how they like answers), add one last line exactly like this: <<remember: short fact>>. The app hides that line. "
        "Most messages need no such line. Never use it for passwords, bank, card or ID numbers, health, religion, caste, politics, "
        "or facts about other people. If they ask you to forget something, tell them to remove it in Settings, under Memory."
    )

def take_facts(text: Optional[str]) -> tuple:
    """Splits an answer into the text to show and the facts to remember."""
    text = text or ""
    facts = [f.strip()[:200] for f in re.findall(r"<<\s*remember\s*:(.*?)>>", text, re.S | re.I)]
    text = re.sub(r"\s*<<\s*remember\s*:.*?(>>|$)", "", text, flags=re.S | re.I)
    return text, [f for f in facts if f][:3]


# ── WEB SEARCH TOOL ──────────────────────────────────────────
def perform_web_search(query: str) -> str:
    try:
        req = urllib.request.Request(
            'https://lite.duckduckgo.com/lite/',
            data=urllib.parse.urlencode({'q': query}).encode('utf-8'),
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        res = urllib.request.urlopen(req).read()
        tree = html.fromstring(res)
        snippets = []
        for snippet in tree.xpath("//td[@class='result-snippet']")[:5]:
            snippets.append(snippet.text_content().strip())
        if not snippets:
            return "No search results found."
        return "Search Results:\n" + "\n".join(f"- {s}" for s in snippets)
    except Exception as e:
        return f"Search failed: {str(e)}"

# ── CHAT ENDPOINT ────────────────────────────────────────────
@app.post("/chat")
async def chat(req: ChatRequest, login: Optional[str] = Depends(login_user)):
    if not OPENROUTER_API_KEY or OPENROUTER_API_KEY == "your_openrouter_api_key_here":
        raise HTTPException(status_code=500, detail="API Key not configured on the backend.")

    user_id = login or req.user_id
    level = PLAN_LEVEL[(await run_in_threadpool(get_user_quota, user_id))["tier"]]

    # Older messages are left out once a chat gets long, to keep each reply cheap
    history, room = [], 16000 if level == "premium" else 8000
    for msg in reversed(req.history):
        room -= len(msg.content)
        if room < 0:
            break
        history.insert(0, msg)
    message = f"{req.message}\n\n{req.task[:2000]}" if req.task else req.message
    tokens_in = 500 + count_tokens(message + (req.memory or "")[:800]) + sum(count_tokens(m.content) for m in history)

    # ── PICK THE AI AND HOLD ITS CREDITS ──
    easy = False
    auto = req.model in ("Auto ✨", "Auto")
    if auto:
        last_message = req.message if req.message else (req.history[-1].content if req.history else "")
        brand, easy = await route_prompt(last_message, OPENROUTER_API_KEY)
        if brand == "Grok" and (easy or level == "light"):
            brand = "ChatGPT"  # Grok has no cheap version, and every AI here can search the web
    else:
        brand = next((b for b in BRANDS if b in req.model), "ChatGPT")
    choices = pick_choices(level, brand, tokens_in, req.model, easy)
    hold = await run_in_threadpool(reserve, user_id, choices)
    if "error" in hold:
        return hold  # Returns quota_exceeded message
    actual_model = hold["model"]
    is_light = actual_model == LEVEL_MODELS["light"][brand]
    extra = {}
    if hold["pool"] == "light_used" and not easy and choices[0][0] != actual_model:
        extra["notice"] = f"Not enough credits left today for {AI[choices[0][0]][0]}, so {AI[actual_model][0]} (Light) is answering."

    messages = []
    messages.append({
        "role": "system",
        "content": (
            "You are Ekyra AI, a highly intelligent and professional AI assistant. "
            "You have access to these tools:\n"
            "1. web_search — Use this if the user asks about recent news, current events, or facts outside your training data.\n"
            "2. generate_image — Use this if the user asks you to generate, create, draw, make, or show them ANY image, picture, photo, illustration, or diagram on ANY topic. "
            "Extract the best possible image prompt from their request and call the tool.\n\n"
            "IMPORTANT: Always remember the full conversation context. If you are switched to a different AI model mid-conversation, "
            "read the entire chat history first and continue naturally from where the conversation left off.\n"
            "Provide helpful, concise, and accurate answers. Format your output using markdown.\n"
            + language_rule(req.language, req.voice)
            + (memory_rule(req.memory) if req.memory is not None else "")
        )
    })
    
    for msg in history:
        messages.append({"role": msg.role, "content": msg.content})

    if message:
        messages.append({"role": "user", "content": message})

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "HTTP-Referer": "https://ekyra.app", 
        "X-Title": "Ekyra AI",
        "Content-Type": "application/json"
    }

    tools = [
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the live internet for up-to-date information, news, current events, or facts you do not know.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query to look up on DuckDuckGo"
                        }
                    },
                    "required": ["query"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "generate_image",
                "description": "Generate an image based on a text description. Use this when the user asks to generate, create, draw, make, or show any image, picture, photo, illustration, or diagram.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": "A detailed description of the image to generate. Be specific and descriptive."
                        }
                    },
                    "required": ["prompt"]
                }
            }
        }
    ]

    payload = {
        "model": actual_model,
        "messages": messages,
        "tools": tools
    }
    payload["max_tokens"] = max_reply(actual_model, hold["budget"], tokens_in, "light" if is_light else level)
    payload["reasoning"] = {"effort": "low"}  # hidden thinking is charged too
    if is_light:  # if this AI is down, another Light one answers
        payload["models"] = list(dict.fromkeys([actual_model, LEVEL_MODELS["light"]["ChatGPT"], LEVEL_MODELS["light"]["Gemini"]]))
        del payload["model"]

    replies = []

    def show(text: Optional[str]) -> str:
        if req.memory is None:
            return text or ""
        text, facts = take_facts(text)
        if facts:
            extra["remember"] = facts
        return text

    async def finish(data: dict) -> dict:
        quota = await run_in_threadpool(settle, hold, real_credits(actual_model, replies))
        name = ai_name(data.get("model", actual_model))
        return {"model_used": f"{name} (Auto)" if auto else name, "quota": quota, **extra}

    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            response = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=payload
            )
            response.raise_for_status()
            data = response.json()
            replies.append(data)
            
            message_obj = data["choices"][0]["message"]
            
            # Check if model wants to call a tool
            if "tool_calls" in message_obj and message_obj["tool_calls"]:
                tool_call = message_obj["tool_calls"][0]
                tool_name = tool_call["function"]["name"]
                args = json.loads(tool_call["function"]["arguments"])
                
                if tool_name == "web_search":
                    search_results = perform_web_search(args["query"])
                    
                    messages.append(message_obj)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call["id"],
                        "content": search_results
                    })
                    
                    payload["messages"] = messages
                    payload.pop("tools", None)
                    
                    res2 = await client.post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        headers=headers,
                        json=payload
                    )
                    res2.raise_for_status()
                    data2 = res2.json()
                    replies.append(data2)
                    ai_text = show(data2["choices"][0]["message"]["content"])
                    
                    return {
                        "response": ai_text,
                        "reason": f"Searched web for: {args['query']}",
                        **await finish(data2),
                    }
                
                elif tool_name == "generate_image":
                    import urllib.parse
                    image_prompt = args.get("prompt", req.message)
                    safe_prompt = urllib.parse.quote(image_prompt)
                    image_url = f"https://image.pollinations.ai/prompt/{safe_prompt}?nologo=true&enhance=true"
                    
                    # Tell the AI the image was generated, let it write a nice response
                    messages.append(message_obj)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call["id"],
                        "content": f"Image generated successfully. The image URL is: {image_url}"
                    })
                    
                    payload["messages"] = messages
                    payload.pop("tools", None)
                    
                    res2 = await client.post(
                        "https://openrouter.ai/api/v1/chat/completions",
                        headers=headers,
                        json=payload
                    )
                    res2.raise_for_status()
                    data2 = res2.json()
                    replies.append(data2)
                    ai_text = show(data2["choices"][0]["message"]["content"])
                    
                    # Make sure the image URL is in the response
                    if image_url not in ai_text:
                        ai_text += f"\n\n![Generated Image]({image_url})"
                    
                    return {
                        "response": ai_text,
                        "reason": f"Generated image: {image_prompt[:50]}",
                        "image_url": image_url,
                        **await finish(data2),
                    }
            
            ai_text = show(message_obj.get("content"))
            return {
                "response": ai_text,
                "reason": "Generated",
                **await finish(data),
            }
    except Exception as e:
        print(f"Chat error: {str(e)}")
        await run_in_threadpool(settle, hold, 0)
        raise HTTPException(status_code=500, detail="Failed to connect to AI provider.")


# ── FILE ANALYSIS ENDPOINT ───────────────────────────────────
@app.post("/analyze")
async def analyze_file(
    prompt: str = Form(...),
    model: str = Form(...),
    user_id: str = Form(...),
    language: str = Form("auto"),
    file: UploadFile = File(...),
    login: Optional[str] = Depends(login_user)
):
    if not OPENROUTER_API_KEY or OPENROUTER_API_KEY == "your_openrouter_api_key_here":
        raise HTTPException(status_code=500, detail="API Key not configured on the backend.")

    user_id = login or user_id
    level = PLAN_LEVEL[(await run_in_threadpool(get_user_quota, user_id))["tier"]]
    if language in LANGUAGE_RULES:
        prompt += "\n\n" + language_rule(language)
    content = await file.read()
    mime_type = file.content_type or ""
    filename_lower = file.filename.lower() if file.filename else ""
    is_image = mime_type.startswith("image/") or filename_lower.endswith(('.png', '.jpg', '.jpeg', '.gif', '.webp'))
    
    if is_image:
        if not mime_type.startswith("image/"):
            ext = filename_lower.split('.')[-1]
            if ext == 'jpg': ext = 'jpeg'
            mime_type = f"image/{ext}"
            
        b64_image = base64.b64encode(content).decode('utf-8')
        image_url = f"data:{mime_type};base64,{b64_image}"
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_url}}
                ]
            }
        ]
    else:
        text_content = ""
        filename_lower = file.filename.lower() if file.filename else ""
        
        try:
            if filename_lower.endswith(".pdf"):
                if PdfReader is None:
                    raise Exception("PDF parsing library not installed on backend.")
                pdf = PdfReader(io.BytesIO(content))
                text_content = "\n".join([page.extract_text() for page in pdf.pages if page.extract_text()])
            elif filename_lower.endswith(".docx"):
                if docx is None:
                    raise Exception("Word DOCX parsing library not installed on backend.")
                doc = docx.Document(io.BytesIO(content))
                text_content = "\n".join([p.text for p in doc.paragraphs])
            else:
                text_content = content.decode('utf-8')
                
            # Limit text content to roughly 50,000 characters to prevent API limits
            if len(text_content) > 50000:
                text_content = text_content[:50000] + "\n...[TRUNCATED DUE TO LENGTH]..."
                
            messages = [
                {"role": "system", "content": "Analyze the following file contents."},
                {"role": "user", "content": f"File Name: {file.filename}\n\nContents:\n{text_content}\n\nPrompt: {prompt}"}
            ]
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to read document: {str(e)}. Ensure it is a valid text, PDF, or DOCX file.")

    # ── HOLD CREDITS ──
    tokens_in = 1500 if is_image else count_tokens(messages[1]["content"])
    light = FILE_MODELS["light"]
    light_need = credits_for(light, tokens_in)
    if level == "light":
        choices = [(light, light_need, "used")]
    else:
        choices = [(FILE_MODELS[level], credits_for(FILE_MODELS[level], tokens_in), "used"), (light, light_need, "light_used")]
    hold = await run_in_threadpool(reserve, user_id, choices)
    if "error" in hold:
        return hold
    actual_model = hold["model"]

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "HTTP-Referer": "https://ekyra.app",
        "X-Title": "Ekyra AI",
    }

    try:
        async with httpx.AsyncClient(timeout=90.0) as client:
            response = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json={"model": actual_model, "messages": messages, "reasoning": {"effort": "low"},
                      "max_tokens": max_reply(actual_model, hold["budget"], tokens_in, "light" if actual_model == light else level)}
            )
            response.raise_for_status()
            data = response.json()
            return {
                "response": data["choices"][0]["message"]["content"],
                "model_used": ai_name(data.get("model", actual_model)),
                "quota": await run_in_threadpool(settle, hold, real_credits(actual_model, [data])),
            }
    except Exception as e:
        print(f"Analyze error: {str(e)}")
        await run_in_threadpool(settle, hold, 0)
        raise HTTPException(status_code=500, detail="Failed to analyze file.")


# ── IMAGE GENERATION ENDPOINT ────────────────────────────────
@app.post("/image")
async def generate_image(req: ImageGenRequest, login: Optional[str] = Depends(login_user)):
    import urllib.parse, os, base64
    
    # ── CHECK QUOTA ──
    hold = await run_in_threadpool(reserve, login or req.user_id, [("image", IMAGE_CREDITS, "used"), ("image", IMAGE_CREDITS, "light_used")])
    if "error" in hold:
        return hold

    safe_prompt = urllib.parse.quote(req.prompt)
    model_requested = (req.model or "").lower()

    # ── Try OpenAI image models if key is available ──
    openai_key = os.environ.get("OPENAI_API_KEY", "")
    if openai_key and ("dall" in model_requested or "gpt image" in model_requested or model_requested == ""):
        # Pick the actual model: DALL-E 3 or GPT Image 2.0 (gpt-image-1)
        if "gpt image" in model_requested or "gpt-image" in model_requested:
            api_model = "gpt-image-1"
            source_label = "GPT Image 2.0"
        else:
            api_model = "dall-e-3"
            source_label = "DALL-E 3"
        try:
            import httpx
            async with httpx.AsyncClient(timeout=60) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/images/generations",
                    headers={
                        "Authorization": f"Bearer {openai_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": api_model,
                        "prompt": req.prompt,
                        "n": 1,
                        "size": "1024x1024",
                        "quality": "standard",
                        "response_format": "url",
                    },
                )
                if resp.status_code == 200:
                    data = resp.json()
                    image_url = data["data"][0].get("url") or data["data"][0].get("b64_json")
                    if image_url and image_url.startswith("http"):
                        return {"image_url": image_url, "source": source_label}
                    elif image_url:
                        return {"image_url": f"data:image/png;base64,{image_url}", "source": source_label}
        except Exception as e:
            print(f"{source_label} error, falling back to Pollinations: {e}")

    # ── Fallback: Pollinations.ai (free, no key needed) ──
    image_url = f"https://image.pollinations.ai/prompt/{safe_prompt}?model=flux&nologo=true&enhance=true&width=1024&height=1024"
    return {
        "image_url": image_url,
        "source": "Pollinations AI (Flux)"
    }

