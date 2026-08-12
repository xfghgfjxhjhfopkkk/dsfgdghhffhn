#!/usr/bin/env python3
"""
Bale Channel Forwarder - Personal Account Edition

Based on the original bale-bot-v2 project, but the source side is now a
PERSONAL BALE ACCOUNT instead of a Bot API token.

Flow:
    phone -> OTP -> personal account session
    personal account -> source channels it can access -> target channel

The Bot API is not used for reading source channels.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import aiosqlite
from google import genai
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from bale import BaleClient, auth

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
DB_PATH = os.getenv("DB_PATH", "data/bale_bot.db")
SESSION_FILE = Path(os.getenv("BALE_SESSION_FILE", "data/bale_user_session.json"))
POLL_SECONDS = max(3, int(os.getenv("POLL_SECONDS", "8")))
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("bale-user-account")

STYLES = {
    "formal": "رسمی خبری",
    "simple": "ساده و روان",
    "summary": "خلاصه و کوتاه",
}

app = FastAPI(title="Bale Personal Account Forwarder")

client: Optional[BaleClient] = None
login_transaction: Optional[str] = None
worker_task: Optional[asyncio.Task] = None
forwarding_active = False


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------
def load_token() -> str:
    if not SESSION_FILE.exists():
        return ""
    try:
        data = json.loads(SESSION_FILE.read_text(encoding="utf-8"))
        return str(data.get("access_token", ""))
    except Exception:
        return ""


def save_token(token: str) -> None:
    SESSION_FILE.parent.mkdir(parents=True, exist_ok=True)
    SESSION_FILE.write_text(
        json.dumps({"access_token": token}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    try:
        os.chmod(SESSION_FILE, 0o600)
    except OSError:
        pass


async def get_client() -> BaleClient:
    global client
    if client is not None:
        return client

    token = load_token()
    if not token:
        raise HTTPException(401, "اکانت بله وارد نشده است.")

    client = BaleClient(token)
    await client.__aenter__()
    return client


async def close_client():
    global client
    if client is not None:
        try:
            await client.__aexit__(None, None, None)
        except Exception:
            pass
        client = None


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------
async def init_db():
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS config (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS source_channels (
                channel_id TEXT PRIMARY KEY,
                title TEXT,
                added_at TEXT
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS last_message (
                channel_id TEXT PRIMARY KEY,
                message_id INTEGER
            )
        """)
        await db.execute(
            "INSERT OR IGNORE INTO config(key,value) VALUES('tag','📢 بازنشر شده')"
        )
        await db.execute(
            "INSERT OR IGNORE INTO config(key,value) VALUES('style','formal')"
        )
        await db.commit()


async def get_config(key: str) -> Optional[str]:
    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute(
            "SELECT value FROM config WHERE key=?", (key,)
        ) as cur:
            row = await cur.fetchone()
            return row[0] if row else None


async def set_config(key: str, value: str):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT OR REPLACE INTO config(key,value) VALUES(?,?)",
            (key, value),
        )
        await db.commit()


async def add_source_channel(channel_id: str, title: str):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """INSERT OR REPLACE INTO source_channels
               (channel_id,title,added_at) VALUES(?,?,?)""",
            (channel_id, title, datetime.now().isoformat()),
        )
        await db.commit()


async def remove_source_channel(channel_id: str):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "DELETE FROM source_channels WHERE channel_id=?", (channel_id,)
        )
        await db.execute(
            "DELETE FROM last_message WHERE channel_id=?", (channel_id,)
        )
        await db.commit()


async def get_source_channels():
    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute(
            "SELECT channel_id,title,added_at FROM source_channels ORDER BY rowid"
        ) as cur:
            return await cur.fetchall()


async def get_last_message_id(channel_id: str) -> int:
    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute(
            "SELECT message_id FROM last_message WHERE channel_id=?",
            (channel_id,),
        ) as cur:
            row = await cur.fetchone()
            return int(row[0]) if row else 0


async def set_last_message_id(channel_id: str, message_id: int):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """INSERT OR REPLACE INTO last_message(channel_id,message_id)
               VALUES(?,?)""",
            (channel_id, message_id),
        )
        await db.commit()


# ---------------------------------------------------------------------------
# Gemini
# ---------------------------------------------------------------------------
gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


async def rewrite_text(text: str, style: str) -> str:
    if not text or not text.strip() or not GEMINI_API_KEY:
        return text

    prompt = (
        "متن زیر را با حفظ کامل مفهوم، بدون اضافه‌گویی و با جمله‌بندی متفاوت "
        f"بازنویسی کن. لحن: {STYLES.get(style, STYLES['formal'])}. "
        "فقط متن نهایی را بده:\n\n" + text
    )

    try:
        if gemini_client is None:
            return text
        result = await asyncio.to_thread(
            gemini_client.models.generate_content,
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return result.text.strip() if result and result.text else text
    except Exception as exc:
        logger.warning("Gemini failed: %s", exc)
        return text


# ---------------------------------------------------------------------------
# Forwarding
# ---------------------------------------------------------------------------
def message_id(message) -> int:
    try:
        return int(getattr(message, "id", 0) or 0)
    except Exception:
        return 0


def message_text(message) -> str:
    text = getattr(message, "text", None)
    if text:
        return str(text)
    content = getattr(message, "content", None)
    text = getattr(content, "text", None) if content else None
    return str(text or "")


async def forward_message(
    c: BaleClient,
    source: str,
    target: str,
    message,
    tag: str,
    style: str,
):
    text = message_text(message)
    kind = getattr(getattr(message, "content", None), "kind", None)

    # Text posts can be rewritten and sent as new text.
    if kind == "text" and text:
        rewritten = await rewrite_text(text, style)
        if tag:
            rewritten = f"{rewritten}\n\n{tag}"
        await c.send_message(target, rewritten)
        return

    # Media/files are forwarded intact. This preserves the original media
    # without requiring the bot to be a member of the source channel.
    await c.forward_messages(target, [message], from_=source)


async def process_source(source: str, target: str):
    c = await get_client()
    tag = await get_config("tag") or ""
    style = await get_config("style") or "formal"
    last_id = await get_last_message_id(source)

    messages = await c.get_messages(source, limit=50)
    messages = list(messages or [])
    messages.sort(key=message_id)

    for message in messages:
        mid = message_id(message)
        if mid <= last_id:
            continue

        try:
            await forward_message(c, source, target, message, tag, style)
            await set_last_message_id(source, mid)
            logger.info("Forwarded %s:%s -> %s", source, mid, target)
        except Exception as exc:
            logger.error(
                "Forward failed %s:%s: %s", source, mid, exc
            )
            # Don't advance last_id when sending failed.


async def forwarding_loop():
    global forwarding_active
    logger.info("Personal-account forwarding loop started")

    while forwarding_active:
        try:
            target = await get_config("target_channel")
            sources = await get_source_channels()

            if target and sources:
                for source, _title, _added in sources:
                    try:
                        await process_source(source, target)
                    except Exception as exc:
                        logger.error("Source %s failed: %s", source, exc)

        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.error("Forwarding loop error: %s", exc)

        await asyncio.sleep(POLL_SECONDS)


# ---------------------------------------------------------------------------
# HTTP API - login and control
# ---------------------------------------------------------------------------
class PhoneRequest(BaseModel):
    phone: str


class CodeRequest(BaseModel):
    code: str


class ChannelRequest(BaseModel):
    channel: str


class ValueRequest(BaseModel):
    value: str


def normalize_phone(phone: str) -> int:
    raw = "".join(ch for ch in phone if ch.isdigit())
    if raw.startswith("00"):
        raw = raw[2:]
    if raw.startswith("0"):
        raw = "98" + raw[1:]
    if not raw.startswith("98") or len(raw) < 12:
        raise HTTPException(400, "شماره بله را صحیح وارد کنید.")
    return int(raw)


@app.get("/", response_class=HTMLResponse)
async def home():
    return HTMLResponse(PAGE)


@app.get("/api/status")
async def status():
    logged = bool(load_token())
    account = None

    if logged:
        try:
            c = await get_client()
            me = await c.get_me()
            account = getattr(me, "title", None) or str(me)
        except Exception as exc:
            account = f"خطا: {exc}"

    return {
        "logged_in": logged,
        "account": account,
        "forwarding": forwarding_active,
        "sources": await get_source_channels(),
        "target": await get_config("target_channel"),
        "style": await get_config("style"),
        "tag": await get_config("tag"),
    }


@app.post("/api/login")
async def login(req: PhoneRequest):
    global login_transaction
    phone = normalize_phone(req.phone)

    try:
        session = auth.start_phone_auth(phone)
        login_transaction = session.transaction_hash
        return {"ok": True, "message": "کد ورود ارسال شد."}
    except Exception as exc:
        raise HTTPException(400, f"ارسال کد ورود ناموفق بود: {exc}")


@app.post("/api/verify")
async def verify(req: CodeRequest):
    global login_transaction

    if not login_transaction:
        raise HTTPException(400, "ابتدا شماره را وارد کنید.")

    try:
        result = auth.validate_code(login_transaction, req.code.strip())
        token = getattr(result, "access_token", None)

        if not token and isinstance(result, dict):
            token = result.get("access_token")

        if not token:
            raise RuntimeError(
                "کد تأیید شد ولی access_token دریافت نشد."
            )

        save_token(token)
        await close_client()
        c = await get_client()
        me = await c.get_me()

        return {
            "ok": True,
            "account": getattr(me, "title", None) or str(me),
        }
    except Exception as exc:
        raise HTTPException(400, f"ورود ناموفق بود: {exc}")


@app.post("/api/logout")
async def logout():
    global forwarding_active, login_transaction
    forwarding_active = False
    login_transaction = None
    await close_client()

    if SESSION_FILE.exists():
        SESSION_FILE.unlink()

    return {"ok": True}


@app.get("/api/dialogs")
async def dialogs():
    c = await get_client()
    result = []

    async for dialog in c.iter_dialogs():
        result.append({
            "id": str(getattr(dialog, "id", "")),
            "title": getattr(dialog, "title", "") or "",
            "type": type(dialog).__name__,
        })

    return {"ok": True, "dialogs": result}


@app.post("/api/source")
async def add_source(req: ChannelRequest):
    c = await get_client()
    ref = req.channel.strip()

    if not ref:
        raise HTTPException(400, "کانال مبدأ خالی است.")

    try:
        entity = await c.get_entity(ref)
        title = getattr(entity, "title", None) or ref
        await add_source_channel(ref, title)
        return {"ok": True, "channel": ref, "title": title}
    except Exception as exc:
        raise HTTPException(400, f"کانال قابل دسترسی نیست: {exc}")


@app.delete("/api/source")
async def delete_source(req: ChannelRequest):
    await remove_source_channel(req.channel.strip())
    return {"ok": True}


@app.post("/api/target")
async def set_target(req: ChannelRequest):
    c = await get_client()
    ref = req.channel.strip()

    try:
        entity = await c.get_entity(ref)
        title = getattr(entity, "title", None) or ref
        await set_config("target_channel", ref)
        return {"ok": True, "title": title}
    except Exception as exc:
        raise HTTPException(400, f"کانال مقصد قابل دسترسی نیست: {exc}")


@app.post("/api/style")
async def set_style(req: ValueRequest):
    if req.value not in STYLES:
        raise HTTPException(400, "سبک نامعتبر است.")
    await set_config("style", req.value)
    return {"ok": True}


@app.post("/api/tag")
async def set_tag(req: ValueRequest):
    await set_config("tag", req.value)
    return {"ok": True}


@app.post("/api/start")
async def start():
    global forwarding_active, worker_task

    await get_client()

    if not await get_config("target_channel"):
        raise HTTPException(400, "کانال مقصد را تنظیم کنید.")

    if not await get_source_channels():
        raise HTTPException(400, "حداقل یک کانال مبدأ اضافه کنید.")

    if not forwarding_active:
        forwarding_active = True
        worker_task = asyncio.create_task(forwarding_loop())

    return {"ok": True}


@app.post("/api/stop")
async def stop():
    global forwarding_active
    forwarding_active = False
    return {"ok": True}


# ---------------------------------------------------------------------------
# Startup / shutdown
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def startup():
    await init_db()


@app.on_event("shutdown")
async def shutdown():
    global forwarding_active, worker_task
    forwarding_active = False

    if worker_task:
        worker_task.cancel()
        try:
            await worker_task
        except asyncio.CancelledError:
            pass

    await close_client()


# ---------------------------------------------------------------------------
# Simple Persian web panel
# ---------------------------------------------------------------------------
PAGE = r"""
<!doctype html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bale Account Forwarder</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f4f6f8;font-family:Tahoma,Arial;color:#111;padding:20px}
.card{max-width:720px;margin:auto;background:white;border-radius:18px;padding:22px;box-shadow:0 8px 35px #00000012}
h2{margin:0 0 18px}
input,select,button{width:100%;padding:13px;border-radius:11px;margin:5px 0;font:inherit}
input,select{border:1px solid #ddd;background:#fff}
button{border:0;background:#111;color:#fff;cursor:pointer}
button.danger{background:#a00}
.row{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.section{margin-top:18px;padding-top:18px;border-top:1px solid #eee}
.item{padding:11px;margin:7px 0;background:#f4f4f4;border-radius:10px}
.item button{width:auto;padding:6px 10px;margin-right:8px}
.ok{color:#087b28}.err{color:#b00020}
.hidden{display:none}
small{color:#666}
</style>
</head>
<body>
<div class="card">
<h2>ورود اکانت شخصی بله</h2>
<div id="msg"></div>

<section id="login">
<input id="phone" placeholder="شماره بله، مثال 09123456789">
<button onclick="login()">ارسال کد ورود</button>
<div id="codebox" class="hidden">
<input id="code" placeholder="کد ارسال‌شده">
<button onclick="verify()">تأیید و ورود</button>
</div>
</section>

<section id="panel" class="hidden">
<div id="account"></div>

<div class="section">
<input id="source" placeholder="کانال مبدأ مثل @channel">
<button onclick="addSource()">افزودن کانال مبدأ</button>
<div id="sources"></div>
</div>

<div class="section">
<input id="target" placeholder="کانال مقصد مثل @mychannel">
<button onclick="setTarget()">ذخیره کانال مقصد</button>
</div>

<div class="section">
<select id="style">
<option value="formal">رسمی خبری</option>
<option value="simple">ساده و روان</option>
<option value="summary">خلاصه</option>
</select>
<button onclick="setStyle()">ذخیره سبک بازنویسی</button>

<input id="tag" placeholder="تگ انتهای پست (اختیاری)">
<button onclick="setTag()">ذخیره تگ</button>
</div>

<div class="section row">
<button onclick="start()">شروع بازنشر</button>
<button class="danger" onclick="stop()">توقف</button>
</div>

<div class="section">
<button onclick="logout()">خروج از اکانت</button>
</div>
</section>
</div>

<script>
const $=id=>document.getElementById(id);
function msg(t,err=false){$('msg').innerHTML='<p class="'+(err?'err':'ok')+'">'+t+'</p>'}
async function api(url,opt={}) {
  const r=await fetch(url,{headers:{'Content-Type':'application/json'},...opt});
  const j=await r.json();
  if(!r.ok) throw Error(j.detail||'خطا');
  return j;
}
async function login(){
  try{
    const j=await api('/api/login',{method:'POST',body:JSON.stringify({phone:$('phone').value})});
    $('codebox').classList.remove('hidden'); msg(j.message);
  }catch(e){msg(e.message,true)}
}
async function verify(){
  try{
    const j=await api('/api/verify',{method:'POST',body:JSON.stringify({code:$('code').value})});
    msg('ورود موفق: '+j.account); showPanel();
  }catch(e){msg(e.message,true)}
}
async function status(){
  try{
    const j=await api('/api/status');
    if(j.logged_in) showPanel();
  }catch(e){}
}
function showPanel(){
  $('login').classList.add('hidden');
  $('panel').classList.remove('hidden');
  refresh();
}
async function refresh(){
  const j=await api('/api/status');
  $('account').innerHTML='<b>اکانت:</b> '+(j.account||'وارد شده')+
    ' — '+(j.forwarding?'🟢 در حال بازنشر':'⚪ متوقف');
  $('target').value=j.target||'';
  $('tag').value=j.tag||'';
  $('style').value=j.style||'formal';
  $('sources').innerHTML=j.sources.map(x=>
    '<div class="item">'+x[1]+' <small>'+x[0]+'</small>'+
    ' <button onclick="delSource('+JSON.stringify(x[0])+')">حذف</button></div>'
  ).join('');
}
async function addSource(){
  try{
    const j=await api('/api/source',{method:'POST',body:JSON.stringify({channel:$('source').value})});
    msg('کانال اضافه شد: '+j.title); $('source').value=''; refresh();
  }catch(e){msg(e.message,true)}
}
async function delSource(c){
  await api('/api/source',{method:'DELETE',body:JSON.stringify({channel:c})});
  refresh();
}
async function setTarget(){
  try{
    const j=await api('/api/target',{method:'POST',body:JSON.stringify({channel:$('target').value})});
    msg('مقصد ذخیره شد: '+j.title);
  }catch(e){msg(e.message,true)}
}
async function setStyle(){
  await api('/api/style',{method:'POST',body:JSON.stringify({value:$('style').value})});
  msg('سبک ذخیره شد');
}
async function setTag(){
  await api('/api/tag',{method:'POST',body:JSON.stringify({value:$('tag').value})});
  msg('تگ ذخیره شد');
}
async function start(){
  try{await api('/api/start',{method:'POST'});msg('بازنشر شروع شد');refresh()}
  catch(e){msg(e.message,true)}
}
async function stop(){
  await api('/api/stop',{method:'POST'});msg('بازنشر متوقف شد');refresh()
}
async function logout(){
  await api('/api/logout',{method:'POST'});location.reload()
}
status();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    import uvicorn
    asyncio.run(init_db())
    uvicorn.run(app, host=HOST, port=PORT)
