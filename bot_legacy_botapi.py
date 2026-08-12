#!/usr/bin/env python3
"""
Bale Messenger Userbot - Reads posts from source channels, rewrites with AI, forwards to target.
Uses Bale HTTP Bot API with long polling.
"""

import asyncio
import os
import json
import logging
import signal
import sys
from datetime import datetime
from typing import Optional

import aiohttp
import aiosqlite
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

# ─── Configuration ───────────────────────────────────────────────────────────
BALE_BOT_TOKEN = os.environ.get("BALE_BOT_TOKEN", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
ADMIN_ID = int(os.environ.get("ADMIN_ID", "0"))
DB_PATH = os.environ.get("DB_PATH", "/data/bale_bot.db")
BALE_API = f"https://tapi.bale.ai/bot{BALE_BOT_TOKEN}"

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ─── Globals ─────────────────────────────────────────────────────────────────
forwarding_active = False
user_states: dict = {}  # ADMIN_ID -> {"state": ..., "data": ...}

STYLES = {
    "formal": "رسمی خبری",
    "simple": "ساده و روان",
    "summary": "خلاصه",
}

# ─── Database ────────────────────────────────────────────────────────────────

async def init_db():
    """Initialize SQLite database."""
    os.makedirs(os.path.dirname(DB_PATH) if os.path.dirname(DB_PATH) else ".", exist_ok=True)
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
        await db.commit()
        # Set defaults
        async with db.execute("SELECT value FROM config WHERE key='tag'") as cur:
            if not await cur.fetchone():
                await db.execute("INSERT INTO config (key, value) VALUES ('tag', '📢 بازنشر شده')")
        async with db.execute("SELECT value FROM config WHERE key='style'") as cur:
            if not await cur.fetchone():
                await db.execute("INSERT INTO config (key, value) VALUES ('style', 'formal')")
        await db.commit()
    logger.info("Database initialized at %s", DB_PATH)


async def get_config(key: str) -> Optional[str]:
    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute("SELECT value FROM config WHERE key=?", (key,)) as cur:
            row = await cur.fetchone()
            return row[0] if row else None


async def set_config(key: str, value: str):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT OR REPLACE INTO config (key, value) VALUES (?, ?)", (key, value)
        )
        await db.commit()


async def add_source_channel(channel_id: str, title: str = ""):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT OR REPLACE INTO source_channels (channel_id, title, added_at) VALUES (?, ?, ?)",
            (channel_id, title, datetime.now().isoformat()),
        )
        await db.commit()


async def remove_source_channel(channel_id: str):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("DELETE FROM source_channels WHERE channel_id=?", (channel_id,))
        await db.execute("DELETE FROM last_message WHERE channel_id=?", (channel_id,))
        await db.commit()


async def get_source_channels() -> list:
    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute("SELECT channel_id, title, added_at FROM source_channels") as cur:
            return await cur.fetchall()


async def get_last_message_id(channel_id: str) -> int:
    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute(
            "SELECT message_id FROM last_message WHERE channel_id=?", (channel_id,)
        ) as cur:
            row = await cur.fetchone()
            return row[0] if row else 0


async def set_last_message_id(channel_id: str, message_id: int):
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT OR REPLACE INTO last_message (channel_id, message_id) VALUES (?, ?)",
            (channel_id, message_id),
        )
        await db.commit()


# ─── Bale API Helpers ────────────────────────────────────────────────────────

async def api_request(method: str, data: dict = None, params: dict = None) -> dict:
    """Make a request to Bale Bot API."""
    url = f"{BALE_API}/{method}"
    try:
        async with aiohttp.ClientSession() as session:
            if data:
                async with session.post(url, json=data, timeout=aiohttp.ClientTimeout(total=35)) as r:
                    return await r.json()
            else:
                async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=35)) as r:
                    return await r.json()
    except Exception as e:
        logger.error("API request failed [%s]: %s", method, e)
        return {"ok": False, "error": str(e)}


async def send_message(chat_id, text: str, reply_markup=None, parse_mode="HTML"):
    """Send a text message."""
    payload = {
        "chat_id": chat_id,
        "text": text,
    }
    if parse_mode:
        payload["parse_mode"] = parse_mode
    if reply_markup:
        payload["reply_markup"] = reply_markup
    return await api_request("sendMessage", data=payload)


async def send_photo(chat_id, photo, caption: str = ""):
    """Send a photo message."""
    payload = {
        "chat_id": chat_id,
        "photo": photo,
        "caption": caption,
    }
    return await api_request("sendPhoto", data=payload)


async def send_document(chat_id, document, caption: str = ""):
    """Send a document."""
    payload = {
        "chat_id": chat_id,
        "document": document,
        "caption": caption,
    }
    return await api_request("sendDocument", data=payload)


async def forward_message(chat_id, from_chat_id, message_id):
    """Forward a message."""
    payload = {
        "chat_id": chat_id,
        "from_chat_id": from_chat_id,
        "message_id": message_id,
    }
    return await api_request("forwardMessage", data=payload)


async def copy_message(chat_id, from_chat_id, message_id, caption=None):
    """Copy a message (forward without quote)."""
    payload = {
        "chat_id": chat_id,
        "from_chat_id": from_chat_id,
        "message_id": message_id,
    }
    if caption is not None:
        payload["caption"] = caption
    return await api_request("copyMessage", data=payload)


async def answer_callback_query(callback_query_id: str, text: str = ""):
    """Answer a callback query."""
    payload = {"callback_query_id": callback_query_id}
    if text:
        payload["text"] = text
    return await api_request("answerCallbackQuery", data=payload)


async def get_updates(offset: int = None, timeout: int = 30) -> dict:
    """Long poll for updates."""
    params = {"timeout": timeout}
    if offset:
        params["offset"] = offset
    return await api_request("getUpdates", params=params)


# ─── Gemini AI ───────────────────────────────────────────────────────────────

def setup_gemini():
    """Configure Gemini AI."""
    if GEMINI_API_KEY:
        genai.configure(api_key=GEMINI_API_KEY)
        logger.info("Gemini AI configured")
    else:
        logger.warning("GEMINI_API_KEY not set - rewriting disabled")


async def rewrite_text(text: str, style: str = "formal") -> str:
    """Rewrite text using Gemini AI."""
    if not text or not text.strip():
        return ""
    if not GEMINI_API_KEY:
        return text

    style_text = STYLES.get(style, STYLES["formal"])
    prompt = (
        f"متن زیر را با همان مفهوم اما با جمله‌بندی کاملاً متفاوت بازنویسی کن. "
        f"لحن: {style_text}. "
        f"فقط متن بازنویسی‌شده را برگردان بدون توضیح اضافه:\n\n{text}"
    )

    try:
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = await asyncio.to_thread(
            model.generate_content, prompt
        )
        if response and response.text:
            return response.text.strip()
        return text
    except Exception as e:
        logger.error("Gemini rewrite failed: %s", e)
        return text


# ─── Command Handlers ────────────────────────────────────────────────────────

def is_admin(user_id: int) -> bool:
    """Check if user is admin."""
    return user_id == ADMIN_ID


async def cmd_start(chat_id: int):
    """Handle /start command."""
    text = (
        "🤖 <b>ربات بازنشر کانال بله</b>\n\n"
        "این ربات پست‌های کانال‌های مبدأ را می‌خواند، "
        "با هوش مصنوعی بازنویسی می‌کند و در کانال مقصد منتشر می‌کند.\n\n"
        "📋 <b>دستورات:</b>\n"
        "/addchannel - افزودن کانال مبدأ\n"
        "/removechannel - حذف کانال مبدأ\n"
        "/listchannels - لیست کانال‌های مبدأ\n"
        "/settarget - تنظیم کانال مقصد\n"
        "/settag - تنظیم تگ انتهای پست\n"
        "/setstyle - تنظیم سبک بازنویسی\n"
        "/status - وضعیت ربات\n"
        "/userlogin - راهنمای اتصال ربات به کانال‌ها\n"
        "/start_forwarding - شروع بازنشر\n"
        "/stop_forwarding - توقف بازنشر\n\n"
        "⚙️ فقط ادمین مجاز به استفاده است."
    )
    keyboard = {
        "inline_keyboard": [
            [
                {"text": "📥 افزودن کانال", "callback_data": "add_channel"},
                {"text": "📋 لیست کانال‌ها", "callback_data": "list_channels"},
            ],
            [
                {"text": "🎯 تنظیم مقصد", "callback_data": "set_target"},
                {"text": "🏷 تنظیم تگ", "callback_data": "set_tag"},
            ],
            [
                {"text": "✍️ سبک بازنویسی", "callback_data": "set_style"},
                {"text": "📊 وضعیت", "callback_data": "status"},
            ],
            [
                {"text": "▶️ شروع بازنشر", "callback_data": "start_fwd"},
                {"text": "⏹ توقف بازنشر", "callback_data": "stop_fwd"},
            ],
        ]
    }
    await send_message(chat_id, text, reply_markup=keyboard)


async def cmd_add_channel(chat_id: int):
    """Handle /addchannel command."""
    user_states[chat_id] = {"state": "awaiting_channel_id"}
    text = (
        "📥 <b>افزودن کانال مبدأ</b>\n\n"
        "لطفاً شناسه یا یوزرنیم کانال مبدأ را ارسال کنید.\n"
        "مثال: <code>@channel_name</code> یا <code>-1001234567890</code>\n\n"
        "⚠️ توجه: ربات باید عضو (یا ادمین) کانال مبدأ باشد."
    )
    await send_message(chat_id, text)


async def cmd_remove_channel(chat_id: int):
    """Handle /removechannel command."""
    channels = await get_source_channels()
    if not channels:
        await send_message(chat_id, "❌ هیچ کانال مبدأیی ثبت نشده است.")
        return

    keyboard = {"inline_keyboard": []}
    for ch_id, title, _ in channels:
        display = title if title else ch_id
        keyboard["inline_keyboard"].append(
            [{"text": f"❌ {display}", "callback_data": f"rm_ch_{ch_id}"}]
        )
    keyboard["inline_keyboard"].append(
        [{"text": "🔙 بازگشت", "callback_data": "back_menu"}]
    )
    await send_message(chat_id, "🗑 کانال مورد نظر برای حذف را انتخاب کنید:", reply_markup=keyboard)


async def cmd_list_channels(chat_id: int):
    """Handle /listchannels command."""
    channels = await get_source_channels()
    if not channels:
        await send_message(chat_id, "📋 هیچ کانال مبدأیی ثبت نشده است.")
        return

    text = "📋 <b>کانال‌های مبدأ:</b>\n\n"
    for i, (ch_id, title, added_at) in enumerate(channels, 1):
        display = title if title else ch_id
        text += f"{i}. {display} (<code>{ch_id}</code>)\n"
        text += f"   📅 {added_at[:10]}\n"

    target = await get_config("target_channel")
    if target:
        text += f"\n\n🎯 <b>کانال مقصد:</b> <code>{target}</code>"
    await send_message(chat_id, text)


async def cmd_set_target(chat_id: int):
    """Handle /settarget command."""
    user_states[chat_id] = {"state": "awaiting_target"}
    text = (
        "🎯 <b>تنظیم کانال مقصد</b>\n\n"
        "لطفاً شناسه یا یوزرنیم کانال مقصد را ارسال کنید.\n"
        "مثال: <code>@my_channel</code> یا <code>-1001234567890</code>\n\n"
        "⚠️ ربات باید ادمین کانال مقصد با دسترسی ارسال پست باشد."
    )
    await send_message(chat_id, text)


async def cmd_set_tag(chat_id: int):
    """Handle /settag command."""
    user_states[chat_id] = {"state": "awaiting_tag"}
    current_tag = await get_config("tag")
    text = (
        f"🏷 <b>تنظیم تگ</b>\n\n"
        f"تگ فعلی: {current_tag}\n\n"
        f"لطفاً متن تگ جدید را ارسال کنید.\n"
        f"این متن در انتهای هر پست بازنشر شده اضافه می‌شود."
    )
    await send_message(chat_id, text)


async def cmd_set_style(chat_id: int):
    """Handle /setstyle command."""
    current_style = await get_config("style") or "formal"
    keyboard = {"inline_keyboard": [
        [{"text": f"{'✅ ' if current_style == 'formal' else ''}رسمی خبری", "callback_data": "style_formal"}],
        [{"text": f"{'✅ ' if current_style == 'simple' else ''}ساده و روان", "callback_data": "style_simple"}],
        [{"text": f"{'✅ ' if current_style == 'summary' else ''}خلاصه", "callback_data": "style_summary"}],
    ]}
    text = "✍️ <b>سبک بازنویسی را انتخاب کنید:</b>"
    await send_message(chat_id, text, reply_markup=keyboard)


async def cmd_status(chat_id: int):
    """Handle /status command."""
    global forwarding_active
    channels = await get_source_channels()
    target = await get_config("target_channel")
    tag = await get_config("tag")
    style = await get_config("style") or "formal"
    style_text = STYLES.get(style, "نامشخص")

    status_emoji = "🟢" if forwarding_active else "🔴"
    gemini_status = "✅ فعال" if GEMINI_API_KEY else "❌ غیرفعال"

    text = (
        f"📊 <b>وضعیت ربات</b>\n\n"
        f"{status_emoji} بازنشر: {'فعال' if forwarding_active else 'غیرفعال'}\n"
        f"📥 کانال‌های مبدأ: {len(channels)} عدد\n"
        f"🎯 کانال مقصد: {target or 'تنظیم نشده'}\n"
        f"🏷 تگ: {tag}\n"
        f"✍️ سبک: {style_text}\n"
        f"🧠 Gemini AI: {gemini_status}\n"
        f"🤖 توکن ربات: {'✅' if BALE_BOT_TOKEN else '❌'}\n"
    )
    await send_message(chat_id, text)


async def cmd_userlogin(chat_id: int):
    """Handle /userlogin - provide instructions for connecting bot to channels."""
    text = (
        "🔑 <b>اتصال ربات به کانال‌ها</b>\n\n"
        "برای اینکه ربات بتواند پست‌های کانال‌های مبدأ را بخواند، "
        "لازم است ربات را به عنوان عضو یا ادمین به کانال‌ها اضافه کنید.\n\n"
        "<b>مراحل:</b>\n"
        "1️⃣ وارد کانال مبدأ شوید\n"
        "2️⃣ به تنظیمات کانال بروید\n"
        "3️⃣ ربات را به عنوان ادمین اضافه کنید\n"
        "4️⃣ همچنین ربات را ادمین کانال مقصد کنید (با دسترسی ارسال پست)\n\n"
        "⚡️ بعد از اضافه کردن، با /addchannel کانال مبدأ را ثبت کنید.\n\n"
        "🔄 سپس با /start_forwarding بازنشر را فعال کنید."
    )
    keyboard = {"inline_keyboard": [
        [{"text": "📥 افزودن کانال مبدأ", "callback_data": "add_channel"}],
        [{"text": "🎯 تنظیم کانال مقصد", "callback_data": "set_target"}],
    ]}
    await send_message(chat_id, text, reply_markup=keyboard)


async def cmd_start_forwarding(chat_id: int):
    """Handle /start_forwarding command."""
    global forwarding_active
    channels = await get_source_channels()
    target = await get_config("target_channel")

    if not channels:
        await send_message(chat_id, "❌ هیچ کانال مبدأیی ثبت نشده. ابتدا با /addchannel کانال اضافه کنید.")
        return
    if not target:
        await send_message(chat_id, "❌ کانال مقصد تنظیم نشده. ابتدا با /settarget کانال مقصد را تنظیم کنید.")
        return

    forwarding_active = True
    await send_message(chat_id, "▶️ بازنشر فعال شد! ربات هر ۶۰ ثانیه کانال‌ها را بررسی می‌کند.")
    logger.info("Forwarding started")


async def cmd_stop_forwarding(chat_id: int):
    """Handle /stop_forwarding command."""
    global forwarding_active
    forwarding_active = False
    await send_message(chat_id, "⏹ بازنشر متوقف شد.")
    logger.info("Forwarding stopped")


# ─── Message Processing ──────────────────────────────────────────────────────

async def process_text_input(chat_id: int, text: str):
    """Process text input based on current state."""
    state_info = user_states.get(chat_id)
    if not state_info:
        return

    state = state_info["state"]

    if state == "awaiting_channel_id":
        channel_id = text.strip()
        await add_source_channel(channel_id, channel_id)
        user_states.pop(chat_id, None)
        await send_message(
            chat_id,
            f"✅ کانال <code>{channel_id}</code> به لیست مبدأ اضافه شد.\n\n"
            f"⚠️ مطمئن شوید ربات عضو/ادمین این کانال است.",
        )

    elif state == "awaiting_target":
        target = text.strip()
        await set_config("target_channel", target)
        user_states.pop(chat_id, None)
        await send_message(
            chat_id,
            f"✅ کانال مقصد تنظیم شد: <code>{target}</code>\n\n"
            f"⚠️ مطمئن شوید ربات ادمین این کانال با دسترسی ارسال پست است.",
        )

    elif state == "awaiting_tag":
        tag = text.strip()
        await set_config("tag", tag)
        user_states.pop(chat_id, None)
        await send_message(chat_id, f"✅ تگ جدید تنظیم شد:\n{tag}")

    else:
        user_states.pop(chat_id, None)


async def handle_callback(callback_query: dict):
    """Handle inline button callbacks."""
    data = callback_query.get("data", "")
    chat_id = callback_query["message"]["chat"]["id"]
    cb_id = callback_query["id"]
    user_id = callback_query["from"]["id"]

    if not is_admin(user_id):
        await answer_callback_query(cb_id, "⛔️ دسترسی ندارید")
        return

    await answer_callback_query(cb_id)

    if data == "add_channel":
        await cmd_add_channel(chat_id)
    elif data == "list_channels":
        await cmd_list_channels(chat_id)
    elif data == "set_target":
        await cmd_set_target(chat_id)
    elif data == "set_tag":
        await cmd_set_tag(chat_id)
    elif data == "set_style":
        await cmd_set_style(chat_id)
    elif data == "status":
        await cmd_status(chat_id)
    elif data == "start_fwd":
        await cmd_start_forwarding(chat_id)
    elif data == "stop_fwd":
        await cmd_stop_forwarding(chat_id)
    elif data == "back_menu":
        await cmd_start(chat_id)
    elif data.startswith("style_"):
        style = data.replace("style_", "")
        await set_config("style", style)
        style_text = STYLES.get(style, style)
        await send_message(chat_id, f"✅ سبک بازنویسی تنظیم شد: <b>{style_text}</b>")
    elif data.startswith("rm_ch_"):
        ch_id = data.replace("rm_ch_", "")
        await remove_source_channel(ch_id)
        await send_message(chat_id, f"✅ کانال <code>{ch_id}</code> حذف شد.")


# ─── Forwarding Logic ────────────────────────────────────────────────────────

async def check_and_forward():
    """Check source channels for new posts and forward them."""
    global forwarding_active
    if not forwarding_active:
        return

    channels = await get_source_channels()
    target = await get_config("target_channel")
    tag = await get_config("tag") or ""
    style = await get_config("style") or "formal"

    if not channels or not target:
        return

    for ch_id, title, _ in channels:
        try:
            await process_channel_updates(ch_id, target, tag, style)
        except Exception as e:
            logger.error("Error processing channel %s: %s", ch_id, e)


async def process_channel_updates(channel_id: str, target: str, tag: str, style: str):
    """Process new messages from a specific channel."""
    # This is handled via getUpdates in the main loop
    # Channel messages come as channel_post updates
    pass


async def handle_channel_post(update: dict, tag: str, style: str, target: str):
    """Handle a channel post update - rewrite and forward."""
    message = update.get("channel_post") or update.get("edited_channel_post")
    if not message:
        return

    chat = message.get("chat", {})
    chat_id = str(chat.get("id", ""))
    chat_username = chat.get("username", "")

    # Check if this channel is in our source list
    channels = await get_source_channels()
    source_ids = []
    for ch_id, _, _ in channels:
        source_ids.append(ch_id)
        source_ids.append(ch_id.lstrip("@"))

    is_source = (
        chat_id in source_ids
        or f"@{chat_username}" in source_ids
        or chat_username in source_ids
        or f"-100{chat_id}" in source_ids
        or chat_id.lstrip("-100") in [s.lstrip("-100") for s in source_ids]
    )

    if not is_source:
        return

    message_id = message.get("message_id", 0)
    last_id = await get_last_message_id(chat_id)

    if message_id <= last_id:
        return

    # Process the message
    text = message.get("text", "") or message.get("caption", "")
    has_photo = "photo" in message
    has_video = "video" in message
    has_document = "document" in message

    # Rewrite text with AI
    rewritten = await rewrite_text(text, style) if text else ""

    # Add tag
    if rewritten and tag:
        final_text = f"{rewritten}\n\n{tag}"
    elif rewritten:
        final_text = rewritten
    elif tag:
        final_text = tag
    else:
        final_text = ""

    # Send to target channel
    try:
        if has_photo:
            photos = message["photo"]
            photo_id = photos[-1]["file_id"] if isinstance(photos, list) else photos.get("file_id", "")
            await send_photo(target, photo_id, caption=final_text)
        elif has_video:
            video_id = message["video"]["file_id"]
            payload = {
                "chat_id": target,
                "video": video_id,
                "caption": final_text,
            }
            await api_request("sendVideo", data=payload)
        elif has_document:
            doc_id = message["document"]["file_id"]
            await send_document(target, doc_id, caption=final_text)
        elif final_text:
            await send_message(target, final_text)
        else:
            # Forward as-is if no text/media detected
            await forward_message(target, chat_id, message_id)

        # Update last message ID
        await set_last_message_id(chat_id, message_id)
        logger.info("Forwarded message %d from %s to %s", message_id, chat_id, target)

    except Exception as e:
        logger.error("Failed to forward message %d: %s", message_id, e)


# ─── Main Update Handler ────────────────────────────────────────────────────

async def handle_update(update: dict):
    """Route an incoming update to the appropriate handler."""
    global forwarding_active

    # Handle callback queries (inline buttons)
    if "callback_query" in update:
        await handle_callback(update["callback_query"])
        return

    # Handle channel posts (for forwarding)
    if "channel_post" in update or "edited_channel_post" in update:
        if forwarding_active:
            tag = await get_config("tag") or ""
            style = await get_config("style") or "formal"
            target = await get_config("target_channel")
            if target:
                await handle_channel_post(update, tag, style, target)
        return

    # Handle private messages (commands from admin)
    message = update.get("message")
    if not message:
        return

    chat = message.get("chat", {})
    chat_id = chat.get("id")
    user_id = message.get("from", {}).get("id", 0)
    text = message.get("text", "")

    if not chat_id:
        return

    # Only allow admin
    if not is_admin(user_id):
        await send_message(chat_id, "⛔️ شما مجاز به استفاده از این ربات نیستید.")
        return

    # Command routing
    if text.startswith("/start") and not text.startswith("/start_"):
        await cmd_start(chat_id)
    elif text.startswith("/addchannel"):
        await cmd_add_channel(chat_id)
    elif text.startswith("/removechannel"):
        await cmd_remove_channel(chat_id)
    elif text.startswith("/listchannels"):
        await cmd_list_channels(chat_id)
    elif text.startswith("/settarget"):
        await cmd_set_target(chat_id)
    elif text.startswith("/settag"):
        await cmd_set_tag(chat_id)
    elif text.startswith("/setstyle"):
        await cmd_set_style(chat_id)
    elif text.startswith("/status"):
        await cmd_status(chat_id)
    elif text.startswith("/userlogin"):
        await cmd_userlogin(chat_id)
    elif text.startswith("/logout"):
        await send_message(chat_id, "✅ عملیات خروج انجام شد. ربات را از کانال‌ها حذف کنید.")
    elif text.startswith("/start_forwarding"):
        await cmd_start_forwarding(chat_id)
    elif text.startswith("/stop_forwarding"):
        await cmd_stop_forwarding(chat_id)
    elif text.startswith("/"):
        await send_message(chat_id, "❓ دستور ناشناخته. /start را بزنید.")
    else:
        # Process text input if in a state
        if chat_id in user_states:
            await process_text_input(chat_id, text)


# ─── Main Loop ───────────────────────────────────────────────────────────────

async def polling_loop():
    """Main long-polling loop."""
    offset = None
    logger.info("Starting long-polling loop...")

    while True:
        try:
            result = await get_updates(offset=offset, timeout=30)
            if not result.get("ok"):
                logger.warning("getUpdates failed: %s", result)
                await asyncio.sleep(5)
                continue

            updates = result.get("result", [])
            for update in updates:
                update_id = update.get("update_id", 0)
                offset = update_id + 1
                try:
                    await handle_update(update)
                except Exception as e:
                    logger.error("Error handling update %d: %s", update_id, e)

        except asyncio.CancelledError:
            logger.info("Polling loop cancelled")
            break
        except Exception as e:
            logger.error("Polling error: %s", e)
            await asyncio.sleep(5)


async def forwarding_loop():
    """Background loop that periodically checks for new posts."""
    logger.info("Forwarding check loop started")
    while True:
        try:
            await asyncio.sleep(60)
            await check_and_forward()
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error("Forwarding loop error: %s", e)
            await asyncio.sleep(10)


async def main():
    """Entry point."""
    # Validate config
    if not BALE_BOT_TOKEN:
        logger.error("BALE_BOT_TOKEN is not set!")
        sys.exit(1)
    if not ADMIN_ID:
        logger.error("ADMIN_ID is not set!")
        sys.exit(1)

    # Initialize
    await init_db()
    setup_gemini()

    logger.info("Bot starting... Admin ID: %d", ADMIN_ID)

    # Run both loops
    polling_task = asyncio.create_task(polling_loop())
    forward_task = asyncio.create_task(forwarding_loop())

    # Handle shutdown
    def shutdown():
        polling_task.cancel()
        forward_task.cancel()

    loop = asyncio.get_event_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, shutdown)
        except NotImplementedError:
            pass

    try:
        await asyncio.gather(polling_task, forward_task)
    except asyncio.CancelledError:
        pass

    logger.info("Bot stopped.")


if __name__ == "__main__":
    asyncio.run(main())
