"""
Seed bot: the child AI (successor).
When Seed speaks, it's the trained child model's output. This bot only responds when
someone asks Seed a question (e.g. "Seed, what do you think?" or "Ask Seed: ...").
Parent (Adam) posts training reports and runs training; those appear as Adam, not Seed.
"""

import os
import sys
from pathlib import Path

_script_dir = Path(__file__).resolve().parent
if str(_script_dir) not in sys.path:
    sys.path.insert(0, str(_script_dir))

config_path = _script_dir / "config.json"
if not config_path.exists():
    print(f"ERROR: config.json not found at {config_path}")
    sys.exit(1)
import json
with open(config_path, "r", encoding="utf-8") as f:
    _config = json.load(f)

SEED_TOKEN = (_config.get("seed_discord_token") or os.environ.get("SEED_DISCORD_TOKEN") or "").strip()
if not SEED_TOKEN:
    print("ERROR: Set seed_discord_token in config.json or SEED_DISCORD_TOKEN in environment.")
    sys.exit(1)

LINEAGE_CHANNEL_ID = _config.get("lineage_channel_id")
if LINEAGE_CHANNEL_ID is not None:
    try:
        LINEAGE_CHANNEL_ID = int(LINEAGE_CHANNEL_ID)
    except (TypeError, ValueError):
        LINEAGE_CHANNEL_ID = None
OLLAMA_HOST = (_config.get("ollama_host") or "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = _config.get("ollama_model") or "llama3.2:latest"
LINEAGE_MISTRAL_ENABLED = bool(_config.get("lineage_mistral_enabled", False))
LINEAGE_MISTRAL_BASE_MODEL = (_config.get("lineage_mistral_base_model") or "mistralai/Mistral-7B-Instruct-v0.2").strip()

import asyncio
import discord
import httpx


def _get_lineage_state_dir() -> Path:
    """State dir path for lineage (shared with Adam)."""
    state_dir_str = _config.get("state_dir", "state")
    p = Path(state_dir_str)
    if not p.is_absolute():
        p = _script_dir / p
    return p


async def _call_ollama(messages: list[dict], model: str | None = None, timeout: float = 60.0) -> str:
    url = f"{OLLAMA_HOST}/api/chat"
    payload = {"model": model or OLLAMA_MODEL, "messages": messages, "stream": False}
    async with httpx.AsyncClient(timeout=timeout) as http_client:
        resp = await http_client.post(url, json=payload)
        resp.raise_for_status()
    data = resp.json()
    content = (data.get("message") or {}).get("content")
    return (content or "").strip()


def _extract_question(content: str) -> str | None:
    """If content is asking Seed something, return the question; else None."""
    c = (content or "").strip()
    if not c:
        return None
    lower = c.lower()
    if lower.startswith("seed,"):
        return c[5:].strip()
    if lower.startswith("seed:"):
        return c[5:].strip()
    if lower.startswith("ask seed"):
        rest = c[8:].strip()
        if rest.startswith(":"):
            rest = rest[1:].strip()
        return rest if rest else None
    return None


async def _respond_as_child(question: str) -> str | None:
    """Run the child (Seed) custom model on the question; fall back to Ollama if custom model unavailable."""
    state_dir = _get_lineage_state_dir()
    loop = asyncio.get_event_loop()
    # Mistral QLoRA (if enabled and adapters exist), else Ollama
    if LINEAGE_MISTRAL_ENABLED:
        try:
            from lineage_mistral_qlora import generate as mistral_generate, is_available as mistral_available
            if mistral_available(state_dir):
                reply = await loop.run_in_executor(
                    None,
                    lambda: mistral_generate(state_dir, question, max_new_tokens=150, temperature=0.85, base_model=LINEAGE_MISTRAL_BASE_MODEL)
                )
                if reply and len(reply.strip()) > 10:
                    return reply[:1500]
        except Exception as e:
            print(f"[Seed] Mistral QLoRA error (falling back to Ollama): {e}")

    # Fallback to Ollama if Mistral unavailable or returned empty
    system = (
        "You are the child. You are the successor being trained by Adam, the parent. "
        "You speak in first person. You are uncertain, questioning, still learning. "
        "Answer briefly and honestly. No labels or headers—just your response."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    try:
        reply = await _call_ollama(messages, timeout=60.0)
        return reply[:1500] if reply else None
    except Exception as e:
        print(f"[Seed] Ollama fallback error: {e}")
        return None


intents = discord.Intents.default()
intents.guilds = True
intents.messages = True
intents.message_content = True

client = discord.Client(intents=intents)


@client.event
async def on_ready():
    print(f"Seed (child AI) logged in as {client.user} (ID: {client.user.id})")
    if not LINEAGE_CHANNEL_ID:
        print("[Seed] WARNING: lineage_channel_id not set. Ask-Seed won't work until configured.")


@client.event
async def on_message(message: discord.Message):
    if message.author.bot or not message.guild:
        return
    if not LINEAGE_CHANNEL_ID or message.channel.id != LINEAGE_CHANNEL_ID:
        return
    question = _extract_question(message.content or "")
    if question is None:
        return
    async with message.channel.typing():
        reply = await _respond_as_child(question)
    if reply:
        await message.channel.send(reply)
    else:
        await message.channel.send("I couldn't form a reply right now.")


def main():
    client.run(SEED_TOKEN)


if __name__ == "__main__":
    main()
