"""
Gramps bot: podcast-only Discord bot.
When someone joins the configured podcast voice channel, Gramps joins and runs the
Adam discussion podcast (intro, news, guest AI, discussion loop). Listens to the
Q&A channel for questions and "stop discussion".
Uses its own Discord token (gramps_discord_token in config.json).
"""

import asyncio
import json
import os
import re
import sys
from pathlib import Path

# Use project root so config and adam import resolve correctly
_script_dir = Path(__file__).resolve().parent
if str(_script_dir) not in sys.path:
    sys.path.insert(0, str(_script_dir))

config_path = _script_dir / "config.json"
if not config_path.exists():
    print(f"ERROR: config.json not found at {config_path}")
    sys.exit(1)
with open(config_path, "r", encoding="utf-8") as f:
    _config = json.load(f)

GRAMPS_TOKEN = (_config.get("gramps_discord_token") or os.environ.get("GRAMPS_DISCORD_TOKEN") or "").strip()
if not GRAMPS_TOKEN:
    print("ERROR: Set gramps_discord_token in config.json or GRAMPS_DISCORD_TOKEN in environment.")
    sys.exit(1)

import discord

# Import podcast logic and config from adam (same config, TTS, LLM, channels)
from adam import (
    ADAM_DISCUSSION_QUESTION_CHANNEL_ID,
    ADAM_DISCUSSION_VOICE_CHANNEL_ID,
    _count_humans_in_channel,
    _generate_adam_discussion_audio_file,
    _generate_adam_discussion_qa_segment,
    _run_adam_discussion_24_7,
    match_command,
)

# Gramps-only state (separate from Adam's)
_voice_clients: dict[int, discord.VoiceClient] = {}
_adam_discussion_active: dict[int, bool] = {}
_adam_discussion_vc: dict[int, discord.VoiceClient] = {}
_adam_discussion_text_channel: dict[int, discord.TextChannel] = {}

intents = discord.Intents.default()
intents.guilds = True
intents.voice_states = True
intents.message_content = True
intents.messages = True

client = discord.Client(intents=intents)


@client.event
async def on_ready():
    print(f"Gramps (podcast bot) logged in as {client.user} (ID: {client.user.id})")
    if not ADAM_DISCUSSION_VOICE_CHANNEL_ID:
        print("WARNING: adam_discussion_channel_id not set in config. Podcast will not start.")


@client.event
async def on_voice_state_update(member: discord.Member, before: discord.VoiceState, after: discord.VoiceState):
    if member == client.user:
        return
    ch_joined = after.channel if after.channel else None
    ch_left = before.channel if before.channel else None

    # Podcast: start when a human joins the podcast voice channel; stop when everyone leaves
    if ADAM_DISCUSSION_VOICE_CHANNEL_ID:
        if ch_joined and ch_joined.id == ADAM_DISCUSSION_VOICE_CHANNEL_ID and not member.bot:
            guild = ch_joined.guild
            humans = _count_humans_in_channel(ch_joined)
            if humans >= 1 and not _adam_discussion_active.get(guild.id, False):
                asyncio.create_task(
                    _run_adam_discussion_24_7(
                        None,
                        member,
                        discord_client=client,
                        voice_clients_dict=_voice_clients,
                        active_dict=_adam_discussion_active,
                        vc_dict=_adam_discussion_vc,
                        text_channel_dict=_adam_discussion_text_channel,
                    )
                )
        if ch_left and ch_left.id == ADAM_DISCUSSION_VOICE_CHANNEL_ID:
            guild = ch_left.guild
            humans = _count_humans_in_channel(ch_left)
            if humans <= 0:
                _adam_discussion_active[guild.id] = False

    # Clean up voice client when Gramps is alone in a channel
    if before.channel and before.channel.guild.id in _voice_clients:
        vc = _voice_clients[before.channel.guild.id]
        if vc.channel == before.channel and len(before.channel.members) == 1:
            await vc.disconnect()
            del _voice_clients[before.channel.guild.id]


@client.event
async def on_message(message: discord.Message):
    if message.author.bot or not message.guild:
        return
    # Only handle messages when podcast is active and in the Q&A channel (or any channel if no Q&A configured)
    if message.guild.id not in _adam_discussion_active or not _adam_discussion_active[message.guild.id]:
        return
    is_qa_channel = (
        (ADAM_DISCUSSION_QUESTION_CHANNEL_ID and message.channel.id == ADAM_DISCUSSION_QUESTION_CHANNEL_ID)
        or (not ADAM_DISCUSSION_QUESTION_CHANNEL_ID)
    )
    if not is_qa_channel:
        return

    content = (message.content or "").strip()
    content_lower = content.lower()
    cmd = match_command(content_lower)

    if cmd == "stop_adam_discussion":
        _adam_discussion_active[message.guild.id] = False
        await message.channel.send("Stopping the Adam discussion…")
        return

    if content and len(content) > 3:
        vc = _adam_discussion_vc.get(message.guild.id)
        if vc and vc.is_connected():
            if vc.is_playing():
                vc.stop()
                await asyncio.sleep(0.5)
            try:
                qa_script = await _generate_adam_discussion_qa_segment(content)
                if qa_script and _adam_discussion_active.get(message.guild.id, False):
                    qa_script = re.sub(r"\s*\([^)]*\)\s*", " ", qa_script).strip()
                    qa_script = re.sub(r"\n{3,}", "\n\n", qa_script)
                    if qa_script:
                        qa_audio = await _generate_adam_discussion_audio_file(qa_script)
                        if qa_audio and qa_audio.exists() and _adam_discussion_active.get(message.guild.id, False):
                            try:
                                source = discord.FFmpegPCMAudio(str(qa_audio))
                                vc.play(source)
                                for _ in range(50):
                                    if vc.is_playing():
                                        break
                                    await asyncio.sleep(0.1)
                                while vc.is_playing() and _adam_discussion_active.get(message.guild.id, False):
                                    await asyncio.sleep(0.3)
                            except Exception as e:
                                print(f"Gramps podcast Q&A playback error: {e}")
                            finally:
                                try:
                                    if qa_audio.exists():
                                        qa_audio.unlink()
                                except Exception:
                                    pass
            except Exception as e:
                print(f"Gramps podcast Q&A generation error: {e}")


def main():
    client.run(GRAMPS_TOKEN)


if __name__ == "__main__":
    main()
