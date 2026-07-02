"""
Discord Music Bot - Join on demand, channel-specific music + YouTube
Joins when someone joins a voice channel. Deep Sleep = meditation_audio, Morning Vibe = wake_up_jams.
Leaves when everyone leaves. Optional YouTube streaming.
"""

import asyncio
import json
import re
import subprocess
from pathlib import Path
from typing import Optional

import discord
import yt_dlp

# Configuration — Bella (music bot). Token: hardcoded here, or override with music_bot_token in config.json. Never use discord_token (that is Adam).
ROOT_DIR = Path(__file__).resolve().parent
_config_path = ROOT_DIR / "config.json"
DISCORD_TOKEN = ""  # Music bot token
if _config_path.exists():
    try:
        _cfg = json.loads(_config_path.read_text(encoding="utf-8"))
        _from_config = (_cfg.get("music_bot_token") or "").strip()
        if _from_config:
            DISCORD_TOKEN = _from_config
    except Exception:
        pass
COMMAND_PREFIX = "!"  # Optional prefix, can be removed for prefixless commands
# Channel ID -> folder name (relative to ROOT_DIR). Plays that folder's audio when someone joins.
CHANNEL_MUSIC_MAP: dict[int, str] = {
    1470280476303556619: "meditation_audio",    # Deep Sleep - sleep/dreams
    1470280144076804198: "wake_up_jams",       # Morning Vibe
}
if _config_path.exists():
    try:
        _cfg = json.loads(_config_path.read_text(encoding="utf-8"))
        deep = _cfg.get("music_bot_deep_sleep_channel_id") or _cfg.get("meditation_24_7_channel_id")
        if deep:
            CHANNEL_MUSIC_MAP[int(deep)] = "meditation_audio"
        if _cfg.get("music_bot_morning_vibe_channel_id"):
            CHANNEL_MUSIC_MAP[int(_cfg["music_bot_morning_vibe_channel_id"])] = "wake_up_jams"
        # 420 channel: Bella joins and plays meditation music when someone joins. Adam only does voice (scheduled 4:20 sessions).
        if _cfg.get("fourtwenty_voice_channel_id"):
            CHANNEL_MUSIC_MAP[int(_cfg["fourtwenty_voice_channel_id"])] = "meditation_audio"
        # Podcast channel: stream all files from podcast folder (e.g. .m4a) when someone joins
        if _cfg.get("podcast_voice_channel_id"):
            CHANNEL_MUSIC_MAP[int(_cfg["podcast_voice_channel_id"])] = "podcast"
    except Exception:
        pass

# Channel ID -> single filename (relative to ROOT_DIR). When someone joins, play this file on loop until everyone leaves.
CHANNEL_SINGLE_FILE_MAP: dict[int, str] = {}
if _config_path.exists():
    try:
        _cfg = json.loads(_config_path.read_text(encoding="utf-8"))
        wid = _cfg.get("music_bot_waves_channel_id")
        if wid:
            CHANNEL_SINGLE_FILE_MAP[int(wid)] = _cfg.get("music_bot_waves_file", "waves.wav")
    except Exception:
        pass

# Bot setup
intents = discord.Intents.default()
intents.message_content = True
intents.voice_states = True

client = discord.Client(intents=intents)

# Voice clients per guild
_voice_clients: dict[int, discord.VoiceClient] = {}

# Channel music: guild_id -> (channel_id, task) - so we can stop when everyone leaves
_channel_music_tasks: dict[int, tuple[int, asyncio.Task]] = {}  # guild_id -> (channel_id, task)
_channel_music_stop: dict[int, bool] = {}  # guild_id -> stop requested

# YouTube queue per guild
_youtube_queues: dict[int, list[dict]] = {}  # guild_id -> list of {url, title, duration, webpage_url}
_youtube_current: dict[int, Optional[dict]] = {}  # guild_id -> currently playing video info
_youtube_playing: dict[int, bool] = {}  # guild_id -> is currently playing


def extract_youtube_info(url: str) -> Optional[dict]:
    """Extract video or playlist info from YouTube URL using yt-dlp."""
    ydl_opts = {
        'quiet': True,
        'no_warnings': True,
        'extract_flat': False,
        'format': 'bestaudio/best',
    }
    
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            
            videos = []
            if 'entries' in info:  # Playlist
                for entry in info['entries']:
                    if entry:
                        videos.append({
                            'url': entry.get('url') or f"https://www.youtube.com/watch?v={entry.get('id', '')}",
                            'title': entry.get('title', 'Unknown'),
                            'duration': entry.get('duration', 0),
                            'webpage_url': entry.get('webpage_url') or f"https://www.youtube.com/watch?v={entry.get('id', '')}",
                        })
            else:  # Single video
                videos.append({
                    'url': info.get('url') or f"https://www.youtube.com/watch?v={info.get('id', '')}",
                    'title': info.get('title', 'Unknown'),
                    'duration': info.get('duration', 0),
                    'webpage_url': info.get('webpage_url') or f"https://www.youtube.com/watch?v={info.get('id', '')}",
                })
            
            return {'videos': videos, 'playlist_title': info.get('title', 'YouTube Playlist') if 'entries' in info else None}
    except Exception as e:
        print(f"YouTube extraction error: {e}")
        import traceback
        traceback.print_exc()
        return None


async def get_youtube_audio_url(url: str) -> Optional[str]:
    """Get direct audio stream URL from YouTube video URL. Prefers opus/webm for better Discord compatibility."""
    # Try opus/webm first (best for Discord), then fallback to bestaudio
    ydl_opts = {
        'quiet': True,
        'no_warnings': True,
        'format': 'bestaudio[ext=webm]/bestaudio[ext=m4a]/bestaudio/best',
        'noplaylist': True,
        'extract_flat': False,
    }
    
    try:
        loop = asyncio.get_event_loop()
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = await loop.run_in_executor(None, lambda: ydl.extract_info(url, download=False))
            audio_url = info.get('url')
            ext = info.get('ext', 'unknown')
            acodec = info.get('acodec', 'unknown')
            if audio_url:
                print(f"YouTube: Got audio URL - format: {ext}, codec: {acodec}, URL length: {len(audio_url)} chars")
            else:
                print(f"YouTube: No audio URL found in info dict. Available keys: {list(info.keys())[:10]}")
            return audio_url
    except Exception as e:
        print(f"YouTube audio URL extraction error: {e}")
        import traceback
        traceback.print_exc()
        return None


async def ensure_voice_client(guild: discord.Guild, voice_channel: discord.VoiceChannel) -> Optional[discord.VoiceClient]:
    """Join voice channel if not already connected, return VoiceClient or None."""
    if guild.id in _voice_clients:
        vc = _voice_clients[guild.id]
        if vc.is_connected() and vc.channel == voice_channel:
            return vc
        await vc.disconnect()
        del _voice_clients[guild.id]
    try:
        vc = await voice_channel.connect()
        _voice_clients[guild.id] = vc
        return vc
    except Exception as e:
        print(f"Voice connect error: {e}")
        return None


def _get_tracks_from_folder(folder_name: str) -> list[Path]:
    """Return all audio files in folder (mp3, wav, ogg, etc.). Sorted by name."""
    folder = ROOT_DIR / folder_name
    if not folder.exists():
        return []
    tracks: list[Path] = []
    for ext in ("*.mp3", "*.MP3", "*.wav", "*.WAV", "*.ogg", "*.OGG", "*.m4a", "*.M4A"):
        tracks.extend(folder.glob(ext))
    return sorted(set(tracks), key=lambda p: p.name.lower())


def _count_human_members(channel: discord.VoiceChannel) -> int:
    """Count members in channel excluding bots."""
    return sum(1 for m in channel.members if not m.bot)


async def _run_channel_music(
    guild: discord.Guild,
    voice_channel: discord.VoiceChannel,
    folder_name: str,
) -> None:
    """Play music from folder in voice channel. Stops when _channel_music_stop[guild.id] is True."""
    guild_id = guild.id
    _channel_music_stop[guild_id] = False
    print(f"Music Bot: Attempting to join {voice_channel.name} in {guild.name}, playing from {folder_name}")
    vc = await ensure_voice_client(guild, voice_channel)
    if not vc:
        print(f"Music Bot: ERROR - Failed to join voice channel {voice_channel.name}")
        return
    print(f"Music Bot: Successfully joined {voice_channel.name} in {guild.name}, starting playback from {folder_name}")
    try:
        while not _channel_music_stop.get(guild_id, True) and vc.is_connected():
            tracks = _get_tracks_from_folder(folder_name)
            print(f"Music Bot: Found {len(tracks)} tracks in {folder_name}")
            if not tracks:
                print(f"Music Bot: WARNING - No tracks found in {folder_name}, waiting 30 seconds...")
                await asyncio.sleep(30)
                continue
            for track in tracks:
                if _channel_music_stop.get(guild_id, True):
                    break
                if not track.exists():
                    continue
                try:
                    source = discord.FFmpegPCMAudio(str(track))
                    vc.play(source)
                    print(f"Music Bot: Playing {track.name}")
                    while vc.is_playing() and not _channel_music_stop.get(guild_id, True):
                        await asyncio.sleep(0.2)
                    if _channel_music_stop.get(guild_id, True):
                        vc.stop()
                        break
                    await asyncio.sleep(0.5)
                except Exception as e:
                    print(f"Music Bot: Playback error for {track.name}: {e}")
                    await asyncio.sleep(5)
    except Exception as e:
        print(f"Music Bot: Error: {e}")
    if guild_id in _voice_clients:
        try:
            await _voice_clients[guild_id].disconnect()
        except Exception:
            pass
        del _voice_clients[guild_id]
    if guild_id in _channel_music_tasks:
        del _channel_music_tasks[guild_id]
    print(f"Music Bot: Left {voice_channel.name}")


async def _run_single_file_music(
    guild: discord.Guild,
    voice_channel: discord.VoiceChannel,
    filename: str,
) -> None:
    """Play a single audio file on loop until _channel_music_stop[guild.id] is True."""
    guild_id = guild.id
    _channel_music_stop[guild_id] = False
    file_path = ROOT_DIR / filename
    if not file_path.exists():
        print(f"Music Bot: ERROR - File not found: {file_path}")
        return
    print(f"Music Bot: Attempting to join {voice_channel.name} in {guild.name}, playing {filename}")
    vc = await ensure_voice_client(guild, voice_channel)
    if not vc:
        print(f"Music Bot: ERROR - Failed to join voice channel {voice_channel.name}")
        return
    print(f"Music Bot: Successfully joined {voice_channel.name}, playing {filename} on loop")
    try:
        while not _channel_music_stop.get(guild_id, True) and vc.is_connected():
            try:
                source = discord.FFmpegPCMAudio(str(file_path))
                vc.play(source)
                while vc.is_playing() and not _channel_music_stop.get(guild_id, True):
                    await asyncio.sleep(0.2)
                if _channel_music_stop.get(guild_id, True):
                    vc.stop()
                    break
                await asyncio.sleep(0.5)
            except Exception as e:
                print(f"Music Bot: Playback error for {filename}: {e}")
                await asyncio.sleep(5)
    except Exception as e:
        print(f"Music Bot: Error: {e}")
    if guild_id in _voice_clients:
        try:
            await _voice_clients[guild_id].disconnect()
        except Exception:
            pass
        del _voice_clients[guild_id]
    if guild_id in _channel_music_tasks:
        del _channel_music_tasks[guild_id]
    print(f"Music Bot: Left {voice_channel.name}")


@client.event
async def on_voice_state_update(
    member: discord.Member,
    before: discord.VoiceState,
    after: discord.VoiceState,
) -> None:
    """Join when someone joins a mapped channel; leave when everyone leaves."""
    if member.bot:
        return
    channel_joined = after.channel if after.channel else None
    channel_left = before.channel if before.channel else None
    if not channel_joined and not channel_left:
        return
    for channel_id, folder_name in CHANNEL_MUSIC_MAP.items():
        channel = client.get_channel(channel_id)
        if not channel or not isinstance(channel, discord.VoiceChannel):
            continue
        guild = channel.guild
        guild_id = guild.id
        humans = _count_human_members(channel)
        vc = _voice_clients.get(guild_id)
        we_are_in_this = vc and vc.channel and vc.channel.id == channel_id
        if channel_joined and channel_joined.id == channel_id:
            print(f"Music Bot: Detected join to channel {channel_id} ({channel.name}) - humans: {humans}, we_are_in_this: {we_are_in_this}")
            if humans >= 1 and not we_are_in_this:
                print(f"Music Bot: Starting music from {folder_name} for channel {channel_id}")
                _channel_music_stop[guild_id] = True
                if guild_id in _channel_music_tasks:
                    old_ch, old_task = _channel_music_tasks[guild_id]
                    old_task.cancel()
                    del _channel_music_tasks[guild_id]
                task = asyncio.create_task(_run_channel_music(guild, channel, folder_name))
                _channel_music_tasks[guild_id] = (channel_id, task)
            else:
                print(f"Music Bot: Skipping - humans={humans}, we_are_in_this={we_are_in_this}")
            return
        if channel_left and channel_left.id == channel_id and we_are_in_this:
            if humans <= 0:
                _channel_music_stop[guild_id] = True
                if guild_id in _channel_music_tasks:
                    _, old_task = _channel_music_tasks[guild_id]
                    old_task.cancel()
                    del _channel_music_tasks[guild_id]
            return

    # Single-file channels (e.g. waves.wav on loop)
    for channel_id, filename in CHANNEL_SINGLE_FILE_MAP.items():
        channel = client.get_channel(channel_id)
        if not channel or not isinstance(channel, discord.VoiceChannel):
            continue
        guild = channel.guild
        guild_id = guild.id
        humans = _count_human_members(channel)
        vc = _voice_clients.get(guild_id)
        we_are_in_this = vc and vc.channel and vc.channel.id == channel_id
        if channel_joined and channel_joined.id == channel_id:
            print(f"Music Bot: Detected join to waves channel {channel_id} ({channel.name}) - humans: {humans}, we_are_in_this: {we_are_in_this}")
            if humans >= 1 and not we_are_in_this:
                print(f"Music Bot: Starting single-file {filename} for channel {channel_id}")
                _channel_music_stop[guild_id] = True
                if guild_id in _channel_music_tasks:
                    old_ch, old_task = _channel_music_tasks[guild_id]
                    old_task.cancel()
                    del _channel_music_tasks[guild_id]
                task = asyncio.create_task(_run_single_file_music(guild, channel, filename))
                _channel_music_tasks[guild_id] = (channel_id, task)
            return
        if channel_left and channel_left.id == channel_id and we_are_in_this:
            if humans <= 0:
                _channel_music_stop[guild_id] = True
                if guild_id in _channel_music_tasks:
                    _, old_task = _channel_music_tasks[guild_id]
                    old_task.cancel()
                    del _channel_music_tasks[guild_id]
            return


def add_to_queue(guild_id: int, videos: list[dict]) -> int:
    """Add videos to YouTube queue. Returns number of videos added."""
    if guild_id not in _youtube_queues:
        _youtube_queues[guild_id] = []
    
    added = 0
    for video in videos:
        _youtube_queues[guild_id].append(video)
        added += 1
    
    return added


async def play_youtube_queue(guild: discord.Guild, voice_channel: discord.VoiceChannel) -> None:
    """Play next video in YouTube queue for this guild."""
    guild_id = guild.id
    
    if guild_id not in _youtube_queues or not _youtube_queues[guild_id]:
        _youtube_playing[guild_id] = False
        _youtube_current[guild_id] = None
        return
    
    if _youtube_playing.get(guild_id, False):
        return  # Already playing
    
    _youtube_playing[guild_id] = True
    vc = await ensure_voice_client(guild, voice_channel)
    if not vc:
        _youtube_playing[guild_id] = False
        return
    
    while _youtube_queues.get(guild_id) and _youtube_queues[guild_id]:
        video = _youtube_queues[guild_id].pop(0)
        _youtube_current[guild_id] = video
        
        try:
            print(f"YouTube: Playing '{video['title']}'")
            audio_url = await get_youtube_audio_url(video['webpage_url'])
            
            if not audio_url:
                print(f"YouTube: Failed to get audio URL for '{video['title']}'")
                _youtube_current[guild_id] = None
                continue
            
            print(f"YouTube: Got audio URL, starting playback...")
            print(f"YouTube: Audio URL preview: {audio_url[:100]}...")
            
            # Create source with error callback
            def after_playing(error):
                if error:
                    print(f"YouTube: Playback finished with error: {error}")
                else:
                    print(f"YouTube: Finished playing '{video['title']}' successfully")
            
            try:
                # Try FFmpegOpusAudio first (better Discord compatibility, handles opus/webm natively)
                # OpusAudio doesn't need format conversion options
                try:
                    ffmpeg_opts_opus = {
                        'before_options': '-reconnect 1 -reconnect_streamed 1 -reconnect_delay_max 5',
                        'options': '-vn'
                    }
                    source = discord.FFmpegOpusAudio(audio_url, **ffmpeg_opts_opus)
                    print(f"YouTube: Using OpusAudio source")
                except Exception as opus_error:
                    # Fallback to PCMAudio if OpusAudio fails
                    print(f"YouTube: OpusAudio failed ({opus_error}), trying PCMAudio")
                    ffmpeg_opts_pcm = {
                        'before_options': '-reconnect 1 -reconnect_streamed 1 -reconnect_delay_max 5',
                        'options': '-vn -f s16le -ar 48000 -ac 2'
                    }
                    source = discord.FFmpegPCMAudio(audio_url, **ffmpeg_opts_pcm)
                
                vc.play(source, after=after_playing)
                print(f"YouTube: Started playback, waiting...")
            except Exception as play_error:
                print(f"YouTube: Failed to start playback: {play_error}")
                import traceback
                traceback.print_exc()
                _youtube_current[guild_id] = None
                continue
            
            # Wait for playback to finish with timeout check
            timeout = 300  # 5 minutes max per song
            elapsed = 0
            while vc.is_playing():
                await asyncio.sleep(0.1)
                elapsed += 0.1
                if elapsed > timeout:
                    print(f"YouTube: Playback timeout for '{video['title']}'")
                    vc.stop()
                    break
            
            # Check if playback actually completed or errored
            if not vc.is_playing() and elapsed < 1.0:
                print(f"YouTube: Warning - playback stopped very quickly (likely error)")
            
            # Brief pause between tracks
            await asyncio.sleep(0.5)
            
        except discord.ClientException as e:
            print(f"YouTube: Discord client error: {e}")
            import traceback
            traceback.print_exc()
            _youtube_current[guild_id] = None
            # Try to reconnect
            try:
                await vc.disconnect()
                await asyncio.sleep(1)
                vc = await ensure_voice_client(guild, voice_channel)
                if not vc:
                    print("YouTube: Failed to reconnect, stopping queue")
                    break
            except Exception as reconnect_error:
                print(f"YouTube: Reconnect error: {reconnect_error}")
                break
            continue
        except Exception as e:
            print(f"YouTube playback error: {e}")
            import traceback
            traceback.print_exc()
            _youtube_current[guild_id] = None
            continue
    
    _youtube_playing[guild_id] = False
    _youtube_current[guild_id] = None
    print(f"YouTube: Queue finished for guild {guild_id}")


@client.event
async def on_ready():
    print(f"Music Bot logged in as {client.user}")
    print(f"Bot is in {len(client.guilds)} server(s)")
    print(f"Channel music: {dict(CHANNEL_MUSIC_MAP)} (joins on demand when someone enters)")


@client.event
async def on_message(message: discord.Message):
    # Ignore bot messages
    if message.author.bot:
        return
    
    # Ignore DMs
    if not message.guild:
        return
    
    content = (message.content or "").strip()
    content_lower = content.lower()
    
    # Remove prefix if used
    if COMMAND_PREFIX and content.startswith(COMMAND_PREFIX):
        content = content[len(COMMAND_PREFIX):].strip()
        content_lower = content.lower()
    
    # Queue command (check before play command to avoid conflict)
    if content_lower in ("queue", "list", "q"):
        if not message.guild:
            return
        guild_id = message.guild.id
        
        current = _youtube_current.get(guild_id)
        queue = _youtube_queues.get(guild_id, [])
        
        if not current and not queue:
            await message.channel.send("📭 Queue is empty.")
            return
        
        lines = []
        if current:
            duration_str = f"{current['duration']//60}:{current['duration']%60:02d}" if current.get('duration') else "?"
            lines.append(f"▶️ **Now Playing:** {current['title']} ({duration_str})")
        if queue:
            lines.append(f"\n📋 **Queue ({len(queue)}):**")
            for i, video in enumerate(queue[:10], 1):  # Show first 10
                duration_str = f"{video['duration']//60}:{video['duration']%60:02d}" if video.get('duration') else "?"
                lines.append(f"{i}. {video['title']} ({duration_str})")
            if len(queue) > 10:
                lines.append(f"... and {len(queue) - 10} more")
        
        await message.channel.send("\n".join(lines))
        return
    
    # Play command - require URL, don't trigger on just "play"
    if any(phrase in content_lower for phrase in (
        "play", "stream"
    )) and ("youtube.com" in content_lower or "youtu.be" in content_lower or "http" in content_lower):
        if not message.author.voice or not message.author.voice.channel:
            await message.channel.send("❌ You need to be in a voice channel first.")
            return
        
        # Extract YouTube URL from message
        url_pattern = r'(?:https?://)?(?:www\.)?(?:youtube\.com/(?:watch\?v=|playlist\?list=)|youtu\.be/|youtube\.com/playlist\?list=)([a-zA-Z0-9_-]+)'
        url_match = re.search(url_pattern, content)
        if not url_match:
            # Try to find any YouTube URL
            url_pattern_alt = r'https?://(?:www\.)?(?:youtube\.com|youtu\.be)/[^\s]+'
            url_match = re.search(url_pattern_alt, content)
        
        if not url_match:
            await message.channel.send("❌ I need a YouTube URL or playlist link. Example: `play https://www.youtube.com/playlist?list=...`")
            return
        
        youtube_url = url_match.group(0) if url_match else content.split()[-1]
        if not youtube_url.startswith('http'):
            youtube_url = 'https://' + youtube_url
        
        await message.channel.send(f"🎵 Extracting YouTube playlist/video info...")
        
        # Extract video/playlist info
        loop = asyncio.get_event_loop()
        info = await loop.run_in_executor(None, lambda: extract_youtube_info(youtube_url))
        
        if not info or not info.get('videos'):
            await message.channel.send("❌ Couldn't extract video/playlist info. Check the URL and try again.")
            return
        
        videos = info['videos']
        playlist_title = info.get('playlist_title', 'YouTube Playlist')
        
        # Add videos to queue
        guild_id = message.guild.id
        added = add_to_queue(guild_id, videos)
        
        if added == 1:
            await message.channel.send(f"✅ Added **{videos[0]['title']}** to queue.")
        else:
            await message.channel.send(f"✅ Added **{added} videos** from **{playlist_title}** to queue.")
        
        # Start playing if not already playing
        if not _youtube_playing.get(guild_id, False):
            voice_channel = message.author.voice.channel
            asyncio.create_task(play_youtube_queue(message.guild, voice_channel))
        return
    
    # Stop command
    if content_lower in ("stop", "disconnect", "leave"):
        if not message.guild:
            return
        guild_id = message.guild.id
        
        # Stop current playback
        if guild_id in _voice_clients:
            vc = _voice_clients[guild_id]
            if vc.is_playing():
                vc.stop()
            await vc.disconnect()
            del _voice_clients[guild_id]
        
        # Clear queue
        if guild_id in _youtube_queues:
            _youtube_queues[guild_id].clear()
        _youtube_playing[guild_id] = False
        _youtube_current[guild_id] = None
        
        await message.channel.send("⏹️ Stopped playback and cleared queue.")
        return
    
    # Skip command
    if content_lower in ("skip", "next"):
        if not message.guild:
            return
        guild_id = message.guild.id
        
        # Check if there's a queue or something playing
        queue = _youtube_queues.get(guild_id, [])
        current = _youtube_current.get(guild_id)
        
        if guild_id in _voice_clients:
            vc = _voice_clients[guild_id]
            if vc.is_playing():
                vc.stop()
                await message.channel.send("⏭️ Skipped to next song.")
            elif queue or current:
                # Something in queue or was playing, force next
                vc.stop()  # Ensure stopped
                await message.channel.send("⏭️ Skipped to next song.")
            else:
                await message.channel.send("❌ Nothing is currently playing and queue is empty.")
        elif queue or current:
            # Queue exists but not connected - reconnect and play
            if message.author.voice and message.author.voice.channel:
                voice_channel = message.author.voice.channel
                asyncio.create_task(play_youtube_queue(message.guild, voice_channel))
                await message.channel.send("⏭️ Skipped to next song.")
            else:
                await message.channel.send("❌ Not connected to a voice channel. Join a voice channel first.")
        else:
            await message.channel.send("❌ Nothing is currently playing and queue is empty.")
        return
    
    # Help command
    if content_lower in ("help", "commands", "?"):
        embed = discord.Embed(
            title="🎵 Music Bot Commands",
            description="A simple bot for streaming YouTube music to Discord voice channels.",
            color=0x2F3136,
        )
        embed.add_field(
            name="🎵 Play",
            value="`play [YouTube URL]` - Stream a YouTube video or playlist\nExample: `play https://www.youtube.com/playlist?list=...`",
            inline=False,
        )
        embed.add_field(
            name="⏹️ Stop",
            value="`stop` - Stop playback and leave voice channel",
            inline=False,
        )
        embed.add_field(
            name="⏭️ Skip",
            value="`skip` - Skip to next song in queue",
            inline=False,
        )
        embed.add_field(
            name="📋 Queue",
            value="`queue` - Show current queue",
            inline=False,
        )
        await message.channel.send(embed=embed)
        return


if __name__ == "__main__":
    if not DISCORD_TOKEN or DISCORD_TOKEN == "YOUR_BOT_TOKEN_HERE":
        print("ERROR: Bella (music bot) needs her own token. In config.json set \"music_bot_token\" to your MUSIC BOT's token.")
        print("Do not use discord_token for Bella — that is Adam's token. Two bots = two tokens.")
        exit(1)
    print("Starting Music Bot (Bella — background music only)...")
    
    client.run(DISCORD_TOKEN)
