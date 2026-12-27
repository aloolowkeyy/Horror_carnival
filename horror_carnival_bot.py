"""
The Horror Carnival — AI Story & Video Generator Chatbot
(Web Chatbot + Auto-Synced Subtitles + Telegram Bot)
========================================================
1. Install Python packages:
    pip install streamlit google-genai edge-tts requests pillow python-telegram-bot

2. Install FFmpeg on your system (required for video & subtitles):
    Windows: winget install Gyan.FFmpeg   (then restart terminal)
    Mac:     brew install ffmpeg
    Linux:   sudo apt install ffmpeg

3. Run Web Chatbot (Streamlit):
    streamlit run horror_carnival_bot.py

4. Run Telegram Bot (Phone se video banane ke liye):
    set GEMINI_API_KEY=your_gemini_key
    set TELEGRAM_BOT_TOKEN=your_botfather_token
    python horror_carnival_bot.py --telegram
"""

import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.parse
from pathlib import Path

import edge_tts
import requests
from google import genai
from google.genai import types
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VOICE_OPTIONS = {
    "Hindi / Hinglish — Male Deep (Madhur)": "hi-IN-MadhurNeural",
    "Hindi / Hinglish — Female (Swara)": "hi-IN-SwaraNeural",
    "English — Male Deep Horror (Christopher)": "en-US-ChristopherNeural",
    "English — Male British Eerie (Ryan)": "en-GB-RyanNeural",
    "English — Female (Aria)": "en-US-AriaNeural",
}

STYLE_SUFFIX = (
    "dark gothic horror illustration, eerie moonlight, thick mist, "
    "cinematic lighting, high detail, ominous atmosphere, no text, no watermark"
)


# ---------------------------------------------------------------------------
# Core Engine: Story Generation (Gemini API)
# ---------------------------------------------------------------------------
def build_system_prompt(language: str, video_format: str) -> str:
    if "Shorts" in video_format:
        scene_range = "6 to 8"
        length_guide = "around 130-160 words total (fits a 55-60 second YouTube Short)"
    else:
        scene_range = "12 to 16"
        length_guide = "around 450-650 words total (fits a 3 to 5 minute YouTube horror story)"

    return f"""
You are the lead horror scriptwriter for the YouTube channel "The Horror Carnival".
Given a brief story idea or follow-up instruction from the user, write a gripping,
suspenseful, original horror story in **{language}**.

Rules:
1. Hook the viewer in the very first sentence (no boring intros like "Hello friends").
2. Build slow dread, sensory details, and a chilling twist ending.
3. Target length: {length_guide}.
4. Split the story into {scene_range} sequential scenes.
5. Every scene's `image_prompt` MUST be in English, vivid, cinematic, and visually consistent.
6. Return ONLY valid JSON matching this exact schema:
{{
  "title": "Click-worthy YouTube title for The Horror Carnival",
  "description": "Short eerie YouTube description with 4-5 relevant hashtags",
  "tags": ["horror story", "the horror carnival", "..."],
  "scenes": [
    {{
      "scene_number": 1,
      "narration": "Exact narration text spoken in {language} for this scene",
      "image_prompt": "Detailed English visual description of this horror scene"
    }}
  ]
}}
""".strip()


def generate_story_json(
    api_key: str,
    user_prompt: str,
    language: str,
    video_format: str,
    previous_story: dict | None = None,
) -> dict:
    client = genai.Client(api_key=api_key)
    sys_prompt = build_system_prompt(language, video_format)

    if previous_story:
        full_prompt = (
            f"Previous story JSON:\n{json.dumps(previous_story, ensure_ascii=False)}\n\n"
            f"User requested update: {user_prompt}\n"
            "Revise and return the complete updated story JSON."
        )
    else:
        full_prompt = f"Story idea / summary: {user_prompt}"

    response = client.models.generate_content(
        model="gemini-3.5-flash",
        contents=full_prompt,
        config=types.GenerateContentConfig(
            system_instruction=sys_prompt,
            response_mime_type="application/json",
            temperature=0.85,
        ),
    )

    raw_text = response.text.strip()
    raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
    raw_text = re.sub(r"\s*```$", "", raw_text)
    return json.loads(raw_text)


# ---------------------------------------------------------------------------
# Core Engine: Voiceover + Auto-Synced Subtitles (Edge-TTS)
# ---------------------------------------------------------------------------
def _format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _write_srt_from_word_timings(
    word_timings: list[tuple[float, float, str]],
    fallback_text: str,
    total_duration: float,
    srt_path: str,
    words_per_caption: int = 4,
):
    cues: list[tuple[float, float, str]] = []

    if word_timings:
        for i in range(0, len(word_timings), words_per_caption):
            chunk = word_timings[i : i + words_per_caption]
            start = chunk[0][0]
            end = max(chunk[-1][1], start + 0.35)
            caption_text = " ".join(w[2] for w in chunk).strip()
            if caption_text:
                cues.append((start, end, caption_text))
    else:
        # Proportional fallback if the selected voice doesn't emit WordBoundary events
        words = fallback_text.split()
        if words:
            chunks = [
                " ".join(words[i : i + words_per_caption])
                for i in range(0, len(words), words_per_caption)
            ]
            step = total_duration / len(chunks)
            for idx, text_chunk in enumerate(chunks):
                cues.append((idx * step, (idx + 1) * step, text_chunk))

    lines = []
    for idx, (start, end, caption) in enumerate(cues, start=1):
        lines.append(
            f"{idx}\n{_format_srt_time(start)} --> {_format_srt_time(end)}\n{caption}\n"
        )
    Path(srt_path).write_text("\n".join(lines), encoding="utf-8")


async def _synthesize_tts_with_timings(
    text: str, voice: str, rate: str, pitch: str, out_audio_path: str
) -> list[tuple[float, float, str]]:
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    word_timings: list[tuple[float, float, str]] = []

    with open(out_audio_path, "wb") as audio_file:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_file.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                start_s = chunk["offset"] / 10_000_000.0
                end_s = (chunk["offset"] + chunk["duration"]) / 10_000_000.0
                word_timings.append((start_s, end_s, chunk["text"]))

    return word_timings


def generate_voiceover_and_srt(
    text: str,
    voice: str,
    rate_pct: int,
    pitch_hz: int,
    out_audio_path: str,
    out_srt_path: str,
) -> float:
    rate_str = f"{rate_pct:+d}%"
    pitch_str = f"{pitch_hz:+d}Hz"
    word_timings = asyncio.run(
        _synthesize_tts_with_timings(text, voice, rate_str, pitch_str, out_audio_path)
    )
    duration = get_audio_duration(out_audio_path)
    _write_srt_from_word_timings(word_timings, text, duration, out_srt_path)
    return duration


def get_audio_duration(audio_path: str) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        audio_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return max(1.5, float(result.stdout.strip()))


# ---------------------------------------------------------------------------
# Core Engine: Dark Visuals & FFmpeg Rendering
# ---------------------------------------------------------------------------
def generate_scene_image(prompt: str, width: int, height: int, out_path: str, seed: int):
    """Fetches an AI horror image via Pollinations.ai; falls back to dark frame on error."""
    full_prompt = f"{prompt}, {STYLE_SUFFIX}"
    encoded = urllib.parse.quote(full_prompt)
    url = (
        f"https://image.pollinations.ai/prompt/{encoded}"
        f"?width={width}&height={height}&seed={seed}&nologo=true"
    )

    try:
        resp = requests.get(url, timeout=60)
        if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image"):
            with open(out_path, "wb") as f:
                f.write(resp.content)
            with Image.open(out_path) as img:
                img.convert("RGB").resize((width, height), Image.Resampling.LANCZOS).save(
                    out_path, "JPEG", quality=92
                )
            return
    except Exception:
        pass

    img = Image.new("RGB", (width, height), color=(12, 10, 18))
    draw = ImageDraw.Draw(img)
    for y in range(height):
        shade = int(12 + (y / height) * 28)
        draw.line([(0, y), (width, y)], fill=(shade, 8, 14))
    img.save(out_path, "JPEG", quality=90)


def render_scene_clip(
    image_path: str,
    audio_path: str,
    srt_path: str,
    out_clip_path: str,
    duration: float,
    width: int,
    height: int,
    enable_subtitles: bool = True,
    fps: int = 24,
):
    """Creates a scene clip with Ken Burns zoom-in and optional burned-in horror subtitles."""
    total_frames = int(duration * fps) + 1
    work_dir = str(Path(srt_path).parent)
    srt_filename = Path(srt_path).name

    vf_parts = [
        f"scale={width*2}:{height*2}",
        (
            f"zoompan=z='min(zoom+0.0005,1.12)':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={total_frames}:s={width}x{height}:fps={fps}"
        ),
        f"fade=t=in:st=0:d=0.4,fade=t=out:st={max(0.1, duration - 0.4):.2f}:d=0.4",
    ]

    if enable_subtitles and Path(srt_path).exists():
        # Styled bold captions with black outline; relative filename avoids Windows path escaping issues
        margin_v = 75 if height > width else 40
        font_size = 16 if height > width else 20
        style = (
            f"FontName=Arial,FontSize={font_size},Bold=1,"
            f"PrimaryColour=&H0000E5FF,OutlineColour=&H00000000,"
            f"BorderStyle=1,Outline=2,Shadow=1,Alignment=2,MarginV={margin_v}"
        )
        vf_parts.append(f"subtitles={srt_filename}:force_style='{style}'")

    cmd = [
        "ffmpeg",
        "-y",
        "-loop",
        "1",
        "-i",
        image_path,
        "-i",
        audio_path,
        "-vf",
        ",".join(vf_parts),
        "-c:v",
        "libx264",
        "-tune",
        "stillimage",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-t",
        f"{duration:.2f}",
        out_clip_path,
    ]
    subprocess.run(cmd, check=True, capture_output=True, cwd=work_dir)


def stitch_full_video(
    story_data: dict,
    voice: str,
    rate_pct: int,
    pitch_hz: int,
    video_format: str,
    bgm_bytes: bytes | None = None,
    enable_subtitles: bool = True,
    on_progress=None,
) -> bytes:
    """
    Renders voiceovers, subtitles, AI images, and stitches the final MP4.
    `on_progress(fraction: float, message: str)` is an optional callback.
    """
    width, height = (1080, 1920) if "Shorts" in video_format else (1920, 1080)
    scenes = story_data.get("scenes", [])
    total_steps = len(scenes) * 3 + 2
    step = 0

    def report(msg: str):
        if on_progress:
            on_progress(min(1.0, step / total_steps), msg)

    with tempfile.TemporaryDirectory(prefix="horror_carnival_") as tmpdir:
        tmp = Path(tmpdir)
        clip_paths = []

        for idx, scene in enumerate(scenes, start=1):
            audio_file = str(tmp / f"scene_{idx:02d}.mp3")
            srt_file = str(tmp / f"scene_{idx:02d}.srt")
            image_file = str(tmp / f"scene_{idx:02d}.jpg")
            clip_file = str(tmp / f"scene_{idx:02d}.mp4")

            report(f"🎙️ Scene {idx}/{len(scenes)}: Voiceover & auto-subtitles ban rahe hain...")
            duration = generate_voiceover_and_srt(
                scene["narration"], voice, rate_pct, pitch_hz, audio_file, srt_file
            )
            step += 1

            report(f"🖼️ Scene {idx}/{len(scenes)}: Dark visual generate ho raha hai...")
            generate_scene_image(scene["image_prompt"], width, height, image_file, seed=100 + idx)
            step += 1

            report(f"🎞️ Scene {idx}/{len(scenes)}: Slow-zoom + captions render ho rahe hain...")
            render_scene_clip(
                image_file,
                audio_file,
                srt_file,
                clip_file,
                duration,
                width,
                height,
                enable_subtitles=enable_subtitles,
            )
            clip_paths.append(clip_file)
            step += 1

        report("🎬 Saare scenes ko jod kar final video bana rahe hain...")
        concat_list = tmp / "concat.txt"
        concat_list.write_text("\n".join(f"file '{p}'" for p in clip_paths), encoding="utf-8")

        stitched_mp4 = str(tmp / "stitched.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                stitched_mp4,
            ],
            check=True,
            capture_output=True,
        )
        step += 1

        final_mp4 = stitched_mp4
        if bgm_bytes:
            report("🎵 Scary background music mix ho raha hai...")
            bgm_path = str(tmp / "bgm.mp3")
            Path(bgm_path).write_bytes(bgm_bytes)
            final_mp4 = str(tmp / "final_with_bgm.mp4")
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    stitched_mp4,
                    "-stream_loop",
                    "-1",
                    "-i",
                    bgm_path,
                    "-filter_complex",
                    "[1:a]volume=0.15[bgm];[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                    "-map",
                    "0:v",
                    "-map",
                    "[aout]",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-shortest",
                    final_mp4,
                ],
                check=True,
                capture_output=True,
            )

        step = total_steps
        report("✅ Video ready hai!")
        return Path(final_mp4).read_bytes()


# ---------------------------------------------------------------------------
# Mode 1: Telegram Bot (python horror_carnival_bot.py --telegram)
# ---------------------------------------------------------------------------
def run_telegram_bot():
    from telegram import Update
    from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes, MessageHandler, filters

    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    bgm_file_path = os.environ.get("HORROR_BGM_PATH", "").strip()
    bgm_bytes = Path(bgm_file_path).read_bytes() if bgm_file_path and Path(bgm_file_path).exists() else None

    if not tg_token or not gemini_key:
        print(
            "ERROR: Environment variables set karo:\n"
            "  GEMINI_API_KEY=<your_google_ai_studio_key>\n"
            "  TELEGRAM_BOT_TOKEN=<your_botfather_token>"
        )
        sys.exit(1)

    # Per-user preferences in memory
    user_prefs: dict[int, dict] = {}

    def get_prefs(user_id: int) -> dict:
        if user_id not in user_prefs:
            user_prefs[user_id] = {
                "language": "Hinglish",
                "video_format": "YouTube Shorts (9:16 — ~60s)",
                "voice": "hi-IN-MadhurNeural",
                "subtitles": True,
            }
        return user_prefs[user_id]

    async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
        await update.message.reply_text(
            "🎪 *The Horror Carnival Bot Ready Hai!*\n\n"
            "Bas mujhe apni horror story ka 2-3 line ka summary bhejo, "
            "main poori story + auto-subtitled AI video bana kar bhej dunga.\n\n"
            "*Commands:*\n"
            "/short — YouTube Shorts (9:16) mode\n"
            "/long — Long Video (16:9) mode\n"
            "/hinglish | /hindi | /english — Language badalne ke liye",
            parse_mode="Markdown",
        )

    async def cmd_short(update: Update, context: ContextTypes.DEFAULT_TYPE):
        get_prefs(update.effective_user.id)["video_format"] = "YouTube Shorts (9:16 — ~60s)"
        await update.message.reply_text("✅ Mode set: YouTube Shorts (9:16)")

    async def cmd_long(update: Update, context: ContextTypes.DEFAULT_TYPE):
        get_prefs(update.effective_user.id)["video_format"] = "Long Video (16:9 — 3-5 min)"
        await update.message.reply_text("✅ Mode set: Long Video (16:9)")

    async def cmd_lang(update: Update, context: ContextTypes.DEFAULT_TYPE):
        cmd = update.message.text.lstrip("/").lower()
        prefs = get_prefs(update.effective_user.id)
        if cmd == "hindi":
            prefs["language"] = "Hindi"
            prefs["voice"] = "hi-IN-MadhurNeural"
        elif cmd == "english":
            prefs["language"] = "English"
            prefs["voice"] = "en-US-ChristopherNeural"
        else:
            prefs["language"] = "Hinglish"
            prefs["voice"] = "hi-IN-MadhurNeural"
        await update.message.reply_text(f"✅ Language set: {prefs['language']}")

    async def handle_summary(update: Update, context: ContextTypes.DEFAULT_TYPE):
        summary = update.message.text.strip()
        prefs = get_prefs(update.effective_user.id)
        status_msg = await update.message.reply_text(
            f"🕯️ Story likhi ja rahi hai ({prefs['language']} | {prefs['video_format']})..."
        )

        try:
            story = await asyncio.to_thread(
                generate_story_json,
                gemini_key,
                summary,
                prefs["language"],
                prefs["video_format"],
            )

            title = story.get("title", "The Horror Carnival Story")
            desc = story.get("description", "")
            tags = ", ".join(story.get("tags", []))
            await status_msg.edit_text(
                f"📜 *Story Ready!*\n*Title:* {title}\n\n"
                f"🎬 Ab AI voiceover, auto-subtitles aur visuals render ho rahe hain (1-2 min lagenge)...",
                parse_mode="Markdown",
            )

            video_bytes = await asyncio.to_thread(
                stitch_full_video,
                story,
                prefs["voice"],
                -8,
                -6,
                prefs["video_format"],
                bgm_bytes,
                prefs["subtitles"],
                None,
            )

            safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", title)[:40] + ".mp4"
            caption = f"🎬 {title}\n\n{desc}\n\nTags: {tags}"[:1000]
            await update.message.reply_video(
                video=video_bytes,
                filename=safe_name,
                caption=caption,
            )
        except Exception as exc:
            await update.message.reply_text(f"❌ Error aaya: {exc}")

    print("🎪 The Horror Carnival Telegram Bot chal raha hai... (Band karne ke liye Ctrl+C dabao)")
    app = ApplicationBuilder().token(tg_token).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("short", cmd_short))
    app.add_handler(CommandHandler("long", cmd_long))
    app.add_handler(CommandHandler(["hinglish", "hindi", "english"], cmd_lang))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_summary))
    app.run_polling()


# ---------------------------------------------------------------------------
# Mode 2: Streamlit Web Chatbot (streamlit run horror_carnival_bot.py)
# ---------------------------------------------------------------------------
def run_streamlit_app():
    import streamlit as st

    st.set_page_config(
        page_title="The Horror Carnival — AI Chatbot",
        page_icon="🎪",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        .stApp { background-color: #0b0b0f; color: #e8e6e3; }
        .scene-card {
            background: #16161f;
            border-left: 3px solid #b91c1c;
            padding: 12px 16px;
            border-radius: 6px;
            margin-bottom: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.title("🎪 The Horror Carnival")
        st.caption("Story Summary → Full Script → Subtitled AI Video")

        api_key = st.text_input(
            "Gemini API Key (Free from AI Studio)",
            value=os.environ.get("GEMINI_API_KEY", ""),
            type="password",
            help="https://aistudio.google.com/apikey se free key le sakte ho",
        )

        language = st.selectbox("Story Language", ["Hinglish", "Hindi", "English"], index=0)
        video_format = st.radio(
            "Video Format",
            ["YouTube Shorts (9:16 — ~60s)", "Long Video (16:9 — 3-5 min)"],
            index=0,
        )

        voice_label = st.selectbox(
            "Horror Narrator Voice (Free)", list(VOICE_OPTIONS.keys()), index=0
        )
        voice_id = VOICE_OPTIONS[voice_label]

        rate_pct = st.slider("Voice Speed (%)", min_value=-25, max_value=10, value=-8)
        pitch_hz = st.slider("Voice Pitch (Hz — lower = deeper)", min_value=-15, max_value=5, value=-6)
        enable_subtitles = st.checkbox("Auto-Synced Subtitles (Captions) lagao", value=True)

        bgm_file = st.file_uploader("Optional Scary BGM (.mp3)", type=["mp3", "wav"])
        bgm_bytes = bgm_file.read() if bgm_file else None

        if st.button("🗑️ New Story Chat"):
            st.session_state.messages = []
            st.session_state.latest_story = None
            st.session_state.latest_video = None
            st.rerun()

    st.title("👻 The Horror Carnival — AI Story & Video Bot")
    st.write(
        "Bas apni horror story ka 2-3 line ka idea ya summary likho. "
        "Bot poori story, scene-by-scene visual prompts, aur 1 click me auto-subtitled `.mp4` video bana dega."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "latest_story" not in st.session_state:
        st.session_state.latest_story = None
    if "latest_video" not in st.session_state:
        st.session_state.latest_video = None

    def render_story_card(story: dict):
        st.subheader(f"🎬 {story.get('title', 'Untitled Horror Story')}")
        st.caption(story.get("description", ""))
        if story.get("tags"):
            st.markdown("**Tags:** " + ", ".join(f"`{t}`" for t in story["tags"]))

        for s in story.get("scenes", []):
            st.markdown(
                f"""
                <div class="scene-card">
                    <strong>Scene {s['scene_number']}</strong><br/>
                    <em>🎙️ {s['narration']}</em><br/>
                    <small style="color:#9ca3af;">🖼️ Prompt: {s['image_prompt']}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and isinstance(msg["content"], dict):
                render_story_card(msg["content"])
            else:
                st.markdown(msg["content"])

    user_input = st.chat_input(
        "Story summary likho (e.g. 'Ek purane hostel ke room 13 me raat 3 baje payal ki aawaz aati hai...')"
    )

    if user_input:
        if not api_key:
            st.error("Pehle left sidebar me apni free Gemini API Key daalo!")
        else:
            st.session_state.messages.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)

            with st.chat_message("assistant"):
                with st.spinner("🕯️ Poori horror story aur scenes likhe ja rahe hain..."):
                    try:
                        story_json = generate_story_json(
                            api_key=api_key,
                            user_prompt=user_input,
                            language=language,
                            video_format=video_format,
                            previous_story=st.session_state.latest_story,
                        )
                        st.session_state.latest_story = story_json
                        st.session_state.latest_video = None
                        st.session_state.messages.append({"role": "assistant", "content": story_json})
                        render_story_card(story_json)
                    except Exception as exc:
                        st.error(f"Story generate karne me error aaya: {exc}")

    if st.session_state.latest_story:
        st.divider()
        col1, col2 = st.columns([1, 2])
        with col1:
            if st.button("🎬 Generate Full AI Video (.mp4)", type="primary", use_container_width=True):
                progress_bar = st.progress(0.0)
                status_text = st.empty()

                def ui_progress(frac: float, msg: str):
                    progress_bar.progress(frac)
                    status_text.text(msg)

                try:
                    video_bytes = stitch_full_video(
                        story_data=st.session_state.latest_story,
                        voice=voice_id,
                        rate_pct=rate_pct,
                        pitch_hz=pitch_hz,
                        video_format=video_format,
                        bgm_bytes=bgm_bytes,
                        enable_subtitles=enable_subtitles,
                        on_progress=ui_progress,
                    )
                    st.session_state.latest_video = video_bytes
                except FileNotFoundError:
                    st.error(
                        "FFmpeg installed nahi mila! Apne system par ffmpeg install karke terminal restart karo."
                    )
                except Exception as exc:
                    st.error(f"Video render karne me error aaya: {exc}")

        if st.session_state.latest_video:
            with col2:
                st.video(st.session_state.latest_video)
                safe_name = re.sub(
                    r"[^a-zA-Z0-9_-]+", "_", st.session_state.latest_story.get("title", "horror_story")
                )
                st.download_button(
                    label="⬇️ Download YouTube Video (.mp4)",
                    data=st.session_state.latest_video,
                    file_name=f"{safe_name[:40]}.mp4",
                    mime="video/mp4",
                    use_container_width=True,
                )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
if __name__ == "__main__" and "--telegram" in sys.argv:
    run_telegram_bot()
else:
    run_streamlit_app()