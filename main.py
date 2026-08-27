"""
Generate original songs with Google's current Lyria 3 API (Gemini).

Verified against official docs (https://ai.google.dev/gemini-api/docs/music-generation):
  - Full songs:  lyria-3-pro-preview   (verses/choruses, ~a couple of minutes)
  - Short clips: lyria-3-clip-preview  (fixed 30 seconds, MP3)
  - Recommended SDK: google-genai (Interactions API)
  - Auth: GEMINI_API_KEY (Google AI Studio)
  - WAV: Pro model only, via response_format audio/wav
  - Custom lyrics: included in the prompt under a "Lyrics:" section
"""

from __future__ import annotations

import argparse
import base64
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

# ---------------------------------------------------------------------------
# Current official model IDs (Gemini API, as of 2026)
# ---------------------------------------------------------------------------
LYRIA_PRO_MODEL = "lyria-3-pro-preview"
LYRIA_CLIP_MODEL = "lyria-3-clip-preview"

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "output"
DEFAULT_OUTPUT_STEM = "Jeet_Hoi_JP_Bhaiya"

SONG_TITLE = "Jeet Hoi — JP Bhaiya"

MUSIC_PROMPT = """
Create an energetic ORIGINAL Bhojpuri folk-pop celebration song.

Start with a female vocal intro, followed by an energetic male lead verse. Build into a highly catchy male + female call-and-response chorus.

Use authentic Bhojpuri folk instrumentation combined with modern production:
dholak, nagada, harmonium, bansuri, hand claps, bass and modern DJ percussion.

Tempo: approximately 112 BPM.

The chorus should be extremely memorable and easy for a crowd to sing along with.

Use dynamic transitions:
- Female intro
- Male verse
- Big male + female chorus
- Dholak/nagada instrumental break
- Final high-energy chorus
- Short catchy reel/social-media hook

The overall production should feel festive, energetic, celebratory and suitable for a Bhojpuri village/festival crowd.

Keep the melody completely original.
Do not imitate, reference, or clone any specific singer or copyrighted song.

Vocal direction:
- Energetic original male lead vocal (bright tenor, festive delivery)
- Female response vocals
- Catchy crowd-response chorus
- Original vocal performance only — do not imitate or clone any real singer
""".strip()

LYRICS = """
[Female Intro]
अरे सुनs हो जनता, अबकी बार,
काम के बोले गाँव-गँवार।
जनता के मन में एके बात होई,
JP भईया के जीत होई!

[Male Verse]
ढोलक बाजे धिनक-धिन,
गूँजे आवाज दिन-रात दिन।
जनता के साथ, जनता के मान,
JP भईया बनिहें शान!

[Chorus - Male + Female]
जीत होई, जीत होई,
JP भईया के जीत होई!
जनता जे कहे, उहे काम करीं,
दिल से जनता के मान करीं!

जीत होई, जीत होई,
JP भईया के जीत होई!
गाँव-गाँव गूँजे एके पुकार,
JP भईया के जय-जयकार!

[Dholak Break]
धिन ना, धिन ना, धा तिरकिट धा!
JP भईया के नारा लगा!
गाँव से शहर, गली से बाजार,
गूँज उठल बा एके पुकार!

[Final Chorus]
जीत होई! जीत होई!
JP भईया के जीत होई!
जनता के प्यार, जनता के साथ,
JP भईया के जीत होई!

[Reel Hook]
जनता जे कहे, उहे काम करीं,
दिल से जनता के सम्मान करीं!
गाँव-गाँव गूँजे एके बात,
JP भईया के जीत होई आज!
""".strip()

# Full-song generation can take several minutes.
REQUEST_TIMEOUT_MS = 600_000
POLL_INTERVAL_SECONDS = 8
MAX_POLL_ATTEMPTS = 90  # ~12 minutes of polling


class SongGenerationError(Exception):
    """Raised when music generation fails after handling known API errors."""


def load_api_key() -> str:
    """Load GEMINI_API_KEY from .env. Never log the key value."""
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_api_key_here":
        raise SongGenerationError(
            "GEMINI_API_KEY is missing. Create a .env file with "
            "GEMINI_API_KEY=your_key (see .env.example). Get a key from "
            "https://aistudio.google.com/apikey"
        )
    return api_key


def build_generation_prompt(
    *,
    title: str,
    music_prompt: str,
    lyrics: str | None,
) -> str:
    """Combine style instructions and optional custom lyrics for Lyria 3."""
    parts = [
        f"Song title: {title}",
        "Create a full-length song (about 2 to 3 minutes) with a clear structure.",
        music_prompt.strip(),
    ]
    if lyrics and lyrics.strip():
        # Official Lyria 3 docs: prefix custom lyrics with "Lyrics:" and
        # keep them separate from musical-direction instructions.
        parts.append("Use ONLY the following original lyrics. Do not rewrite them.")
        parts.append("Lyrics:")
        parts.append(lyrics.strip())
    return "\n\n".join(parts)


def create_client(api_key: str) -> genai.Client:
    """Official google-genai client with a long timeout for music jobs."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
    )


def _decode_audio_payload(data: Any) -> bytes | None:
    """Turn SDK audio payloads (bytes or Base64 string) into raw bytes."""
    if data is None:
        return None
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    if isinstance(data, str):
        payload = data.strip()
        if not payload:
            return None
        if payload.startswith("data:") and "," in payload:
            payload = payload.split(",", 1)[1]
        try:
            return base64.b64decode(payload, validate=False)
        except Exception:
            return payload.encode("utf-8")
    return None


def _audio_from_object(obj: Any) -> tuple[bytes | None, str | None]:
    """Extract (audio_bytes, mime_type) from Interaction / Content objects."""
    if obj is None:
        return None, None

    # Interactions convenience property: interaction.output_audio
    data = getattr(obj, "data", None)
    mime = getattr(obj, "mime_type", None) or getattr(obj, "mimeType", None)
    if data:
        decoded = _decode_audio_payload(data)
        if decoded:
            return decoded, mime

    inline = getattr(obj, "inline_data", None) or getattr(obj, "inlineData", None)
    if inline is not None:
        decoded = _decode_audio_payload(getattr(inline, "data", None))
        mime = (
            getattr(inline, "mime_type", None)
            or getattr(inline, "mimeType", None)
            or mime
        )
        if decoded:
            return decoded, mime

    audio = getattr(obj, "audio", None)
    if audio is not None and audio is not obj:
        return _audio_from_object(audio)

    return None, mime


def extract_audio_and_text(result: Any) -> tuple[bytes | None, str | None, str]:
    """Parse current Lyria response formats (Interactions + generateContent)."""
    audio_bytes: bytes | None = None
    mime_type: str | None = None
    text_chunks: list[str] = []

    def take_audio(candidate: Any) -> None:
        nonlocal audio_bytes, mime_type
        if audio_bytes:
            return
        data, mime = _audio_from_object(candidate)
        if data:
            audio_bytes = data
            mime_type = mime

    take_audio(getattr(result, "output_audio", None))

    for output in getattr(result, "outputs", None) or []:
        text = getattr(output, "text", None)
        if text:
            text_chunks.append(text)
        take_audio(output)

    for part in getattr(result, "parts", None) or []:
        text = getattr(part, "text", None)
        if text:
            text_chunks.append(text)
        take_audio(part)

    for candidate in getattr(result, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            text = getattr(part, "text", None)
            if text:
                text_chunks.append(text)
            take_audio(part)

    for step in getattr(result, "steps", None) or []:
        contents = getattr(step, "content", None) or getattr(step, "contents", None) or []
        if not isinstance(contents, list):
            contents = [contents]
        for block in contents:
            text = getattr(block, "text", None)
            if text:
                text_chunks.append(text)
            take_audio(block)
        take_audio(getattr(step, "model_output", None))

    extra = getattr(result, "model_extra", None) or {}
    if isinstance(extra, dict):
        for output in extra.get("outputs") or []:
            take_audio(output)

    return audio_bytes, mime_type, "\n".join(text_chunks).strip()


def _http_status(exc: Exception) -> int | None:
    for attr in ("code", "status_code", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
    return None


def _error_message(exc: Exception) -> str:
    """Human-readable error without leaking credentials."""
    message = str(exc)
    message = re.sub(r"key=[^&\s]+", "key=REDACTED", message, flags=re.I)
    message = re.sub(r"AIza[0-9A-Za-z_\-]{10,}", "REDACTED", message)
    return message


def handle_api_exception(exc: Exception) -> SongGenerationError:
    status = _http_status(exc)
    text = _error_message(exc).lower()

    if status in {401, 403} or "api key" in text or "permission" in text or "unauth" in text:
        return SongGenerationError(
            "Authentication failed. Check GEMINI_API_KEY in .env and that "
            "Lyria / Gemini API access is enabled for this key in Google AI Studio."
        )
    if status == 429 or "resource exhausted" in text or "quota" in text or "rate" in text:
        return SongGenerationError(
            "Rate limit or quota exceeded. Wait and retry, or check usage "
            "limits for Lyria 3 in Google AI Studio / Cloud billing."
        )
    if status == 404 or "not found" in text or "is not found" in text:
        return SongGenerationError(
            "Invalid model or endpoint. The configured Lyria model may have "
            "changed. See https://ai.google.dev/gemini-api/docs/music-generation "
            f"({_error_message(exc)})"
        )
    if isinstance(exc, (TimeoutError, ConnectionError)) or "timeout" in text or "timed out" in text:
        return SongGenerationError(
            "The request timed out or the network dropped. Full-length Lyria "
            "songs can take several minutes — retry, or use --clip for a 30s preview."
        )
    if status and status >= 500:
        return SongGenerationError(
            "Google's music API returned a server error. This is often "
            "temporary — wait and retry. "
            f"({_error_message(exc)})"
        )
    return SongGenerationError(f"Music generation failed: {_error_message(exc)}")


def _wav_response_format() -> dict[str, Any]:
    return {"audio": {"mime_type": "audio/wav"}}


def generate_via_interactions(
    client: genai.Client,
    model: str,
    prompt: str,
    *,
    want_wav: bool,
) -> Any:
    """Recommended current path: Interactions API (google-genai >= 2.3.0)."""
    kwargs: dict[str, Any] = {
        "model": model,
        "input": prompt,
        "background": True,
    }
    if want_wav:
        kwargs["response_format"] = _wav_response_format()

    try:
        interaction = client.interactions.create(**kwargs)
    except Exception:
        # Some SDK versions reject response_format or background on Lyria.
        kwargs.pop("response_format", None)
        kwargs.pop("background", None)
        interaction = client.interactions.create(**kwargs)

    status = getattr(interaction, "status", None)
    interaction_id = getattr(interaction, "id", None)

    if status in {None, "completed"} and extract_audio_and_text(interaction)[0]:
        return interaction

    if not interaction_id:
        return interaction

    print(f"Generation started (interaction id stored server-side). Polling until complete...")
    for _ in range(MAX_POLL_ATTEMPTS):
        latest = client.interactions.get(interaction_id)
        latest_status = getattr(latest, "status", None)
        if latest_status == "completed":
            return latest
        if latest_status == "failed":
            err = getattr(latest, "error", None)
            raise SongGenerationError(
                f"Background music generation failed: {_error_message(Exception(str(err)))}"
            )
        time.sleep(POLL_INTERVAL_SECONDS)

    raise SongGenerationError(
        "Timed out while polling the Interactions API. Retry, or use --clip."
    )


def generate_via_generate_content(
    client: genai.Client,
    model: str,
    prompt: str,
    *,
    want_wav: bool,
) -> Any:
    """Fallback: generateContent (still documented for Lyria 3)."""
    config_kwargs: dict[str, Any] = {
        "response_modalities": ["AUDIO", "TEXT"],
    }
    if want_wav:
        config_kwargs["response_format"] = _wav_response_format()

    try:
        return client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
    except Exception:
        return client.models.generate_content(
            model=model,
            contents=prompt,
        )


def generate_song(
    client: genai.Client,
    model: str,
    prompt: str,
    *,
    want_wav: bool,
) -> tuple[bytes, str | None, str]:
    """Call the current Lyria API and return audio bytes, MIME type, and text."""
    last_error: Exception | None = None

    for attempt, generator in enumerate(
        (generate_via_interactions, generate_via_generate_content),
        start=1,
    ):
        try:
            label = "Interactions API" if attempt == 1 else "generateContent API"
            print(f"Requesting audio via the {label}...")
            result = generator(client, model, prompt, want_wav=want_wav)
            audio_bytes, mime_type, lyrics_text = extract_audio_and_text(result)
            if audio_bytes:
                return audio_bytes, mime_type, lyrics_text
            last_error = SongGenerationError(
                f"{label} returned no audio. The prompt may have been blocked "
                "by safety filters, or the response format changed."
            )
            if attempt == 1:
                print(f"{last_error} Falling back to generateContent...")
                continue
        except SongGenerationError as exc:
            if attempt == 1:
                print(f"{exc} Falling back to generateContent...")
                last_error = exc
                continue
            raise
        except genai_errors.APIError as exc:
            mapped = handle_api_exception(exc)
            # Try the other documented API before giving up on auth/quota.
            if attempt == 1 and _http_status(exc) not in {401, 403, 429}:
                print(f"{mapped} Falling back to generateContent...")
                last_error = mapped
                continue
            raise mapped from exc
        except Exception as exc:
            mapped = handle_api_exception(exc)
            if attempt == 1:
                print(f"{mapped} Falling back to generateContent...")
                last_error = mapped
                continue
            raise mapped from exc

    raise last_error or SongGenerationError("Lyria returned no audio.")


def extension_for_mime(mime_type: str | None, audio_bytes: bytes) -> str:
    mime = (mime_type or "").lower()
    if "wav" in mime:
        return ".wav"
    if "mpeg" in mime or "mp3" in mime:
        return ".mp3"
    if audio_bytes.startswith(b"RIFF"):
        return ".wav"
    if audio_bytes[:3] == b"ID3" or audio_bytes[:2] == b"\xff\xfb":
        return ".mp3"
    return ".wav" if mime else ".mp3"


def save_audio(audio_bytes: bytes, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(audio_bytes)
    return destination


def slugify(value: str) -> str:
    cleaned = re.sub(r"[^\w\s-]", "", value, flags=re.UNICODE)
    cleaned = re.sub(r"[-\s]+", "_", cleaned).strip("_")
    return cleaned or "generated_song"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate an original song with Google Lyria 3. "
            "Default: Jeet Hoi — JP Bhaiya. Pass --prompt to generate any song."
        )
    )
    parser.add_argument(
        "--prompt",
        help="Custom music-style prompt. If omitted, the JP Bhaiya campaign song is used.",
    )
    parser.add_argument(
        "--lyrics",
        help="Custom lyrics (or path to a UTF-8 text file). Empty string skips lyrics.",
    )
    parser.add_argument("--title", default=None, help="Song title used in the prompt and filename.")
    parser.add_argument(
        "--clip",
        action="store_true",
        help="Use lyria-3-clip-preview (30-second MP3) instead of full-length Pro.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Ask for a prompt (and optional lyrics) in the terminal, then generate.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output file path. Extension is adjusted to match the audio format.",
    )
    return parser.parse_args()


def resolve_lyrics(raw: str | None, *, use_default: bool) -> str | None:
    if raw is None:
        return LYRICS if use_default else None
    if raw == "":
        return None
    path = Path(raw)
    if path.is_file():
        return path.read_text(encoding="utf-8")
    return raw


def main() -> int:
    args = parse_args()

    try:
        api_key = load_api_key()
    except SongGenerationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    music_prompt = MUSIC_PROMPT
    lyrics: str | None = LYRICS
    title = SONG_TITLE
    use_default_song = True

    if args.interactive:
        use_default_song = False
        print("Song Maker — describe the song you want (style, instruments, mood, BPM).")
        entered = input("Prompt: ").strip()
        if not entered:
            print("Error: a prompt is required.", file=sys.stderr)
            return 1
        music_prompt = entered
        title = input(f"Title [{title}]: ").strip() or "Custom Song"
        lyrics_input = input("Lyrics (leave blank to let Lyria write them, or a file path): ").strip()
        lyrics = resolve_lyrics(lyrics_input or None, use_default=False)
    elif args.prompt:
        use_default_song = False
        music_prompt = args.prompt
        title = args.title or "Custom Song"
        lyrics = resolve_lyrics(args.lyrics, use_default=False)
    else:
        if args.title:
            title = args.title
        if args.lyrics is not None:
            lyrics = resolve_lyrics(args.lyrics, use_default=True)

    model = os.getenv("LYRIA_MODEL", "").strip() or (
        LYRIA_CLIP_MODEL if args.clip else LYRIA_PRO_MODEL
    )
    want_wav = not args.clip and model == LYRIA_PRO_MODEL
    prompt = build_generation_prompt(title=title, music_prompt=music_prompt, lyrics=lyrics)

    print(f"Model: {model}")
    print(f"Title: {title}")
    print("Sending music-generation request (this can take several minutes)...")

    try:
        client = create_client(api_key)
        audio_bytes, mime_type, returned_text = generate_song(
            client,
            model,
            prompt,
            want_wav=want_wav,
        )
    except SongGenerationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    ext = extension_for_mime(mime_type, audio_bytes)
    if args.output:
        destination = args.output
        if destination.suffix.lower() not in {".wav", ".mp3"}:
            destination = destination.with_suffix(ext)
        elif destination.suffix.lower() != ext:
            destination = destination.with_suffix(ext)
    else:
        stem = DEFAULT_OUTPUT_STEM if use_default_song else slugify(title)
        destination = OUTPUT_DIR / f"{stem}{ext}"

    saved = save_audio(audio_bytes, destination)

    if returned_text:
        sidecar = saved.with_suffix(".txt")
        sidecar.write_text(returned_text, encoding="utf-8")
        print(f"Returned lyrics/structure saved to: {sidecar}")

    print(f"Success. Generated song saved to: {saved.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
