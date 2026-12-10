import os
import yt_dlp
from moviepy import AudioFileClip, concatenate_audioclips
from moviepy.audio.fx import AudioFadeIn, AudioFadeOut


def download_audio_track(song_query_or_url: str, output_name: str, out_dir: str = "temp_assets") -> str:
    """Downloads full audio as MP3 from either a direct URL or a song name search."""
    os.makedirs(out_dir, exist_ok=True)
    output_template = os.path.join(out_dir, f"{output_name}.%(ext)s")
    final_mp3 = os.path.join(out_dir, f"{output_name}.mp3")

    if os.path.exists(final_mp3):
        return final_mp3

    target = song_query_or_url.strip()
    if not target.startswith(("http://", "https://")):
        target = f"ytsearch1:{target} official audio"

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": True,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([target])

    return final_mp3


def prepare_full_soundtrack(
    song_inputs: list[str],
    use_full_songs: bool = True,
    max_seconds_per_song: int = 120,
    out_dir: str = "temp_assets",
) -> tuple[str, list[dict]]:
    """
    Downloads all requested songs, blends them with 2-second crossfades,
    and returns (mixed_mp3_path, list of track durations) so the video length
    matches the complete music mix.
    """
    clips = []
    track_info = []

    for idx, query in enumerate(song_inputs):
        mp3_path = download_audio_track(query, f"song_{idx}", out_dir)
        clip = AudioFileClip(mp3_path)

        if not use_full_songs and clip.duration > max_seconds_per_song:
            # Take best highlight section (starting at 20s) if user wants a shorter medley
            start = min(20, max(0, clip.duration - max_seconds_per_song))
            clip = clip.subclipped(start, start + max_seconds_per_song)

        clip = clip.with_effects([AudioFadeIn(2.0), AudioFadeOut(2.0)])
        clips.append(clip)
        track_info.append({"song": query, "duration": float(clip.duration)})

    mixed = concatenate_audioclips(clips)
    mixed_path = os.path.join(out_dir, "full_mixed_soundtrack.mp3")
    mixed.write_audiofile(mixed_path, logger=None)
    return mixed_path, track_info