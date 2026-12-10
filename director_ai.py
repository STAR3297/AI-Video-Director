import os
import io
import re
import json
import base64
import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageStat, ImageDraw, ImageFont
from groq import Groq
from dotenv import load_dotenv
from orientation_fixer import detect_orientations_batch, load_upright_image

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=15.0)

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm")
SUPPORTED_EXTS = IMAGE_EXTS + VIDEO_EXTS


def is_video_file(path: str) -> bool:
    return path.lower().endswith(VIDEO_EXTS)


def get_folder_photos(folder_path: str) -> list[str]:
    """Returns all supported images and video clips in the folder."""
    found = []
    for root, _, files in os.walk(folder_path):
        for fname in sorted(files):
            if fname.lower().endswith(SUPPORTED_EXTS):
                found.append(os.path.join(root, fname))
    return found


def extract_video_preview_frame(video_path: str) -> Image.Image:
    """Extracts the middle frame of a video clip as a PIL RGB Image."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        return Image.new("RGB", (640, 360), (24, 24, 28))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def get_video_duration(video_path: str, max_clip_sec: float = 6.0) -> float:
    """Returns video duration in seconds, capped between 2.0s and max_clip_sec."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    dur = frames / fps if fps > 0 else 4.0
    return round(min(max_clip_sec, max(2.0, dur)), 2)


def compute_visual_fingerprint(media_path: str, angle_ccw: int) -> tuple[float, int, np.ndarray]:
    try:
        if is_video_file(media_path):
            img = extract_video_preview_frame(media_path)
        else:
            img = load_upright_image(media_path, precomputed_angle=angle_ccw)

        pixel_area = img.width * img.height
        gray = img.convert("L").resize((256, 256))
        brightness = ImageStat.Stat(gray).mean[0]
        if brightness < 15 or brightness > 250:
            return 0.0, 0, np.array([])

        edges = gray.filter(ImageFilter.FIND_EDGES)
        sharpness = max(1.0, ImageStat.Stat(edges).stddev[0])
        quality_score = sharpness * (1.0 + np.log1p(pixel_area / 100000.0))

        small = gray.resize((9, 8))
        pixels = list(small.getdata())
        dhash_int = 0
        for row in range(8):
            for col in range(8):
                dhash_int = (dhash_int << 1) | (
                    1 if pixels[row * 9 + col] > pixels[row * 9 + col + 1] else 0
                )

        rgb_small = np.asarray(img.resize((64, 64)), dtype=np.float32)
        hist, _ = np.histogramdd(
            rgb_small.reshape(-1, 3),
            bins=(8, 8, 8),
            range=((0, 256), (0, 256), (0, 256)),
        )
        hist = hist.flatten()
        norm = np.linalg.norm(hist)
        if norm > 0:
            hist = hist / norm

        return quality_score, dhash_int, hist
    except Exception:
        return 0.0, 0, np.array([])


def is_visual_duplicate(
    new_hash: int,
    new_hist: np.ndarray,
    seen_records: list[tuple[int, np.ndarray]],
    max_hamming: int = 10,
    min_hist_sim: float = 0.96,
) -> bool:
    for prev_hash, prev_hist in seen_records:
        hamming = (new_hash ^ prev_hash).bit_count()
        if hamming <= max_hamming:
            return True
        if hamming <= 16 and new_hist.size > 0 and prev_hist.size > 0:
            if float(np.dot(new_hist, prev_hist)) >= min_hist_sim:
                return True
    return False


def classify_scenes_with_groq_vision(media_items: list[tuple[str, int]]) -> dict[str, str]:
    """
    Uses Groq Vision (qwen/qwen3.8-27b) on 3x3 contact sheets to classify photos and
    video thumbnails into semantic chapters: 'archival', 'candid', 'group', or 'celebration'.
    """
    scene_tags = {p: "candid" for p, _ in media_items}

    for start in range(0, len(media_items), 9):
        chunk = media_items[start : start + 9]
        cols = 3
        rows = (len(chunk) + cols - 1) // cols
        cell_size = 280
        sheet = Image.new("RGB", (cols * cell_size, rows * cell_size), (20, 20, 20))
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default(size=22)

        for idx, (path, angle) in enumerate(chunk):
            if is_video_file(path):
                img = extract_video_preview_frame(path)
            else:
                img = load_upright_image(path, precomputed_angle=angle)

            img.thumbnail((cell_size - 12, cell_size - 32), Image.Resampling.LANCZOS)
            r, c = divmod(idx, cols)
            x0, y0 = c * cell_size, r * cell_size
            sheet.paste(img, (x0 + (cell_size - img.width) // 2, y0 + 28))
            draw.rectangle([(x0, y0), (x0 + 56, y0 + 26)], fill=(0, 0, 0))
            draw.text((x0 + 6, y0 + 2), f"#{idx}", fill=(255, 225, 90), font=font)

        buf = io.BytesIO()
        sheet.save(buf, format="JPEG", quality=82)
        b64_sheet = base64.b64encode(buf.getvalue()).decode("utf-8")

        prompt = (
            f"Classify each numbered frame (#0 to #{len(chunk)-1}) into ONE semantic category "
            "for video storytelling: 'archival' (old/vintage/formal portraits), "
            "'candid' (casual conversations, smiles, small pairs), "
            "'group' (large batch/team group photos), or 'celebration' (stage, cake, cheering, festive). "
            "Reply ONLY with valid JSON: {\"scenes\": {\"0\": \"group\", ...}}"
        )

        try:
            res = client.chat.completions.create(
                model="qwen/qwen3.8-27b",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_sheet}"}},
                        ],
                    }
                ],
                temperature=0.1,
                max_tokens=512,
            )
            raw = res.choices[0].message.content or ""
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0)).get("scenes", {})
                for idx, (path, _) in enumerate(chunk):
                    tag = str(parsed.get(str(idx), "candid")).lower().strip()
                    if tag in ("archival", "candid", "group", "celebration"):
                        scene_tags[path] = tag
        except Exception:
            break

    return scene_tags


def generate_narrative_cards(event_description: str, song_names: list[str]) -> tuple[str, str]:
    try:
        res = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": "Generate a short video title (max 7 words) and closing line (max 10 words). Reply ONLY in JSON: {\"title\": \"...\", \"closing\": \"...\"}",
                },
                {
                    "role": "user",
                    "content": f"Event: {event_description}\nSoundtrack: {', '.join(song_names)}",
                },
            ],
            temperature=0.3,
            response_format={"type": "json_object"},
        )
        data = json.loads(res.choices[0].message.content)
        return data.get("title", "Memories That Last Forever"), data.get("closing", "Here's to Lifelong Friendship")
    except Exception:
        return "Memories That Last Forever", "Here's to Lifelong Friendship"


def build_full_length_storyboard(
    folder_path: str,
    event_description: str,
    track_info: list[dict],
    max_photos_to_use: int = 120,
    remove_duplicates: bool = True,
) -> dict:
    all_media = get_folder_photos(folder_path)
    if not all_media:
        raise ValueError(f"No supported images or videos found inside folder: {folder_path}")

    image_only = [p for p in all_media if not is_video_file(p)]
    orientation_angles = detect_orientations_batch(image_only) if image_only else {}

    candidates = []
    for p in all_media:
        angle = 0 if is_video_file(p) else orientation_angles.get(p, 0)
        q_score, dhash_int, hist = compute_visual_fingerprint(p, angle)
        if q_score > 0:
            candidates.append((q_score, dhash_int, hist, p, angle))

    candidates.sort(key=lambda x: x[0], reverse=True)

    unique_sharp = []
    seen_fingerprints = []
    for q_score, dhash_int, hist, p, angle in candidates:
        if remove_duplicates and not is_video_file(p):
            if is_visual_duplicate(dhash_int, hist, seen_fingerprints):
                continue
        seen_fingerprints.append((dhash_int, hist))
        unique_sharp.append((p, angle))
        if len(unique_sharp) >= max_photos_to_use:
            break

    scene_map = classify_scenes_with_groq_vision(unique_sharp)
    arc_order = {"archival": 0, "candid": 1, "group": 2, "celebration": 3}
    sequenced_media = sorted(
        unique_sharp,
        key=lambda item: (arc_order.get(scene_map.get(item[0], "candid"), 1), item[0]),
    )

    title_text, closing_text = generate_narrative_cards(
        event_description, [t["song"] for t in track_info]
    )

    total_items = len(sequenced_media)
    total_audio_sec = sum(t["duration"] for t in track_info)
    avg_slide_duration = max(2.2, total_audio_sec / max(1, total_items))

    acts = []
    cursor = 0

    for idx, track in enumerate(track_info):
        if cursor >= total_items:
            break

        if idx == len(track_info) - 1:
            assigned_items = sequenced_media[cursor:]
        else:
            share = max(1, round((track["duration"] / total_audio_sec) * total_items))
            assigned_items = sequenced_media[cursor : cursor + share]

        cursor += len(assigned_items)
        default_dur = track["duration"] / max(1, len(assigned_items))

        slides = []
        for full_path, angle in assigned_items:
            vid_flag = is_video_file(full_path)
            dur = get_video_duration(full_path) if vid_flag else round(default_dur, 3)
            slides.append(
                {
                    "filename": os.path.relpath(full_path, folder_path),
                    "duration": dur,
                    "rotate_ccw": angle,
                    "scene_tag": scene_map.get(full_path, "candid"),
                    "is_video": vid_flag,
                }
            )

        acts.append(
            {
                "song": track["song"],
                "track_duration": round(track["duration"], 1),
                "slides": slides,
            }
        )

    return {
        "title_card": title_text,
        "closing_card": closing_text,
        "total_photos_used": total_items,
        "duplicates_removed": len(candidates) - len(unique_sharp),
        "total_video_seconds": round(total_audio_sec, 1),
        "avg_seconds_per_photo": round(avg_slide_duration, 2),
        "acts": acts,
    }