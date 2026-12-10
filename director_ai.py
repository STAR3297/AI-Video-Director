import os
import io
import re
import json
import base64
import numpy as np
from PIL import Image, ImageFilter, ImageStat, ImageDraw, ImageFont
from groq import Groq
from dotenv import load_dotenv
from orientation_fixer import detect_orientations_batch, load_upright_image

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=15.0)

SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def get_folder_photos(folder_path: str) -> list[str]:
    found = []
    for root, _, files in os.walk(folder_path):
        for fname in sorted(files):
            if fname.lower().endswith(SUPPORTED_EXTS):
                found.append(os.path.join(root, fname))
    return found


def compute_visual_fingerprint(image_path: str, angle_ccw: int) -> tuple[float, int, np.ndarray]:
    try:
        img = load_upright_image(image_path, precomputed_angle=angle_ccw)
        pixel_area = img.width * img.height
        gray = img.convert("L").resize((256, 256))
        brightness = ImageStat.Stat(gray).mean[0]
        if brightness < 20 or brightness > 248:
            return 0.0, 0, np.array([])

        edges = gray.filter(ImageFilter.FIND_EDGES)
        sharpness = ImageStat.Stat(edges).stddev[0]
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


def classify_scenes_with_groq_vision(photo_items: list[tuple[str, int]]) -> dict[str, str]:
    """
    Uses Groq Vision (qwen/qwen3.8-27b) on 3x3 contact sheets to classify each photo into
    semantic narrative chapters: 'archival', 'candid', 'group', or 'celebration'.
    """
    scene_tags = {p: "candid" for p, _ in photo_items}

    for start in range(0, len(photo_items), 9):
        chunk = photo_items[start : start + 9]
        cols = 3
        rows = (len(chunk) + cols - 1) // cols
        cell_size = 280
        sheet = Image.new("RGB", (cols * cell_size, rows * cell_size), (20, 20, 20))
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default(size=22)

        for idx, (path, angle) in enumerate(chunk):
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
            f"Classify each numbered photo (#0 to #{len(chunk)-1}) into ONE semantic category "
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
    """Generates a concise opening title and closing tribute line via Groq Llama-3.3-70B."""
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
    all_photos = get_folder_photos(folder_path)
    if not all_photos:
        raise ValueError(f"No images found inside folder: {folder_path}")

    orientation_angles = detect_orientations_batch(all_photos)

    candidates = []
    for p in all_photos:
        angle = orientation_angles.get(p, 0)
        q_score, dhash_int, hist = compute_visual_fingerprint(p, angle)
        if q_score > 0:
            candidates.append((q_score, dhash_int, hist, p, angle))

    candidates.sort(key=lambda x: x[0], reverse=True)

    unique_sharp = []
    seen_fingerprints = []
    for q_score, dhash_int, hist, p, angle in candidates:
        if remove_duplicates and is_visual_duplicate(dhash_int, hist, seen_fingerprints):
            continue
        seen_fingerprints.append((dhash_int, hist))
        unique_sharp.append((p, angle))
        if len(unique_sharp) >= max_photos_to_use:
            break

    # Semantic Scene Classification + Narrative Arc Ordering:
    # Act 1: archival -> Act 2: candid -> Act 3: group -> Act 4: celebration
    scene_map = classify_scenes_with_groq_vision(unique_sharp)
    arc_order = {"archival": 0, "candid": 1, "group": 2, "celebration": 3}
    sequenced_photos = sorted(
        unique_sharp,
        key=lambda item: (arc_order.get(scene_map.get(item[0], "candid"), 1), item[0]),
    )

    title_text, closing_text = generate_narrative_cards(
        event_description, [t["song"] for t in track_info]
    )

    total_photos = len(sequenced_photos)
    total_audio_sec = sum(t["duration"] for t in track_info)
    avg_slide_duration = max(2.2, total_audio_sec / max(1, total_photos))

    acts = []
    photo_cursor = 0

    for idx, track in enumerate(track_info):
        if photo_cursor >= total_photos:
            break

        if idx == len(track_info) - 1:
            assigned_photos = sequenced_photos[photo_cursor:]
        else:
            share = max(1, round((track["duration"] / total_audio_sec) * total_photos))
            assigned_photos = sequenced_photos[photo_cursor : photo_cursor + share]

        photo_cursor += len(assigned_photos)
        exact_dur = track["duration"] / max(1, len(assigned_photos))

        slides = []
        for full_path, angle in assigned_photos:
            slides.append(
                {
                    "filename": os.path.relpath(full_path, folder_path),
                    "duration": round(exact_dur, 3),
                    "rotate_ccw": angle,
                    "scene_tag": scene_map.get(full_path, "candid"),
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
        "total_photos_used": total_photos,
        "duplicates_removed": len(candidates) - len(unique_sharp),
        "total_video_seconds": round(total_audio_sec, 1),
        "avg_seconds_per_photo": round(avg_slide_duration, 2),
        "acts": acts,
    }