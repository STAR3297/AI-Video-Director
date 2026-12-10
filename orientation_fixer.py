import os
import io
import re
import json
import base64
import hashlib
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont
from groq import Groq, RateLimitError
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=12.0)

ORIENT_CACHE_FILE = "orientation_cache.json"

try:
    import cv2

    _cascade_cls = getattr(cv2, "CascadeClassifier", None) or getattr(
        getattr(cv2, "objdetect", None), "CascadeClassifier", None
    )
    _xml_path = getattr(getattr(cv2, "data", None), "haarcascades", "") + "haarcascade_frontalface_default.xml"
    FACE_CASCADE = _cascade_cls(_xml_path) if (_cascade_cls and _xml_path) else None
except Exception:
    cv2 = None
    FACE_CASCADE = None


def file_sig(path: str) -> str:
    st = os.stat(path)
    return hashlib.md5(f"{path}:{st.st_size}:{st.st_mtime}".encode()).hexdigest()


def load_orient_cache() -> dict:
    if os.path.exists(ORIENT_CACHE_FILE):
        with open(ORIENT_CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_orient_cache(cache: dict):
    with open(ORIENT_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)


def set_manual_orientation(path: str, angle_ccw: int):
    cache = load_orient_cache()
    cache[file_sig(path)] = int(angle_ccw) % 360
    save_orient_cache(cache)


def _opencv_face_consensus(img: Image.Image) -> tuple[int, bool]:
    """
    Uses OpenCV frontal face detection across 0, 90, 180, 270 degrees.
    Returns (angle_ccw, is_confident). Never guesses blindly when 0 faces are found!
    """
    if FACE_CASCADE is None or FACE_CASCADE.empty():
        return 0, False

    preview = img.copy()
    preview.thumbnail((420, 420))
    gray = cv2.cvtColor(np.asarray(preview, dtype=np.uint8), cv2.COLOR_RGB2GRAY)

    counts = {}
    for angle in (0, 90, 180, 270):
        rot_gray = np.rot90(gray, k=angle // 90) if angle else gray
        faces = FACE_CASCADE.detectMultiScale(
            rot_gray, scaleFactor=1.12, minNeighbors=5, minSize=(24, 24)
        )
        counts[angle] = len(faces)

    best_angle = max(counts, key=counts.get)
    best_count = counts[best_angle]

    # Confident if 0 deg already has faces, or a rotated angle clearly beats 0 deg
    if best_angle == 0 and best_count >= 1:
        return 0, True
    if best_angle != 0 and best_count >= 2 and best_count > counts[0] + 1:
        return best_angle, True

    return 0, False


def detect_orientations_batch(photo_paths: list[str]) -> dict[str, int]:
    """
    Hybrid AI + OpenCV Orientation Pipeline:
    1. Reuses any cached or manually fixed angles in orientation_cache.json.
    2. Runs fast local OpenCV face consensus first (0 API tokens).
    3. Sends ONLY ambiguous/scanned photos (where OpenCV wasn't sure) to Groq Vision
       in 3x3 grids so Groq AI and local CV work together cleanly.
    """
    cache = load_orient_cache()
    result_angles = {}
    needs_ai = []

    for p in photo_paths:
        sig = file_sig(p)
        if sig in cache:
            result_angles[p] = int(cache[sig])
            continue

        raw_img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        cv_angle, confident = _opencv_face_consensus(raw_img)
        if confident:
            cache[sig] = cv_angle
            result_angles[p] = cv_angle
        else:
            needs_ai.append((p, sig))

    save_orient_cache(cache)

    vision_unavailable = False
    for start in range(0, len(needs_ai), 9):
        chunk = needs_ai[start : start + 9]
        angles_map = None

        if not vision_unavailable:
            cols = 3
            rows = (len(chunk) + cols - 1) // cols
            cell_size = 320
            sheet = Image.new("RGB", (cols * cell_size, rows * cell_size), (25, 25, 25))
            draw = ImageDraw.Draw(sheet)
            font = ImageFont.load_default(size=26)

            for idx, (path, _) in enumerate(chunk):
                img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
                img.thumbnail((cell_size - 16, cell_size - 38), Image.Resampling.LANCZOS)
                r, c = divmod(idx, cols)
                x0, y0 = c * cell_size, r * cell_size
                sheet.paste(img, (x0 + (cell_size - img.width) // 2, y0 + 32))
                draw.rectangle([(x0, y0), (x0 + 68, y0 + 30)], fill=(0, 0, 0))
                draw.text((x0 + 8, y0 + 2), f"#{idx}", fill=(255, 230, 80), font=font)

            buf = io.BytesIO()
            sheet.save(buf, format="JPEG", quality=85)
            b64_sheet = base64.b64encode(buf.getvalue()).decode("utf-8")

            prompt = (
                f"Inspect each numbered reunion photo (#0 to #{len(chunk)-1}) in this 3x3 grid. "
                "Only rotate a photo if people/heads are clearly sideways or upside-down; otherwise return 0. "
                "Counter-clockwise degrees to stand upright: 0 (upright), 90 (heads pointing RIGHT), "
                "180 (upside-down), 270 (heads pointing LEFT). "
                "Reply ONLY in JSON: {\"angles\": {\"0\": 0, \"1\": 90, ...}}"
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
                    temperature=0.05,
                    max_tokens=1024,
                )
                raw = res.choices[0].message.content or ""
                match = re.search(r"\{.*\}", raw, re.DOTALL)
                if match:
                    angles_map = json.loads(match.group(0)).get("angles", {})
            except (RateLimitError, Exception):
                vision_unavailable = True

        for idx, (path, sig) in enumerate(chunk):
            # Default to 0 (upright) rather than guessing blindly if AI is unavailable
            angle = int(angles_map.get(str(idx), 0)) if (angles_map and str(idx) in angles_map) else 0
            if angle not in (0, 90, 180, 270):
                angle = 0
            cache[sig] = angle
            result_angles[path] = angle

        save_orient_cache(cache)

    return result_angles


def load_upright_image(image_path: str, precomputed_angle: int | None = None) -> Image.Image:
    img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    angle = precomputed_angle
    if angle is None:
        angle = detect_orientations_batch([image_path]).get(image_path, 0)
    if angle in (90, 180, 270):
        img = img.rotate(angle, expand=True)
    return img