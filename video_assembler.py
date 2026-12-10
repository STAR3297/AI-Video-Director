import io
import os
import subprocess
from PIL import Image, ImageFilter, ImageOps, ImageEnhance, ImageDraw, ImageFont, ImageCms
from orientation_fixer import load_upright_image


def _convert_to_standard_srgb(img: Image.Image, raw_bytes_path: str) -> Image.Image:
    try:
        with Image.open(raw_bytes_path) as src:
            icc = src.info.get("icc_profile")
        if icc:
            src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            dst_profile = ImageCms.createProfile("sRGB")
            img = ImageCms.profileToProfile(img, src_profile, dst_profile, outputMode="RGB")
    except Exception:
        pass
    return img


def render_title_card(text: str, subtitle: str, out_path: str):
    canvas_w, canvas_h = 1920, 1080
    card = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
    draw = ImageDraw.Draw(card)
    draw.rectangle([70, 70, canvas_w - 70, canvas_h - 70], outline=(190, 165, 110), width=3)

    title_font = ImageFont.load_default(size=64)
    sub_font = ImageFont.load_default(size=32)

    t_bbox = draw.textbbox((0, 0), text, font=title_font)
    tw, th = t_bbox[2] - t_bbox[0], t_bbox[3] - t_bbox[1]
    draw.text(((canvas_w - tw) // 2, (canvas_h - th) // 2 - 30), text, fill=(248, 245, 238), font=title_font)

    s_bbox = draw.textbbox((0, 0), subtitle, font=sub_font)
    sw = s_bbox[2] - s_bbox[0]
    draw.text(((canvas_w - sw) // 2, (canvas_h // 2) + 45), subtitle, fill=(205, 185, 135), font=sub_font)

    card.save(out_path, quality=96)


def render_framed_fullscreen(
    image_path: str,
    rotate_ccw: int,
    out_path: str,
):
    canvas_w, canvas_h = 1920, 1080
    raw = load_upright_image(image_path, precomputed_angle=rotate_ccw)
    raw = _convert_to_standard_srgb(raw, image_path)

    max_photo_w, max_photo_h, max_scale = 1620, 880, 1.35
    target_w = min(max_photo_w, int(raw.width * max_scale))
    target_h = min(max_photo_h, int(raw.height * max_scale))
    fg = ImageOps.contain(raw, (target_w, target_h), method=Image.Resampling.LANCZOS)

    bg = ImageOps.fit(raw, (canvas_w, canvas_h), method=Image.Resampling.BILINEAR)
    bg = bg.filter(ImageFilter.GaussianBlur(radius=45))
    bg = ImageEnhance.Brightness(bg).enhance(0.45)

    framed = ImageOps.expand(fg, border=2, fill=(220, 220, 220))
    framed = ImageOps.expand(framed, border=(20, 20, 20, 20), fill=(250, 250, 250))

    x = (canvas_w - framed.width) // 2
    y = (canvas_h - framed.height) // 2

    shadow_layer = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow_layer)
    shadow_draw.rectangle(
        [x + 10, y + 14, x + framed.width + 10, y + framed.height + 14],
        fill=(0, 0, 0, 165),
    )
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=18))

    composite = bg.convert("RGBA")
    composite = Image.alpha_composite(composite, shadow_layer)
    composite.paste(framed, (x, y))
    composite.convert("RGB").save(out_path, quality=96, subsampling=0)


def render_video_segment(
    src_video: str,
    slide_idx: int,
    dur: float,
    rotate_ccw: int = 0,
    temp_dir: str = "temp_assets",
    fps: int = 24,
) -> str:
    """
    Normalizes an input video clip to 1920x1080 @ 24fps (BT.709, yuv420p) over a
    blurred ambient background so vertical or horizontal videos crossfade smoothly with photos.
    """
    os.makedirs(temp_dir, exist_ok=True)
    clip_mp4 = os.path.abspath(os.path.join(temp_dir, f"seg_{slide_idx:04d}.mp4"))
    dur = max(1.8, float(dur))

    rot_filter = ""
    if rotate_ccw == 90:
        rot_filter = "transpose=2,"
    elif rotate_ccw == 180:
        rot_filter = "transpose=1,transpose=1,"
    elif rotate_ccw == 270:
        rot_filter = "transpose=1,"

    vf_norm = (
        f"[0:v]{rot_filter}split[bg][fg];"
        "[bg]scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,boxblur=25:5,eq=brightness=-0.15[bg_blur];"
        "[fg]scale=1620:880:force_original_aspect_ratio=decrease[fg_scaled];"
        "[bg_blur][fg_scaled]overlay=(W-w)/2:(H-h)/2,"
        f"fps={fps},scale=in_color_matrix=auto:out_color_matrix=bt709,format=yuv420p[vout]"
    )

    cmd = [
        "ffmpeg", "-y", "-i", os.path.abspath(src_video),
        "-t", f"{dur:.3f}",
        "-filter_complex", vf_norm,
        "-map", "[vout]",
        "-an",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "19",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        clip_mp4,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg video clip error on slide {slide_idx}:\n{res.stderr}")
    return clip_mp4


def render_single_segment(
    src_img: str,
    slide_idx: int,
    dur: float,
    rotate_ccw: int,
    temp_dir: str = "temp_assets",
    fps: int = 24,
    is_video: bool = False,
) -> str:
    if is_video:
        return render_video_segment(src_img, slide_idx, dur, rotate_ccw, temp_dir, fps)

    os.makedirs(temp_dir, exist_ok=True)
    frame_jpg = os.path.abspath(os.path.join(temp_dir, f"framed_{slide_idx:04d}.jpg"))
    clip_mp4 = os.path.abspath(os.path.join(temp_dir, f"seg_{slide_idx:04d}.mp4"))

    render_framed_fullscreen(src_img, rotate_ccw, frame_jpg)

    dur = max(1.8, float(dur))
    total_frames = int(round(dur * fps))
    zoom_expr = "min(zoom+0.0004,1.04)" if slide_idx % 2 == 0 else "if(lte(on,1),1.04,max(zoom-0.0004,1.0))"

    vf_zoom = (
        f"zoompan=z='{zoom_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
        f":d={total_frames}:s=1920x1080:fps={fps},"
        f"scale=in_color_matrix=auto:out_color_matrix=bt709,"
        f"format=yuv420p"
    )

    seg_cmd = [
        "ffmpeg", "-y", "-i", frame_jpg, "-vf", vf_zoom,
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "19",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-t", f"{dur:.3f}", clip_mp4,
    ]
    res = subprocess.run(seg_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg segment error on slide {slide_idx}:\n{res.stderr}")
    return clip_mp4


def merge_segments_with_audio(
    clip_paths: list[str],
    soundtrack_path: str,
    output_video: str = "reunion_tribute.mp4",
    temp_dir: str = "temp_assets",
    durations: list[float] | None = None,
    xfade_sec: float = 0.45,
) -> str:
    abs_soundtrack = os.path.abspath(soundtrack_path)
    abs_output = os.path.abspath(output_video)

    if len(clip_paths) == 1 or not durations:
        concat_txt = os.path.abspath(os.path.join(temp_dir, "segments_list.txt"))
        with open(concat_txt, "w", encoding="utf-8") as f:
            for cp in clip_paths:
                safe_clip = os.path.abspath(cp).replace("\\", "/")
                f.write(f"file '{safe_clip}'\n")
        cmd = [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", concat_txt, "-i", abs_soundtrack,
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", abs_output,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg merge error:\n{res.stderr}")
        return abs_output

    batch_files = []
    batch_durations = []
    chunk_size = 20

    for b_idx in range(0, len(clip_paths), chunk_size):
        sub_clips = clip_paths[b_idx : b_idx + chunk_size]
        sub_durs = durations[b_idx : b_idx + chunk_size]
        if len(sub_clips) == 1:
            batch_files.append(sub_clips[0])
            batch_durations.append(sub_durs[0])
            continue

        batch_out = os.path.abspath(os.path.join(temp_dir, f"xfade_batch_{b_idx // chunk_size}.mp4"))
        inputs = []
        for cp in sub_clips:
            inputs.extend(["-i", os.path.abspath(cp)])

        filter_parts = []
        offset = sub_durs[0] - xfade_sec
        prev_label = "[0:v]"
        for i in range(1, len(sub_clips)):
            out_label = f"[v{i}]" if i < len(sub_clips) - 1 else "[vout]"
            filter_parts.append(
                f"{prev_label}[{i}:v]xfade=transition=fade:duration={xfade_sec}:offset={max(0.1, offset):.3f}{out_label}"
            )
            prev_label = out_label
            if i < len(sub_clips) - 1:
                offset += sub_durs[i] - xfade_sec

        cmd = [
            "ffmpeg", "-y", *inputs,
            "-filter_complex", ";".join(filter_parts),
            "-map", "[vout]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-pix_fmt", "yuv420p",
            batch_out,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg xfade batch error:\n{res.stderr}")

        total_batch_dur = sum(sub_durs) - xfade_sec * (len(sub_clips) - 1)
        batch_files.append(batch_out)
        batch_durations.append(total_batch_dur)

    if len(batch_files) == 1:
        final_cmd = [
            "ffmpeg", "-y", "-i", batch_files[0], "-i", abs_soundtrack,
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", abs_output,
        ]
    else:
        inputs = []
        for bf in batch_files:
            inputs.extend(["-i", bf])
        filter_parts = []
        offset = batch_durations[0] - xfade_sec
        prev_label = "[0:v]"
        for i in range(1, len(batch_files)):
            out_label = f"[v{i}]" if i < len(batch_files) - 1 else "[vout]"
            filter_parts.append(
                f"{prev_label}[{i}:v]xfade=transition=fade:duration={xfade_sec}:offset={max(0.1, offset):.3f}{out_label}"
            )
            prev_label = out_label
            if i < len(batch_files) - 1:
                offset += batch_durations[i] - xfade_sec

        final_cmd = [
            "ffmpeg", "-y", *inputs, "-i", abs_soundtrack,
            "-filter_complex", ";".join(filter_parts),
            "-map", "[vout]", "-map", f"{len(batch_files)}:a",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-c:a", "aac", "-b:a", "192k", "-shortest", abs_output,
        ]

    final_res = subprocess.run(final_cmd, capture_output=True, text=True)
    if final_res.returncode != 0:
        raise RuntimeError(f"FFmpeg final xfade error:\n{final_res.stderr}")
    return abs_output


def assemble_reunion_video(
    storyboard: dict,
    soundtrack_path: str,
    photos_dir: str = "sample_photos",
    output_video: str = "reunion_tribute.mp4",
    temp_dir: str = "temp_assets",
    progress_callback=None,
) -> tuple[str, list[dict]]:
    os.makedirs(temp_dir, exist_ok=True)
    all_slides = []
    for act in storyboard.get("acts", []):
        for s in act.get("slides", []):
            src_img = os.path.join(photos_dir, s["filename"])
            if os.path.exists(src_img):
                all_slides.append({
                    "src_img": src_img,
                    "filename": s["filename"],
                    "duration": max(2.0, float(s.get("duration", 3.5))),
                    "rotate_ccw": int(s.get("rotate_ccw", 0)),
                    "scene_tag": s.get("scene_tag", "candid"),
                    "is_video": bool(s.get("is_video", False)),
                })

    rendered_slides = []
    clip_paths = []
    durations = []
    total = len(all_slides)

    title_jpg = os.path.abspath(os.path.join(temp_dir, "card_open.jpg"))
    title_mp4 = os.path.abspath(os.path.join(temp_dir, "card_open.mp4"))
    render_title_card(
        storyboard.get("title_card", "Reunion Memories"),
        f"{total} Curated Moments",
        title_jpg,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loop", "1", "-i", title_jpg, "-t", "3.0",
            "-vf", "fps=24,format=yuv420p", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "19", title_mp4,
        ],
        capture_output=True,
        check=True,
    )
    clip_paths.append(title_mp4)
    durations.append(3.0)

    for idx, slide in enumerate(all_slides):
        if progress_callback:
            media_kind = "VIDEO" if slide["is_video"] else "PHOTO"
            progress_callback(idx, total, f"[{media_kind} | {slide['scene_tag']}] {slide['filename']}")

        clip_mp4 = render_single_segment(
            src_img=slide["src_img"],
            slide_idx=idx,
            dur=slide["duration"],
            rotate_ccw=slide["rotate_ccw"],
            temp_dir=temp_dir,
            is_video=slide["is_video"],
        )
        slide["idx"] = idx
        slide["clip_mp4"] = clip_mp4
        rendered_slides.append(slide)
        clip_paths.append(clip_mp4)
        durations.append(slide["duration"])

    close_jpg = os.path.abspath(os.path.join(temp_dir, "card_close.jpg"))
    close_mp4 = os.path.abspath(os.path.join(temp_dir, "card_close.mp4"))
    render_title_card(
        storyboard.get("closing_card", "Here's to Lifelong Friendship"),
        "Created with AI Video Director",
        close_jpg,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loop", "1", "-i", close_jpg, "-t", "3.5",
            "-vf", "fps=24,format=yuv420p", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "19", close_mp4,
        ],
        capture_output=True,
        check=True,
    )
    clip_paths.append(close_mp4)
    durations.append(3.5)

    final_mp4 = merge_segments_with_audio(
        clip_paths,
        soundtrack_path,
        output_video,
        temp_dir,
        durations=durations,
    )
    return final_mp4, rendered_slides