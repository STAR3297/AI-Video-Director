import os
import streamlit as st
import streamlit.components.v1 as components
from director_ai import (
    get_folder_photos,
    build_full_length_storyboard,
    extract_video_preview_frame,
)
from audio_fetcher import prepare_full_soundtrack
from video_assembler import (
    assemble_reunion_video,
    render_single_segment,
    merge_segments_with_audio,
)
from orientation_fixer import load_upright_image, set_manual_orientation

st.set_page_config(page_title="AI Video Director", page_icon="🎬", layout="wide")
st.title("🎬 AI Video Director")
st.caption("Supports mixed photos & video clips — auto-orients, removes duplicates, sequences scenes via Groq Vision, and renders 1080p crossfaded videos.")

default_folder = os.path.abspath("sample_photos")
folder_path = st.text_input("Media Folder Path (Photos & Video Clips)", value=default_folder)

if os.path.isdir(folder_path):
    detected_media = get_folder_photos(folder_path)
    st.info(f"📁 Found **{len(detected_media)}** photos/videos inside `{folder_path}`")
else:
    detected_media = []
    st.warning("Folder path not found.")

max_photos = st.slider(
    "Max clips/photos to include (supports 100+)",
    min_value=2,
    max_value=max(120, len(detected_media)),
    value=min(120, len(detected_media)) if detected_media else 20,
)

song_mode = st.radio(
    "Soundtrack Length Mode",
    [
        "Use COMPLETE songs (video length = full length of all songs combined)",
        "Use 2-minute highlights per song (upbeat medley)",
    ],
)
use_full_songs = song_mode.startswith("Use COMPLETE")

event_notes = st.text_area(
    "Event & Story Details",
    value="Memorable reunion and celebration highlights — nostalgic smiles, candid laughter, and lifelong friendship.",
)

songs_text = st.text_area(
    "Songs or YouTube Links (one per line — all tracks will be blended into the video)",
    placeholder="https://youtu.be/...\nMustafa Mustafa Telugu song",
)

if st.button("Auto-Orient, Sequence Scenes & Render Full Video", type="primary"):
    if not detected_media or not songs_text.strip():
        st.error("Please make sure your folder has photos/videos and enter at least 1 song name or link.")
    else:
        song_list = [s.strip() for s in songs_text.splitlines() if s.strip()]

        with st.spinner("1/3 Preparing & mixing soundtrack..."):
            soundtrack_path, track_info = prepare_full_soundtrack(
                song_inputs=song_list,
                use_full_songs=use_full_songs,
            )

        with st.spinner("2/3 Auto-orienting, deduplicating & classifying scenes with Groq Vision..."):
            storyboard = build_full_length_storyboard(
                folder_path=folder_path,
                event_description=event_notes,
                track_info=track_info,
                max_photos_to_use=max_photos,
            )

        st.subheader("3/3 Rendering Full 1080p Video with Crossfades...")
        prog_bar = st.progress(0.0)
        status_txt = st.empty()

        def on_progress(idx: int, total: int, fname: str):
            prog_bar.progress(min(1.0, (idx + 1) / max(1, total)))
            status_txt.text(f"Rendering clip {idx + 1}/{total}: {fname}")

        final_mp4, rendered_slides = assemble_reunion_video(
            storyboard=storyboard,
            soundtrack_path=soundtrack_path,
            photos_dir=folder_path,
            progress_callback=on_progress,
        )

        st.session_state["final_video_path"] = final_mp4
        st.session_state["rendered_slides"] = rendered_slides
        st.session_state["soundtrack_path"] = soundtrack_path
        st.session_state["gallery_edit_open"] = False
        st.session_state["selected_slide_idx"] = 0
        st.session_state["scroll_to_editor"] = False
        st.rerun()


def get_slide_thumbnail(slide: dict, max_size: int = 380):
    if slide.get("is_video"):
        img = extract_video_preview_frame(slide["src_img"])
        if slide["rotate_ccw"] != 0:
            img = img.rotate(slide["rotate_ccw"], expand=True)
    else:
        img = load_upright_image(slide["src_img"], precomputed_angle=slide["rotate_ccw"])
    img.thumbnail((max_size, max_size))
    return img


# Video Player + Gallery Slide Editor
if "final_video_path" in st.session_state and os.path.exists(st.session_state["final_video_path"]):
    vid_path = st.session_state["final_video_path"]
    slides = st.session_state.get("rendered_slides", [])

    st.success(f"Full 1080p video ready ({len(slides)} clips/photos)!")
    st.video(vid_path)

    action_col1, action_col2 = st.columns([1, 1])
    with action_col1:
        with open(vid_path, "rb") as vid:
            st.download_button(
                "⬇️ Download Video (.mp4)",
                vid,
                file_name="reunion_tribute.mp4",
                use_container_width=True,
            )
    with action_col2:
        is_open = st.session_state.get("gallery_edit_open", False)
        btn_label = "✅ Done Editing Slides" if is_open else "✂️ Edit Slides (Gallery View)"
        if st.button(btn_label, type="secondary", use_container_width=True):
            st.session_state["gallery_edit_open"] = not is_open
            st.session_state["scroll_to_editor"] = not is_open
            st.rerun()

    if st.session_state.get("gallery_edit_open", False) and slides:
        st.divider()
        st.markdown('<div id="slide-editor-anchor"></div>', unsafe_allow_html=True)

        if st.session_state.get("scroll_to_editor", False):
            components.html(
                """
                <script>
                  const anchor = window.parent.document.getElementById('slide-editor-anchor');
                  if (anchor) {
                    anchor.scrollIntoView({ behavior: 'smooth', block: 'start' });
                  }
                </script>
                """,
                height=0,
            )
            st.session_state["scroll_to_editor"] = False

        sel_idx = min(st.session_state.get("selected_slide_idx", 0), len(slides) - 1)
        target = slides[sel_idx]
        start_sec = round(sum(x["duration"] for x in slides[:sel_idx]) + 3.0, 1)

        st.subheader(f"🖼️ Editing Clip #{sel_idx + 1} of {len(slides)} (Appears at ~{start_sec}s)")

        edit_left, edit_right = st.columns([1, 2])
        with edit_left:
            preview_img = get_slide_thumbnail(target, max_size=380)
            st.image(preview_img, caption=target["filename"], use_container_width=True)

        with edit_right:
            media_label = "Video Clip" if target.get("is_video") else "Photo"
            st.write(f"**Type:** `{media_label}` | **Rotation:** `{target['rotate_ccw']}°` | **Duration:** `{target['duration']}s`")
            b1, b2, b3 = st.columns(3)

            with b1:
                if st.button("↻ Rotate 90° CW", use_container_width=True):
                    new_angle = (target["rotate_ccw"] + 270) % 360
                    target["rotate_ccw"] = new_angle
                    if not target.get("is_video"):
                        set_manual_orientation(target["src_img"], new_angle)
                    with st.spinner("Updating clip..."):
                        target["clip_mp4"] = render_single_segment(
                            target["src_img"],
                            target["idx"],
                            target["duration"],
                            new_angle,
                            is_video=target.get("is_video", False),
                        )
                        merge_segments_with_audio(
                            [s["clip_mp4"] for s in slides],
                            st.session_state["soundtrack_path"],
                            vid_path,
                        )
                    st.rerun()

            with b2:
                if st.button("↺ Rotate 90° CCW", use_container_width=True):
                    new_angle = (target["rotate_ccw"] + 90) % 360
                    target["rotate_ccw"] = new_angle
                    if not target.get("is_video"):
                        set_manual_orientation(target["src_img"], new_angle)
                    with st.spinner("Updating clip..."):
                        target["clip_mp4"] = render_single_segment(
                            target["src_img"],
                            target["idx"],
                            target["duration"],
                            new_angle,
                            is_video=target.get("is_video", False),
                        )
                        merge_segments_with_audio(
                            [s["clip_mp4"] for s in slides],
                            st.session_state["soundtrack_path"],
                            vid_path,
                        )
                    st.rerun()

            with b3:
                if st.button("🗑️ Remove Clip", use_container_width=True):
                    slides.pop(sel_idx)
                    st.session_state["rendered_slides"] = slides
                    st.session_state["selected_slide_idx"] = max(0, sel_idx - 1)
                    with st.spinner("Removing clip & updating video..."):
                        merge_segments_with_audio(
                            [s["clip_mp4"] for s in slides],
                            st.session_state["soundtrack_path"],
                            vid_path,
                        )
                    st.rerun()

        st.divider()
        st.write("**All Video Clips & Slides (Click any item to jump straight to the editor above):**")

        cols_per_row = 6
        for row_start in range(0, len(slides), cols_per_row):
            row_cols = st.columns(cols_per_row)
            for offset in range(cols_per_row):
                idx = row_start + offset
                if idx >= len(slides):
                    break
                s = slides[idx]
                t_sec = round(sum(x["duration"] for x in slides[:idx]) + 3.0, 1)
                tag_icon = "🎥" if s.get("is_video") else "🖼️"
                with row_cols[offset]:
                    thumb = get_slide_thumbnail(s, max_size=180)
                    st.image(thumb, caption=f"{tag_icon} #{idx + 1} ({t_sec}s)", use_container_width=True)
                    btn_type = "primary" if idx == sel_idx else "secondary"
                    btn_text = "Editing" if idx == sel_idx else f"Select #{idx + 1}"
                    if st.button(btn_text, key=f"sel_slide_{idx}", type=btn_type, use_container_width=True):
                        st.session_state["selected_slide_idx"] = idx
                        st.session_state["scroll_to_editor"] = True
                        st.rerun()