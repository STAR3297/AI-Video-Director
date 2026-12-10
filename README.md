# AI Reunion Video Director

An end-to-end multimodal AI video production pipeline that transforms raw, unsorted photo folders and music tracks into **1080p Full-HD tribute videos** with automated orientation consensus, perceptual deduplication, AI semantic scene sequencing, smooth crossfade transitions, and an interactive gallery-style slide editor.

## System Architecture

```mermaid
flowchart TD
    A[Raw Photo Folder] --> B[Hybrid Orientation Consensus<br/>OpenCV Face Detection + Groq Vision 3x3 Grid]
    B --> C[Visual Fingerprinting & Deduplication<br/>64-bit dHash + 3D RGB Histogram Correlation]
    C --> D[AI Semantic Scene Sequencing<br/>Groq Vision Scene Tagging + Llama-3.3 Title Cards]
    E[Songs / YouTube Links] --> F[Audio Mixing & Duration Sync<br/>yt-dlp + FFmpeg Crossfade Audio]
    D --> G[1080p Framed Ken Burns Renderer<br/>sRGB ICC Preservation + BT.709 Color Matrix]
    F --> H[FFmpeg xfade Transition Engine]
    G --> H
    H --> I[Final 1080p MP4 + Interactive Gallery Slide Editor]