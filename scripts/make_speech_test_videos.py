import subprocess
from pathlib import Path

sentences = {
    "a": "Humans use only ten percent of their brain.",
    "b": "Water boils at one hundred degrees Celsius at sea level.",
    "c": "This movie is amazing and you should definitely watch it."
}

sample_dir = Path(__file__).resolve().parent.parent / "sample_videos"
sample_dir.mkdir(parents=True, exist_ok=True)

def make_video(key: str, text: str):
    mp4_path = sample_dir / f"{key}.mp4"
    # Use ffmpeg drawtext to embed the sentence on a black background, with silent audio
    import imageio_ffmpeg as i
    ffmpeg_exe = i.get_ffmpeg_exe()
    # Escape single quotes for ffmpeg drawtext
    safe_text = text.replace("'", "\\\\'")
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "lavfi",
        "-i", "color=c=black:s=360x640:d=10",
        "-f", "lavfi",
        "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
        "-vf", f"drawtext=fontfile=/Windows/Fonts/arial.ttf:text='{safe_text}':fontcolor=white:fontsize=24:x=(w-text_w)/2:y=(h-text_h)/2",
        "-c:v", "libx264",
        "-c:a", "aac",
        "-shortest",
        str(mp4_path)
    ]
    subprocess.run(cmd, check=True, capture_output=True)

for k, txt in sentences.items():
    print(f"Creating test video {k}.mp4 …")
    make_video(k, txt)
print("All test videos created in sample_videos.")
