import os
import pandas as pd
import soundfile as sf

META = r"C:\Users\DELL\Desktop\une_project\data\metadata_with_all_splits_clean.csv"
PROJECT_ROOT = r"C:\Users\DELL\Desktop\une_project"

df = pd.read_csv(META)
print(df.columns.tolist())

def resolve_audio_path(rel_path: str) -> str:
    """
    Resolve metadata path relative to project root.
    Works for:
      audio/000001.wav
      careful_audio/une010/4.75_to_8.515_Careful.wav
    """
    rel_path = str(rel_path).replace("\\", "/").strip()

    # natural audio lives inside asr_dataset/audio/
    if rel_path.startswith("audio/"):
        return os.path.join(PROJECT_ROOT, "data", rel_path)

    # careful audio lives at project_root/careful_audio/
    if rel_path.startswith("careful_audio/"):
        return os.path.join(PROJECT_ROOT, rel_path)

    # fallback: try relative to project root
    return os.path.join(PROJECT_ROOT, rel_path)

total_seconds = 0.0
durations = []
missing_files = []

for path in df["audio_path"]:
    audio_path = resolve_audio_path(path)

    if not os.path.exists(audio_path):
        missing_files.append(audio_path)
        continue

    try:
        info = sf.info(audio_path)
        dur = info.frames / info.samplerate
        total_seconds += dur
        durations.append(dur)
    except Exception as e:
        print(f"Could not read {audio_path}: {e}")

hours = total_seconds / 3600 if total_seconds > 0 else 0
avg_len = total_seconds / len(durations) if durations else 0

print("Segments in metadata:", len(df))
print("Readable audio files:", len(durations))
print("Total hours:", round(hours, 2))
print("Average segment length:", round(avg_len, 2), "seconds")

if "style" in df.columns:
    print("\nBy style:")
    print(df["style"].fillna("MISSING").value_counts())

if "speaker" in df.columns:
    print("\nSpeakers:")
    print(df["speaker"].fillna("MISSING").value_counts().head(30))

if "session" in df.columns:
    print("\nSessions:")
    print(df["session"].fillna("MISSING").value_counts().head(30))

if missing_files:
    print("\nMissing files:", len(missing_files))
    print("First 20 missing:")
    for p in missing_files[:20]:
        print(" -", p)