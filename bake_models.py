"""Docker 빌드 시 WhisperX·VAD·wav2vec2·구두점 모델을 미리 받아 둔다."""
from __future__ import annotations

import subprocess
import sys


def main() -> int:
    print("▶  구두점 모델 preload…")
    from deepmultilingualpunctuation import PunctuationModel
    PunctuationModel()

    print("▶  Silero VAD preload…")
    import torch
    torch.hub.load("snakers4/silero-vad", model="silero_vad", trust_repo=True)

    print("▶  Whisper large-v3 + wav2vec2 alignment preload…")
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            "-ar", "16000", "-ac", "1", "/tmp/bake_beep.wav",
        ],
        check=True,
    )
    r = subprocess.run(
        [
            "whisperx", "/tmp/bake_beep.wav",
            "--model", "large-v3",
            "--language", "en",
            "--device", "cpu",
            "--compute_type", "int8",
            "--batch_size", "1",
            "--beam_size", "1",
            "--output_format", "json",
            "--output_dir", "/tmp/bake_out",
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        print(r.stderr or r.stdout, file=sys.stderr)
        print("⚠  WhisperX bake partial failure (models may still be cached)", file=sys.stderr)
    else:
        print("✓  WhisperX bake OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
