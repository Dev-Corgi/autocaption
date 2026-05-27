import subprocess
import threading
import os
import tkinter as tk

# Windows에서 drag & drop 지원을 위해 tkinterdnd2 사용
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    HAS_DND = True
except ImportError:
    HAS_DND = False

# Docker HuggingFace/torch hub 캐시 (cold start·재다운로드 방지)
DOCKER_CACHE_VOLUME = "whisper-autocaption-cache"

# WhisperX 실행 옵션 (자막 줄바꿈은 srt_rebuild.py에서만 처리)
WHISPERX_ARGS = (
    "--model large-v3 "
    "--language en "
    "--device cuda "
    "--compute_type float16 "
    "--batch_size 1 "
    "--beam_size 1 "
    "--vad_method silero "
    "--chunk_size 24 "
    "--verbose True"
)


def _to_wsl_dir(dir_path: str) -> str:
    if ":\\" in dir_path or ":/" in dir_path:
        drive = dir_path[0].lower()
        rest = dir_path[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return dir_path


def _docker_run_prefix(wsl_dir: str) -> str:
    return (
        f"docker run --rm --gpus all "
        f"-v {DOCKER_CACHE_VOLUME}:/root/.cache "
        f"-e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
        f"-e WHISPERX_OUTPUT_DIR=/data "
        f"-v '{wsl_dir}:/data' "
        f"whisper-local "
    )


# ── 색상 팔레트 ──────────────────────────────────────────────
BG = "#0f0f0f"
PANEL = "#1a1a1a"
BORDER = "#2a2a2a"
ACCENT = "#e8ff47"
TEXT = "#f0f0f0"
TEXT_DIM = "#666666"
SUCCESS = "#47ffb2"
ERROR = "#ff4757"


class WhisperApp:
    def __init__(self, root):
        self.root = root
        self.root.title("WHISPER SRT")
        self.root.geometry("520x680")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)

        self.file_path = None
        self.running = False

        self._build_ui()

    def _build_ui(self):
        title_frame = tk.Frame(self.root, bg=BG)
        title_frame.pack(pady=(36, 0), padx=36, fill="x")

        tk.Label(
            title_frame, text="WHISPER", bg=BG, fg=ACCENT,
            font=("Courier New", 28, "bold"),
        ).pack(side="left")
        tk.Label(
            title_frame, text=" SRT", bg=BG, fg=TEXT_DIM,
            font=("Courier New", 28, "bold"),
        ).pack(side="left")

        tk.Label(
            self.root, text="MP3 → SRT 자막 추출기",
            bg=BG, fg=TEXT_DIM, font=("Courier New", 10),
        ).pack(pady=(4, 24))

        self.drop_frame = tk.Frame(
            self.root, bg=PANEL,
            highlightbackground=BORDER, highlightthickness=1,
            width=448, height=200,
        )
        self.drop_frame.pack(padx=36, pady=0)
        self.drop_frame.pack_propagate(False)

        self.drop_icon = tk.Label(
            self.drop_frame, text="⬇", bg=PANEL, fg=ACCENT,
            font=("Courier New", 36),
        )
        self.drop_icon.pack(pady=(36, 8))

        self.drop_label = tk.Label(
            self.drop_frame, text="MP3 파일을 여기에 드래그 & 드롭",
            bg=PANEL, fg=TEXT, font=("Courier New", 11),
        )
        self.drop_label.pack()

        self.drop_sublabel = tk.Label(
            self.drop_frame, text="또는 클릭해서 파일 선택",
            bg=PANEL, fg=TEXT_DIM, font=("Courier New", 9),
        )
        self.drop_sublabel.pack(pady=(4, 0))

        if HAS_DND:
            self.drop_frame.drop_target_register(DND_FILES)
            self.drop_frame.dnd_bind("<<Drop>>", self._on_drop)
            for w in [self.drop_icon, self.drop_label, self.drop_sublabel]:
                w.drop_target_register(DND_FILES)
                w.dnd_bind("<<Drop>>", self._on_drop)

        for w in [self.drop_frame, self.drop_icon, self.drop_label, self.drop_sublabel]:
            w.bind("<Button-1>", self._on_click_select)
            w.bind("<Enter>", lambda e: self.drop_frame.configure(highlightbackground=ACCENT))
            w.bind("<Leave>", lambda e: self.drop_frame.configure(highlightbackground=BORDER))

        self.file_label = tk.Label(
            self.root, text="선택된 파일 없음",
            bg=BG, fg=TEXT_DIM, font=("Courier New", 9), wraplength=440,
        )
        self.file_label.pack(pady=(12, 0), padx=36)

        tk.Frame(self.root, bg=BORDER, height=1).pack(fill="x", padx=36, pady=20)

        self.run_btn = tk.Button(
            self.root, text="▶  SRT 추출 시작",
            bg=ACCENT, fg="#0f0f0f",
            font=("Courier New", 12, "bold"),
            relief="flat", cursor="hand2", padx=24, pady=12,
            command=self._run_whisper, state="disabled",
        )
        self.run_btn.pack(padx=36, fill="x")

        self.rebuild_btn = tk.Button(
            self.root, text="↻  JSON → SRT 재조립만",
            bg=PANEL, fg=TEXT_DIM,
            font=("Courier New", 10),
            relief="flat", cursor="hand2", padx=24, pady=8,
            command=self._run_rebuild_only, state="disabled",
        )
        self.rebuild_btn.pack(padx=36, pady=(8, 0), fill="x")

        self.run_btn.bind(
            "<Enter>",
            lambda e: self.run_btn.configure(bg="#d4eb30")
            if self.run_btn["state"] == "normal" else None,
        )
        self.run_btn.bind(
            "<Leave>",
            lambda e: self.run_btn.configure(bg=ACCENT)
            if self.run_btn["state"] == "normal" else None,
        )

        log_frame = tk.Frame(
            self.root, bg=PANEL,
            highlightbackground=BORDER, highlightthickness=1,
        )
        log_frame.pack(padx=36, pady=(16, 0), fill="both", expand=True)

        tk.Label(
            log_frame, text="LOG", bg=PANEL, fg=TEXT_DIM,
            font=("Courier New", 8, "bold"), anchor="w",
        ).pack(padx=12, pady=(8, 0), fill="x")

        self.log_text = tk.Text(
            log_frame, bg=PANEL, fg=TEXT_DIM,
            font=("Courier New", 9),
            relief="flat", wrap="word",
            state="disabled", cursor="arrow", padx=12, pady=8,
        )
        self.log_text.pack(fill="both", expand=True, padx=0, pady=(0, 8))

        tk.Frame(self.root, bg=BG, height=16).pack()

    def _json_path_for_file(self, mp3_path: str | None) -> str | None:
        if not mp3_path:
            return None
        stem = os.path.splitext(os.path.basename(mp3_path))[0]
        json_path = os.path.join(os.path.dirname(mp3_path), stem + ".json")
        return json_path if os.path.isfile(json_path) else None

    def _sync_rebuild_button(self) -> None:
        if self._json_path_for_file(self.file_path):
            self.rebuild_btn.configure(state="normal", fg=ACCENT)
        else:
            self.rebuild_btn.configure(state="disabled", fg=TEXT_DIM)

    def _on_drop(self, event):
        path = event.data.strip().strip("{}")
        if path.lower().endswith(".mp3"):
            self._set_file(path)
        else:
            self._log("⚠  MP3 파일만 지원해요", color=ERROR)

    def _on_click_select(self, event=None):
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title="MP3 파일 선택",
            filetypes=[("MP3 files", "*.mp3"), ("All files", "*.*")],
        )
        if path:
            self._set_file(path)

    def _set_file(self, path):
        self.file_path = path
        name = os.path.basename(path)
        self.file_label.configure(text=f"📁  {name}", fg=ACCENT)
        self.run_btn.configure(state="normal")
        self.drop_label.configure(text=name, fg=ACCENT)
        self.drop_sublabel.configure(text="파일이 선택됐어요")
        self.drop_icon.configure(text="✓", fg=SUCCESS)
        self._sync_rebuild_button()
        self._log(f"파일 선택됨: {name}")

    def _log(self, msg, color=None):
        self.log_text.configure(state="normal")
        tag = f"color_{id(msg)}"
        self.log_text.insert("end", msg + "\n", tag)
        if color:
            self.log_text.tag_configure(tag, foreground=color)
        else:
            self.log_text.tag_configure(tag, foreground=TEXT_DIM)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _thread_log(self, msg, color=None):
        self.root.after(0, lambda m=msg, c=color: self._log(m, color=c))

    def _set_running(self, running: bool) -> None:
        self.running = running
        if running:
            self.run_btn.configure(state="disabled", text="⏳  처리 중...", bg=BORDER)
            self.rebuild_btn.configure(state="disabled")
        else:
            self.run_btn.configure(state="normal", text="▶  SRT 추출 시작", bg=ACCENT)
            self._sync_rebuild_button()

    def _run_docker(self, docker_cmd: str) -> tuple[int, str]:
        cmd = ["wsl", "bash", "-c", docker_cmd]
        self._thread_log(f"CMD: {docker_cmd}")
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for line in process.stdout:
            line = line.strip()
            if line:
                self._thread_log(line)
        process.wait()
        return process.returncode, docker_cmd

    def _remove_json_sidecar(self, json_path: str) -> None:
        try:
            if os.path.isfile(json_path):
                os.remove(json_path)
                self._thread_log(f"🗑  JSON 삭제: {os.path.basename(json_path)}")
        except OSError:
            pass

    def _run_whisper(self):
        if not self.file_path or self.running:
            return
        self._set_running(True)
        threading.Thread(target=self._whisper_thread, daemon=True).start()

    def _run_rebuild_only(self):
        if not self.file_path or self.running:
            return
        json_path = self._json_path_for_file(self.file_path)
        if not json_path:
            self._log("⚠  같은 이름의 .json 파일이 없어요", color=ERROR)
            return
        self._set_running(True)
        threading.Thread(target=self._rebuild_thread, daemon=True).start()

    def _whisper_thread(self):
        path = self.file_path
        dir_path = os.path.dirname(path)
        basename = os.path.basename(path)
        wsl_dir = _to_wsl_dir(dir_path)
        stem = os.path.splitext(basename)[0]
        json_path = os.path.join(dir_path, stem + ".json")

        self._thread_log("▶  Docker 실행 중… (WhisperX + 구두점 + SRT)")

        safe_basename = basename.replace("'", "'\\''")
        docker_cmd = (
            f"{_docker_run_prefix(wsl_dir)}"
            f"'/data/{safe_basename}' "
            f"{WHISPERX_ARGS}"
        )

        try:
            code, _ = self._run_docker(docker_cmd)
            if code == 0:
                self._remove_json_sidecar(json_path)
                self._thread_log(f"✓  완료! {stem}.srt 생성됨", color=SUCCESS)
                self.root.after(0, lambda: self._on_done(success=True))
            else:
                self._thread_log("✗  오류가 발생했어요. 로그를 확인해주세요.", color=ERROR)
                self.root.after(0, lambda: self._on_done(success=False))
        except Exception as e:
            self._thread_log(f"✗  {e}", color=ERROR)
            self.root.after(0, lambda: self._on_done(success=False))

    def _rebuild_thread(self):
        path = self.file_path
        dir_path = os.path.dirname(path)
        stem = os.path.splitext(os.path.basename(path))[0]
        wsl_dir = _to_wsl_dir(dir_path)
        json_path = os.path.join(dir_path, stem + ".json")

        self._thread_log("▶  JSON → SRT 재조립 (Docker)…")

        safe_json = f"{stem}.json".replace("'", "'\\''")
        safe_srt = f"{stem}.srt".replace("'", "'\\''")
        docker_cmd = (
            f"{_docker_run_prefix(wsl_dir)}"
            f"rebuild-srt '/data/{safe_json}' '/data/{safe_srt}'"
        )

        try:
            code, _ = self._run_docker(docker_cmd)
            if code == 0:
                self._thread_log(f"✓  재조립 완료! {stem}.srt", color=SUCCESS)
                self.root.after(0, lambda: self._on_done(success=True))
            else:
                self._thread_log("✗  재조립 실패", color=ERROR)
                self.root.after(0, lambda: self._on_done(success=False))
        except Exception as e:
            self._thread_log(f"✗  {e}", color=ERROR)
            self.root.after(0, lambda: self._on_done(success=False))

    def _on_done(self, success: bool):
        self._set_running(False)
        if success:
            self.drop_icon.configure(text="✓", fg=SUCCESS)


if __name__ == "__main__":
    if not HAS_DND:
        print("드래그&드롭을 쓰려면: pip install tkinterdnd2")

    root = TkinterDnD.Tk() if HAS_DND else tk.Tk()
    app = WhisperApp(root)
    root.mainloop()
