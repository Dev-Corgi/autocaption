"""
WhisperX .json → 구두점 복원 → 규칙 기반 SRT.

Docker entrypoint 및 (선택) 로컬 CLI에서 사용.
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any, Callable

# 한 줄 최대 글자 수(공백 포함 근사). 넘으면 다음 줄로 넘김(최대 MAX_LINES줄).
MAX_LINE_WIDTH = 42
# 자막 큐당 허용 줄 수(보통 2가 가독성·방송 관례에 가깝다).
MAX_LINES = 2
# 한 자막 블록이 차지할 수 있는 최대 시간(초). 넘기면 단어 묶음을 끊어 새 큐 시작.
MAX_CUE_DURATION_SEC = 7.0
# 이 글자 수보다 짧은 큐는 다음 큐와 붙일지 검토(짧은 덩어리 난립 방지).
MIN_CUE_CHARS = 18
# 짧은 큐를 병합할 때, 앞 큐 끝과 뒤 큐 시작 사이 간격이 이 값(초) 이하여야 함.
MAX_MERGE_GAP_SEC = 1.2
# 단어와 단어 사이 무음이 이 값(초) 이상이면 새 자막 큐로 나눔(쉼·호흡 반영).
FORCE_NEW_CUE_GAP_SEC = 1.0

_punct_model = None
_SENT_END_PUNCT = frozenset({".", "!", "?"})


def _wx_stripped_word_tail(raw: str) -> str:
    t = raw.strip()
    while t and t[-1] in '"\'"\u201d\u2019':
        t = t[:-1]
    return t


def _wx_token_is_sentence_end(raw: str) -> bool:
    t = _wx_stripped_word_tail(raw)
    if not t:
        return False
    if t[-1] in ".!?":
        return True
    if t.endswith("...") or t.endswith("…"):
        return True
    return False


def _wx_token_is_comma_pause(raw: str) -> bool:
    t = _wx_stripped_word_tail(raw)
    return len(t) > 0 and t[-1] in ",;"


def _wx_format_srt_ts(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    ms_total = int(round(seconds * 1000.0))
    h, rem = divmod(ms_total, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _wx_join_words(chunk: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for w in chunk:
        t = (w.get("word") or "").strip()
        if t:
            parts.append(t)
    return " ".join(parts)


def _wx_wrap_to_lines(text: str, width: int, max_lines: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    while words and len(lines) < max_lines - 1:
        line_words: list[str] = []
        length = 0
        while words:
            w = words[0]
            extra = len(w) + (1 if line_words else 0)
            if line_words and length + extra > width:
                break
            line_words.append(words.pop(0))
            length += extra
        lines.append(" ".join(line_words))
    if words:
        lines.append(" ".join(words))
    return [L for L in lines if L][:max_lines]


def _wx_cue_metrics(chunk: list[dict[str, Any]]) -> tuple[str, list[str], float]:
    text = _wx_join_words(chunk)
    lines = _wx_wrap_to_lines(text, MAX_LINE_WIDTH, MAX_LINES)
    dur = float(chunk[-1]["end"]) - float(chunk[0]["start"])
    return text, lines, dur


def _wx_cue_ok(chunk: list[dict[str, Any]]) -> bool:
    if not chunk:
        return False
    text, lines, dur = _wx_cue_metrics(chunk)
    if not text.strip():
        return False
    if dur > MAX_CUE_DURATION_SEC:
        return False
    if len(lines) > MAX_LINES:
        return False
    for L in lines:
        if len(L) > MAX_LINE_WIDTH + 8:
            return False
    return True


def _wx_flatten_words(data: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for seg in data.get("segments") or []:
        wl = seg.get("words")
        if wl:
            for w in wl:
                start, end = w.get("start"), w.get("end")
                if start is None or end is None:
                    continue
                raw = w.get("word", "")
                out.append(
                    {
                        "word": raw if isinstance(raw, str) else str(raw),
                        "start": float(start),
                        "end": float(end),
                    }
                )
        else:
            t = (seg.get("text") or "").strip()
            if not t:
                continue
            out.append(
                {
                    "word": t,
                    "start": float(seg["start"]),
                    "end": float(seg["end"]),
                }
            )
    out.sort(key=lambda x: (x["start"], x["end"]))
    return out


def _wx_get_punct_model():
    global _punct_model
    if _punct_model is None:
        from deepmultilingualpunctuation import PunctuationModel
        _punct_model = PunctuationModel()
    return _punct_model


def _wx_restore_punct(
    words: list[dict[str, Any]],
    log_fn: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    if not words:
        return words

    def _log(msg: str) -> None:
        if log_fn:
            log_fn(msg)

    try:
        model = _wx_get_punct_model()
    except ImportError:
        _log(
            "⚠  deepmultilingualpunctuation 미설치 — 구두점 복원 생략"
        )
        return words
    except Exception as e:
        _log(f"⚠  구두점 모델 로드 실패: {e} — 원본 유지")
        return words

    clean = [re.sub(r"[^\w']+$", "", (w.get("word") or "").strip()) for w in words]
    clean = [c if c else (w.get("word") or "").strip() for c, w in zip(clean, words)]

    try:
        preds = model.predict(clean)
    except Exception as e:
        _log(f"⚠  구두점 복원 실패: {e} — 원본 유지")
        return words

    if len(preds) != len(words):
        _log(
            f"⚠  구두점 모델 토큰 수 불일치 "
            f"({len(preds)} vs {len(words)}) — 원본 유지"
        )
        return words

    result: list[dict[str, Any]] = []
    capitalize_next = True
    for i, (w_dict, pred) in enumerate(zip(words, preds)):
        _word, label, *_ = pred
        base = clean[i]
        punct = "" if label == "0" else label

        if capitalize_next and base:
            base = base[0].upper() + base[1:]

        new_w = dict(w_dict)
        new_w["word"] = base + punct
        result.append(new_w)

        capitalize_next = label in _SENT_END_PUNCT

    return result


def _wx_build_cues(words: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    if not words:
        return []
    cues: list[list[dict[str, Any]]] = []
    i = 0
    n = len(words)
    while i < n:
        chunk = [words[i]]
        i += 1
        while i < n:
            gap = words[i]["start"] - chunk[-1]["end"]
            if gap >= FORCE_NEW_CUE_GAP_SEC:
                break
            trial = chunk + [words[i]]
            if not _wx_cue_ok(trial):
                break
            chunk = trial
            i += 1
            wlast = chunk[-1].get("word", "")
            if _wx_token_is_sentence_end(wlast):
                break
            if _wx_token_is_comma_pause(wlast):
                break
        cues.append(chunk)
    return cues


def _wx_split_at_comma(chunk: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    if len(chunk) < 4:
        return [chunk]
    for j in range(len(chunk) - 1, 0, -1):
        w = chunk[j - 1].get("word", "").rstrip()
        if w.endswith(","):
            left, right = chunk[:j], chunk[j:]
            if _wx_cue_ok(left) and _wx_cue_ok(right):
                return [left, right]
    return [chunk]


def _wx_split_oversized(cues: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
    out: list[list[dict[str, Any]]] = []
    for c in cues:
        if _wx_cue_ok(c):
            out.append(c)
            continue
        parts = _wx_split_at_comma(c)
        if len(parts) > 1 and all(_wx_cue_ok(p) for p in parts):
            out.extend(parts)
            continue
        mid = max(1, len(c) // 2)
        out.append(c[:mid])
        out.append(c[mid:])
    return out


def _wx_merge_short_cues(cues: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
    if not cues:
        return []
    merged: list[list[dict[str, Any]]] = [cues[0][:]]
    for c in cues[1:]:
        gap = c[0]["start"] - merged[-1][-1]["end"]
        text_prev = _wx_cue_metrics(merged[-1])[0]
        trial = merged[-1] + c
        last_w_prev = merged[-1][-1].get("word", "")
        # 문장 끝·쉼표(;) 뒤 큐는 병합하지 않음 (쉼표 우선)
        if _wx_token_is_sentence_end(last_w_prev) or _wx_token_is_comma_pause(last_w_prev):
            merged.append(c[:])
            continue
        if (
            len(text_prev) < MIN_CUE_CHARS
            and gap <= MAX_MERGE_GAP_SEC
            and _wx_cue_ok(trial)
        ):
            merged[-1] = trial
        else:
            merged.append(c[:])
    return merged


def _wx_cues_to_srt(cues: list[list[dict[str, Any]]]) -> str:
    blocks: list[str] = []
    for idx, chunk in enumerate(cues, start=1):
        start = float(chunk[0]["start"])
        end = float(chunk[-1]["end"])
        if end - start < 0.08:
            end = start + 0.12
        _, lines, _ = _wx_cue_metrics(chunk)
        text = "\n".join(lines)
        blocks.append(f"{idx}\n{_wx_format_srt_ts(start)} --> {_wx_format_srt_ts(end)}\n{text}\n")
    return "".join(blocks)


def rebuild_srt_from_whisperx_json(
    json_path: str,
    srt_path: str,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[bool, str]:
    import os

    if not os.path.isfile(json_path):
        return False, "JSON 파일 없음"
    try:
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        return False, str(e)
    words = _wx_flatten_words(data)
    if not words:
        return False, "JSON에 단어/세그먼트 없음"
    if log_fn:
        log_fn("▶  구두점 복원 모델 적용 중…")
    words = _wx_restore_punct(words, log_fn=log_fn)
    cues = _wx_build_cues(words)
    cues = _wx_split_oversized(cues)
    cues = _wx_merge_short_cues(cues)
    cues = _wx_split_oversized(cues)
    srt = _wx_cues_to_srt(cues)
    try:
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write(srt)
    except OSError as e:
        return False, str(e)
    return True, f"SRT 재조립 완료 ({len(cues)} cues) → {os.path.basename(srt_path)}"


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: srt_rebuild.py <input.json> <output.srt>", file=sys.stderr)
        return 1
    ok, msg = rebuild_srt_from_whisperx_json(
        sys.argv[1], sys.argv[2], log_fn=print
    )
    print(msg)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
