"""
Canonical lossless parser for native .ojn (Hard HX track) and 7K .osu beatmaps.
Preserves exact floating-point note/LN timestamps (shifted so first note is 0.0 ms).
"""

import hashlib
import math
import os
import re
import struct
import numpy as np

PRIORITY_PRIVATE = 0
PRIORITY_NSJAM = 1
PRIORITY_DMJAM = 2
PRIORITY_O2EZ = 3

PRIORITY_LABELS = {
    PRIORITY_PRIVATE: "Private Server Native",
    PRIORITY_NSJAM: "NSJAM Native",
    PRIORITY_DMJAM: "osu! DMJAM",
    PRIORITY_O2EZ: "osu! O2EZ",
}

LEVEL_REGEX = re.compile(r"\[(\d+)\]\s*$")
DMJAM_TAGS = {"[D]", "[H]", "[N]", "[E]"}
ENTERTAINMENT_PREFIX_RE = re.compile(r"^\[E\]\s*\S")

DEDUP_STEP_MS = 20
DEDUP_MAX_FRAMES = 25000

_STOP_TITLE_TOKENS = {
    "o2jam", "o2", "ver", "mix", "shd", "hd", "nm", "ez", "hard", "easy", "normal", "original",
}
_STOP_SONG_KEY_TOKENS = _STOP_TITLE_TOKENS | {
    "version", "edit", "long", "short", "ln", "full",
}
_TOKEN_RE = re.compile(r"[a-z0-9\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+")


def clean_tokens(title):
    tokens = set(_TOKEN_RE.findall(title.lower()))
    tokens.difference_update(_STOP_TITLE_TOKENS)
    return tokens


def normalize_song_key(title):
    t = title.lower()
    if " - " in t:
        t = t.split(" - ", 1)[1]
    t = re.sub(r"\[[^\]]*\]", " ", t)
    t = re.sub(r"\([^\)]*\)", " ", t)
    toks = [w for w in _TOKEN_RE.findall(t) if w not in _STOP_SONG_KEY_TOKENS]
    return " ".join(toks) if toks else title.lower().strip()


def _finalize_chart(
    hit_objects,
    *,
    source_type,
    file_path,
    folder,
    file_name,
    title,
    raw_title,
    version,
    level,
    priority,
):
    if not hit_objects:
        return None, "empty"

    hit_objects.sort(key=lambda o: (o[0], o[1], o[2]))
    first_t = min(o[0] for o in hit_objects)

    starts = np.empty(len(hit_objects), dtype=np.float32)
    ends = np.empty(len(hit_objects), dtype=np.float32)
    cols = np.empty(len(hit_objects), dtype=np.uint8)

    ln_count = 0
    short_ln_count = 0
    max_end = 0.0
    for i, (s, e, c) in enumerate(hit_objects):
        sf = float(s - first_t)
        ef = float(e - first_t)
        if not (math.isfinite(sf) and math.isfinite(ef)):
            return None, "non_finite"
        if ef < sf:
            ef = sf
        starts[i] = sf
        ends[i] = ef
        cols[i] = c
        if ef > sf:
            ln_count += 1
            if ef - sf < 80.0:
                short_ln_count += 1
        if ef > max_end:
            max_end = ef

    if not math.isfinite(max_end) or max_end < 0.0:
        return None, "bad_duration"

    # Temporary 20ms grid strictly for cross-source deduplication hashing (not stored)
    t_frames = min(int(max_end // DEDUP_STEP_MS) + 1, DEDUP_MAX_FRAMES)
    tmp_grid = np.zeros((t_frames, 7), dtype=np.uint8)
    for i in range(len(hit_objects)):
        sf = int(starts[i] // DEDUP_STEP_MS)
        if sf >= t_frames:
            continue
        ef = min(int(ends[i] // DEDUP_STEP_MS), t_frames - 1)
        c = int(cols[i])
        if ef <= sf:
            tmp_grid[sf, c] = 1
        else:
            tmp_grid[sf, c] = 2
            if ef > sf + 1:
                tmp_grid[sf + 1 : ef, c] = 3
            tmp_grid[ef, c] = 4
    dedup_grid_hash = hashlib.md5(tmp_grid.tobytes()).hexdigest()

    return {
        "source_type": source_type,
        "file_path": file_path,
        "folder": folder,
        "file_name": file_name,
        "title": title,
        "raw_title": raw_title,
        "song_key": normalize_song_key(title),
        "version": version,
        "level": int(level) if level is not None else None,
        "priority": priority,
        "note_count": len(hit_objects),
        "ln_count": ln_count,
        "short_ln_count": short_ln_count,
        "duration_ms": float(max_end),
        "dedup_grid_hash": dedup_grid_hash,
        "starts": starts,
        "ends": ends,
        "cols": cols,
    }, None


def parse_osu_text(
    text,
    *,
    file_path="",
    folder="",
    file_name="",
    require_level=True,
    min_notes=20,
    min_level=4,
):
    mode = None
    circle_size = None
    version_line = None
    title = ""
    hit_objects = []
    is_hitobjects = False

    for line in text.splitlines():
        stripped = line.strip()
        if stripped == "[HitObjects]":
            is_hitobjects = True
            continue
        if not is_hitobjects:
            if stripped.startswith("Mode:"):
                mode = stripped.split(":", 1)[1].strip()
            elif stripped.startswith("CircleSize:"):
                circle_size = stripped.split(":", 1)[1].strip()
            elif stripped.startswith("Version:"):
                version_line = stripped.split(":", 1)[1].strip()
            elif stripped.startswith("Title:"):
                title = stripped.split(":", 1)[1].strip()
        else:
            if not stripped or stripped.startswith("["):
                break
            parts = stripped.split(",")
            if len(parts) >= 4:
                try:
                    x = float(parts[0])
                    t = float(parts[2])
                    n_type = int(parts[3])
                    col = min(max(int(x * 7 // 512), 0), 6)
                    if (n_type & 128) and len(parts) > 5:
                        end_t = float(parts[5].split(":")[0])
                        if end_t <= t:
                            end_t = t
                    else:
                        end_t = t
                    hit_objects.append((t, end_t, col))
                except ValueError:
                    continue

    if mode != "3" or circle_size != "7":
        return None, "not_7k"

    level = None
    priority = None
    if require_level:
        if not version_line:
            return None, "no_version"
        match = LEVEL_REGEX.search(version_line)
        if not match:
            return None, "no_level"
        level = int(match.group(1))
        if level < min_level:
            return None, "low_level"
        priority = PRIORITY_DMJAM if any(tag in version_line for tag in DMJAM_TAGS) else PRIORITY_O2EZ

    if len(hit_objects) < min_notes:
        return None, "few_notes"

    return _finalize_chart(
        hit_objects,
        source_type="osu",
        file_path=file_path,
        folder=folder,
        file_name=file_name,
        title=title,
        raw_title=title,
        version=version_line or "",
        level=level,
        priority=priority,
    )


def parse_osu_file(file_path, *, require_level=True, min_notes=20, min_level=4):
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    except OSError:
        return None, "read_error"
    return parse_osu_text(
        text,
        file_path=file_path,
        folder=os.path.basename(os.path.dirname(file_path)),
        file_name=os.path.basename(file_path),
        require_level=require_level,
        min_notes=min_notes,
        min_level=min_level,
    )


def parse_ojn_file(file_path, folder_name, source_type="nsjam", priority=PRIORITY_NSJAM):
    try:
        file_len = os.path.getsize(file_path)
        with open(file_path, "rb") as f:
            h = f.read(300)
            if len(h) < 300:
                return None, "bad_header"
            sig = struct.unpack_from("<I", h, 4)[0]
            if sig != 0x006E6A6F:
                return None, "bad_sig"

            bpm = struct.unpack_from("<f", h, 16)[0]
            level = struct.unpack_from("<h", h, 24)[0]  # Hard HX level
            raw_title = h[108:172].split(b"\x00")[0].decode("cp949", errors="ignore").strip()
            artist = h[172:204].split(b"\x00")[0].decode("cp949", errors="ignore").strip()
            hard_off = struct.unpack_from("<i", h, 292)[0]
            cover_off = min(struct.unpack_from("<i", h, 296)[0], file_len)

            if level <= 3:
                return None, "low_level"
            if source_type == "private" and ENTERTAINMENT_PREFIX_RE.match(raw_title.strip()):
                return None, "entertainment"
            if hard_off < 300 or hard_off >= file_len or cover_off <= hard_off:
                return None, "bad_offset"
            if not math.isfinite(bpm) or bpm <= 0.0:
                return None, "bad_bpm"

            f.seek(hard_off)
            buf = f.read(cover_off - hard_off)
    except OSError:
        return None, "read_error"

    events = []
    pos = 0
    buf_len = len(buf)
    unpack_hdr = struct.Struct("<ihh").unpack_from
    unpack_f32 = struct.Struct("<f").unpack_from
    unpack_note = struct.Struct("<hBB").unpack_from

    while pos + 8 <= buf_len:
        m, ch, cnt = unpack_hdr(buf, pos)
        pos += 8
        if cnt <= 0:
            continue
        if pos + cnt * 4 > buf_len:
            break
        if m < 0:
            pos += cnt * 4
            continue
        if ch in (0, 1):
            for i in range(cnt):
                val = unpack_f32(buf, pos)[0]
                pos += 4
                if val > 0.0 and math.isfinite(val):
                    events.append((m, i / cnt, ch, val, 0))
        elif 2 <= ch <= 8:
            for i in range(cnt):
                val, _vol_pan, n_type = unpack_note(buf, pos)
                pos += 4
                if val != 0:
                    events.append((m, i / cnt, ch, val, n_type % 4))
        else:
            pos += cnt * 4

    if not events:
        return None, "empty"

    events.sort(key=lambda e: (e[0], e[1], 0 if e[2] == 1 else 1))

    max_m = max(e[0] for e in events)
    ts = [1.0] * (max_m + 1)
    for m, _epos, ch, val, _flag in events:
        if ch == 0 and val > 1e-10:
            ts[m] = val

    cur_bpm = bpm
    last_m = 0
    last_pos = 0.0
    time_offset = 0.0
    raw_notes = []

    for m, epos, ch, val, flag in events:
        if ch == 1:
            prev_bpm = cur_bpm
            cur_bpm = val
            for i in range(last_m, m):
                time_offset += (1.0 - last_pos) * 240000.0 / prev_bpm * ts[i]
                last_pos = 0.0
                last_m = i + 1
            time_offset += (epos - last_pos) * 240000.0 / prev_bpm * ts[m]
            last_pos = epos
            last_m = m
        elif 2 <= ch <= 8:
            for i in range(last_m, m):
                time_offset += (1.0 - last_pos) * 240000.0 / cur_bpm * ts[i]
                last_pos = 0.0
                last_m = i + 1
            t_ms = time_offset + (epos - last_pos) * 240000.0 / cur_bpm * ts[m]
            raw_notes.append((t_ms, ch - 2, flag))

    # Pair LN heads (2) with next LN tail (3) per lane using exact float ms
    hit_objects = []
    pending_holds = [[] for _ in range(7)]
    for t_ms, col, flag in raw_notes:
        if flag == 0:
            hit_objects.append((t_ms, t_ms, col))
        elif flag == 2:
            pending_holds[col].append(t_ms)
        elif flag == 3:
            if pending_holds[col]:
                s_ms = pending_holds[col].pop(0)
                hit_objects.append((s_ms, t_ms if t_ms > s_ms else s_ms, col))
            else:
                hit_objects.append((t_ms, t_ms, col))
    for col in range(7):
        for s_ms in pending_holds[col]:
            hit_objects.append((s_ms, s_ms, col))

    if len(hit_objects) < 20:
        return None, "few_notes"

    song_title = f"{artist} - {raw_title}".strip(" -") if artist else raw_title
    return _finalize_chart(
        hit_objects,
        source_type=source_type,
        file_path=file_path,
        folder=folder_name,
        file_name=os.path.basename(file_path),
        title=song_title,
        raw_title=raw_title,
        version=f"[{source_type.upper()}] [{folder_name}] [{level}]",
        level=level,
        priority=priority,
    )


def are_charts_duplicate(c1, c2):
    if c1["dedup_grid_hash"] == c2["dedup_grid_hash"]:
        return True
    n1, n2 = c1["note_count"], c2["note_count"]
    denom = max(n1, n2, 1)
    ln_diff_ratio = abs(c1["ln_count"] - c2["ln_count"]) / denom
    if ln_diff_ratio > 0.02:
        return False
    dur_diff = abs(c1["duration_ms"] - c2["duration_ms"])
    tok1 = clean_tokens(c1["title"])
    tok2 = clean_tokens(c2["title"])
    if abs(n1 - n2) / denom <= 0.01 and dur_diff <= 1000.0 and tok1 and tok2 and (tok1 & tok2):
        return True
    if n1 == n2 and c1["level"] == c2["level"] and dur_diff <= 500.0:
        return True
    return False
