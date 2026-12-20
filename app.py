import gc, io, os, re, tempfile
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_escape
import numpy as np
import librosa, soundfile as sf
import speech_recognition as sr
import verovio, cairosvg, qrcode
from pypdf import PdfWriter
import streamlit as st

st.set_page_config(page_title="MP3 to Multi-Instrument Sheet Music", page_icon="🎼", layout="centered")

LANGS = {
    "en": ("English (Global)", "en-US", "🎼 MP3 to Multi-Instrument Sheet Music", "Instrument:", "Vocal Language:", "Target Key:", "Upload Audio (MP3/WAV)", "Generate Sheet Music", "Transcribing score & lyrics...", "No clear melody/rhythm detected.", "Done! {inst} | Key: {key} ({n} notes).", "Lyrics (Editable):", "Sheet Music Preview (Page 1)", "⬇️ Download PNG", "📄 Download PDF", "Song Title:", "Transcribed Score", "☕ Buy me a coffee (Support this free tool)"),
    "vi": ("Tiếng Việt (Việt Nam)", "vi-VN", "🎼 Chuyển MP3 sang Sheet Nhiều Nhạc Cụ", "Chọn Nhạc Cụ:", "Ngôn ngữ lời hát:", "Chọn Tông:", "Chọn file nhạc (MP3/WAV)", "Tạo Sheet Nhạc", "Đang phân tích bản nhạc & chép lời...", "Không nhận diện được giai điệu rõ.", "Hoàn tất! Nhạc cụ: {inst} | Tông: {key} ({n} nốt).", "Lời bài hát (Có thể sửa):", "Xem trước bản nhạc (Trang 1)", "⬇️ Tải Ảnh (PNG)", "📄 Tải PDF", "Tên bài hát:", "Bản Nhạc Ký Âm", "☕ Mời tác giả ly cà phê (Vietcombank QR)"),
    "ja": ("日本語 (日本)", "ja-JP", "🎼 MP3 マルチ楽器楽譜作成", "楽器選択:", "ボーカル言語:", "調性:", "音声ファイル (MP3/WAV)", "楽譜を生成", "解析中...", "メロディ未検出", "完了！{inst} | 調性: {key}（{n}音符）", "歌詞（編集可能）:", "プレビュー", "⬇️ PNG保存", "📄 PDF保存", "曲名:", "Transcribed Score", "☕ コーヒーをおごる"),
    "ko": ("한국어 (대한민국)", "ko-KR", "🎼 MP3 다중 악기 악보 변환", "악기 선택:", "보컬 언어:", "조성:", "오디오 업로드 (MP3/WAV)", "악보 생성", "분석 중...", "멜로디 미감지", "완료! {inst} | 조성: {key} ({n}음표)", "가사 (수정 가능):", "미리보기", "⬇️ PNG 다운로드", "📄 PDF 다운로드", "곡 제목:", "Transcribed Score", "☕ 커피 한 잔 후원하기"),
    "zh": ("中文 (简体/繁體)", "zh-CN", "🎼 MP3 多乐器专业五线谱", "选择乐器:", "人声语言:", "选择调性:", "上传音频 (MP3/WAV)", "生成乐谱", "正在生成乐谱...", "未检测到旋律", "完成！{inst} | 调性: {key}（{n} 音符）", "歌词（可编辑）:", "预览", "⬇️ 下载 PNG", "📄 下载 PDF", "歌曲名称:", "Transcribed Score", "☕ 请作者喝杯咖啡")
}

INSTRUMENTS = {
    "violin": ("🎻 Violin (Vĩ cầm)", 55, 88, 0),
    "flute": ("🪈 Flute / Dizi / Sáo Tiêu", 60, 91, 0),
    "piano": ("🎹 Piano / Keyboard", 48, 88, 0),
    "guitar": ("🎸 Guitar (Tab/Standard)", 52, 84, 0),
    "sax": ("🎺 Saxophone / Trumpet (B♭)", 55, 86, 2),
    "drums": ("🥁 Drums / Percussion (Trống)", 48, 84, 0)
}

KEY_OPTIONS = {
    "auto": ("Original Key (Auto)", None, None),
    "C": ("C Major / A Minor (No ♯/♭)", 0, 0),
    "G": ("G Major / E Minor (1♯: F♯)", 7, 1),
    "D": ("D Major / B Minor (2♯: F♯, C♯)", 2, 2),
    "F": ("F Major / D Minor (1♭: B♭)", 5, -1)
}

CHUNK_SECONDS = 30.0
SAMPLE_RATE = 16000

# --- Score layout -----------------------------------------------------------
# A narrow Verovio page (same A4 proportions) makes the staff and the note heads big
# enough to hold the note names once the page is scaled to A4 for the PNG / PDF.
PAGE_WIDTH = 950
PAGE_HEIGHT = 1344
SCORE_SCALE = 40
LYRIC_SIZE = 2.0           # lyric font size (Verovio units; 2.0 is the minimum)
LYRIC_FONT = "DejaVu Sans"  # sans-serif font with full Vietnamese diacritics
LYRIC_SHRINK = 0.86        # final lyric font = layout size * this
LYRIC_CHAR_W = 0.62        # average glyph width / font size, used to estimate lyric width
MEASURES_PER_LINE = 4      # maximum number of equal-width bars per staff line
LYRIC_TOLERANCE = 0.05     # share of words allowed to be a little tight when choosing bars per line
LYRIC_FIT_TOTAL = 74.0     # lyric room on one line (internal width / 90), shared by its bars
BAR_ROOM = 6900            # horizontal room (internal units) left for bars after clef / key


# ----------------------------------------------------------------------------
# Music helpers
# ----------------------------------------------------------------------------
def detect_root_and_fifths(notes):
    pcs = tuple(m % 12 for m in notes)
    root_pc = max(set(pcs), key=pcs.count)
    fs, cs, bb, eb = pcs.count(6), pcs.count(1), pcs.count(10), pcs.count(3)
    if bb > fs and bb >= 2:
        return root_pc, (-2, "B♭ Major / G Minor") if eb >= 2 else (-1, "F Major / D Minor")
    if fs >= 2:
        return root_pc, (2, "D Major / B Minor") if cs >= 2 else (1, "G Major / E Minor")
    return root_pc, (0, "C Major / A Minor")


def midi_to_xml_pitch(m, fifths, min_m, max_m):
    while m < min_m:
        m += 12
    while m > max_m:
        m -= 12
    octave = (m // 12) - 1
    pc = m % 12
    if fifths < 0:
        steps = ("C", "D", "D", "E", "E", "F", "G", "G", "A", "A", "B", "B")
        alters = (0, -1, 0, -1, 0, 0, -1, 0, -1, 0, -1, 0)
    else:
        steps = ("C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B")
        alters = (0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0)
    return steps[pc], alters[pc], octave


def segment_notes(mids, voiced, min_frames=6):
    """Group consecutive frames with the same pitch into (midi, frame_count) notes."""
    notes, cur, cnt = [], None, 0
    for i, v in enumerate(voiced):
        m = int(round(mids[i])) if (v and not np.isnan(mids[i])) else None
        if m == cur:
            cnt += 1
        else:
            if cur is not None and cnt >= min_frames:
                notes.append((cur, cnt))
            cur, cnt = m, 1
    # BUGFIX: the last note of every chunk used to be dropped.
    if cur is not None and cnt >= min_frames:
        notes.append((cur, cnt))
    return notes


def rest_xml(units):
    ntype = {1: "eighth", 2: "quarter", 4: "half"}[units]
    return f'<note><rest/><duration>{units}</duration><type>{ntype}</type></note>'


def pad_with_rests(units_left):
    """Fill the remainder of a 4/4 measure (8 eighth-units) with rests."""
    out = []
    for u in (4, 2, 1):
        while units_left >= u:
            out.append(rest_xml(u))
            units_left -= u
    return out


def note_label(step, alter):
    """International note name: C D E F G A B, with # or b for accidentals."""
    return step + ("#" if alter > 0 else "b" if alter < 0 else "")


def choose_per_line(measures):
    """Pick how many equal-width bars go on one line so neighbouring lyric words never collide.

    A bar's width is shared out between its notes (and rests) roughly like Verovio does
    (longer notes get more room, but less than proportionally); a word must fit in its
    note's slot. The most bars per line (4 down to 2) for which every word fits is used."""
    def fits(n_bars):
        bar_w = LYRIC_FIT_TOTAL / n_bars
        words_total = bad = 0
        for m_notes, beats in measures:
            slots = [u for _, u, _ in m_notes]
            rest = 8 - beats
            for u in (4, 2, 1):
                while rest >= u:
                    slots.append(u)
                    rest -= u
            total = sum(u ** 0.6 for u in slots)
            for _, u, word in m_notes:
                if not word:
                    continue
                words_total += 1
                room = bar_w * (u ** 0.6) / total
                need = len(word) * LYRIC_SIZE * LYRIC_CHAR_W * LYRIC_SHRINK + 0.5
                bad += need > room
        # a few tight words are acceptable, a whole line of collisions is not
        return bad <= LYRIC_TOLERANCE * max(words_total, 1)

    per_line = MEASURES_PER_LINE
    while per_line > 2 and not fits(per_line):
        per_line -= 1
    return per_line


def build_musicxml(notes_dur, words, title, fifths, shift, inst_id):
    """Return (musicxml_string, labels, per_line): labels maps note id -> international note name."""
    inst_name, min_m, max_m, inst_shift = INSTRUMENTS[inst_id]
    clean_inst = xml_escape(inst_name.split(" ", 1)[1])

    measures, cur_m, cur_beats = [], [], 0
    for idx, (m, units) in enumerate(notes_dur):
        u = 4 if units >= 18 else (2 if units >= 10 else 1)
        if cur_beats + u > 8 and cur_m:
            measures.append((cur_m, cur_beats))
            cur_m, cur_beats = [], 0
        cur_m.append((m + shift + inst_shift, u, words[idx] if idx < len(words) else ""))
        cur_beats += u
    if cur_m:
        measures.append((cur_m, cur_beats))
    per_line = choose_per_line(measures)

    # BUGFIX: title must be XML-escaped (a "&" or "<" in the song name broke the score).
    # BUGFIX: removed the bogus DOCTYPE URL; Verovio does not need it.
    # The song title and the instrument name are written as two centred lines ABOVE the
    # staff (credits); the part name beside the staff is hidden.
    xml = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<score-partwise version="3.1">',
        f'<work><work-title>{xml_escape(title)}</work-title></work>',
        f'<credit page="1"><credit-type>title</credit-type><credit-words justify="center" halign="center" valign="top">{xml_escape(title)}</credit-words></credit>',
        f'<credit page="1"><credit-type>subtitle</credit-type><credit-words justify="center" halign="center" valign="top">{clean_inst}</credit-words></credit>',
        f'<part-list><score-part id="P1"><part-name print-object="no">{clean_inst}</part-name></score-part></part-list>',
        '<part id="P1">'
    ]
    labels, note_no = {}, 0

    for m_idx, (m_notes, m_beats) in enumerate(measures):
        xml.append(f'<measure number="{m_idx + 1}">')
        # Fixed number of bars per line -> every line has the same, evenly sized bars.
        if m_idx > 0 and m_idx % per_line == 0:
            xml.append('<print new-system="yes"/>')
        if m_idx == 0:
            if inst_id == "drums":
                xml.append('<attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>percussion</sign><line>2</line></clef></attributes>')
            elif inst_id == "guitar":
                xml.append(f'<attributes><divisions>2</divisions><key><fifths>{fifths}</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line><clef-octave-change>-1</clef-octave-change></clef></attributes>')
            else:
                xml.append(f'<attributes><divisions>2</divisions><key><fifths>{fifths}</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>')
        for n_i, (m, u, word) in enumerate(m_notes):
            ntype = {1: "eighth", 2: "quarter", 4: "half"}[u]
            note_no += 1
            nid = f"n{note_no}"
            xml.append(f'<note id="{nid}">')
            if inst_id == "drums":
                d_step, d_oct = ("F", 4) if m < 62 else ("C", 5)
                xml.append(f'<unpitched><display-step>{d_step}</display-step><display-octave>{d_oct}</display-octave></unpitched>')
            else:
                step, alter, octv = midi_to_xml_pitch(m, fifths, min_m, max_m)
                xml.append(f'<pitch><step>{step}</step><alter>{alter}</alter><octave>{octv}</octave></pitch>')
                labels[nid] = note_label(step, alter)
            xml.append(f'<duration>{u}</duration><type>{ntype}</type>')
            if inst_id == "violin" and m_idx == 0 and n_i == 0:
                xml.append('<notations><technical><down-bow/></technical></notations>')
            if word and inst_id != "drums":
                xml.append(f'<lyric number="1"><text>{xml_escape(word)}</text></lyric>')
            xml.append('</note>')
        # Complete every bar to 4/4 so barlines stay aligned.
        xml.extend(pad_with_rests(8 - m_beats))
        xml.append('</measure>')
    xml.append('</part></score-partwise>')
    return "\n".join(xml), labels, per_line


# ----------------------------------------------------------------------------
# Audio analysis
# ----------------------------------------------------------------------------
def analyze_audio(data, filename, want_lyrics, speech_lang, progress=None):
    """Return (notes_dur, words_aligned_to_notes, list_of_recognised_text)."""
    ext = os.path.splitext(filename)[1].lower() or ".mp3"
    all_notes, al_words, raw_lyr = [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        # BUGFIX: use a fixed safe file name instead of the user's original name.
        p = os.path.join(tmp, "input" + ext)
        with open(p, "wb") as f:
            f.write(data)
        n_chk = max(1, int(np.ceil(librosa.get_duration(path=p) / CHUNK_SECONDS)))
        rec = sr.Recognizer()
        for ci in range(n_chk):
            y, rate = librosa.load(p, sr=SAMPLE_RATE, offset=ci * CHUNK_SECONDS, duration=CHUNK_SECONDS)
            if len(y) < 1600:
                continue
            f0, vcd, _ = librosa.pyin(y, fmin=librosa.note_to_hz("C3"), fmax=librosa.note_to_hz("C6"), sr=rate)
            mids = librosa.hz_to_midi(f0)
            cn = segment_notes(mids, vcd)
            cw = []
            if want_lyrics:
                try:
                    wp = os.path.join(tmp, f"c_{ci}.wav")
                    sf.write(wp, y, rate)
                    with sr.AudioFile(wp) as src:
                        txt = rec.recognize_google(rec.record(src), language=speech_lang)
                        cw = txt.split()
                        raw_lyr.append(txt)
                except Exception:
                    pass  # lyrics are optional (needs internet / clear vocals)
            for ni in range(len(cn)):
                al_words.append(cw[ni] if ni < len(cw) else "")
            all_notes.extend(cn)
            del y, f0, vcd, mids
            gc.collect()
            if progress is not None:
                progress.progress(min(1.0, (ci + 1) / n_chk))
    return all_notes, al_words, raw_lyr


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)


def _tag(name):
    return f"{{{SVG_NS}}}{name}"


def _classes(el):
    return (el.get("class") or "").split()


def _fmt(v):
    return str(int(round(v)))


def _map_path(d, fx):
    """Apply fx to every x coordinate of an absolute SVG path (M/L/C/Q/S commands)."""
    out, idx = [], 0
    for tok in re.findall(r"[A-Za-z]|-?\d+(?:\.\d+)?", d):
        if tok.isalpha():
            out.append(tok)
            idx = 0
        else:
            v = float(tok)
            out.append(_fmt(fx(v)) if idx % 2 == 0 else _fmt(v))
            idx += 1
    return " ".join(out)


def _remap(el, fx, skip=()):
    """Move every x coordinate under `el` through fx (glyphs themselves keep their size)."""
    cls = _classes(el)
    if any(c in skip for c in cls):
        return
    if "ledgerLines" in cls:  # keep ledger lines the same length, only move them
        for pth in el.iter(_tag("path")):
            n = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", pth.get("d", ""))]
            if len(n) >= 4:
                half = abs(n[2] - n[0]) / 2
                c = fx((n[0] + n[2]) / 2)
                pth.set("d", f"M {_fmt(c - half)} {_fmt(n[1])} L {_fmt(c + half)} {_fmt(n[3])}")
        return
    tag = el.tag
    if tag == _tag("path") and el.get("d"):
        el.set("d", _map_path(el.get("d"), fx))
    elif tag == _tag("use") and el.get("transform", "").startswith("translate("):
        m = re.match(r"translate\(([\d.\-]+),\s*([\d.\-]+)\)(.*)", el.get("transform"))
        if m:
            el.set("transform", f"translate({_fmt(fx(float(m.group(1))))}, {m.group(2)}){m.group(3)}")
    elif tag in (_tag("text"), _tag("tspan")) and el.get("x") is not None:
        el.set("x", _fmt(fx(float(el.get("x")))))
    elif tag == _tag("polygon") and el.get("points"):
        pts = re.findall(r"(-?[\d.]+)[, ]\s*(-?[\d.]+)", el.get("points"))
        el.set("points", " ".join(f"{_fmt(fx(float(x)))},{_fmt(float(y))}" for x, y in pts))
    for ch in list(el):
        _remap(ch, fx, skip)


def _content_start(measure):
    """x where the first bar's real content (notes, lyrics) begins, i.e. right after clef/key/time."""
    xs = []
    skip = ("clef", "keySig", "meterSig", "barLine", "mNum")
    def walk(el):
        if any(c in skip for c in _classes(el)):
            return
        if el.tag == _tag("use") and el.get("transform", "").startswith("translate("):
            xs.append(float(re.match(r"translate\(([\d.\-]+)", el.get("transform")).group(1)))
        elif el.tag == _tag("text") and el.get("x") is not None:
            xs.append(float(el.get("x")))
        for ch in el:
            walk(ch)
    walk(measure)
    return min(xs) if xs else 0.0


def equalize_bars(root, grid=None):
    """Give every bar of every line exactly the same width, with the barlines of all lines
    stacked in the same columns. Returns the grid so other pages can reuse it."""
    systems = [g for g in root.iter(_tag("g")) if "system" in _classes(g)]
    rows_per_sys = []
    for sy in systems:
        rows = []
        for m in (c for c in sy if "measure" in _classes(c)):
            staff = next((c for c in m if "staff" in _classes(c)), None)
            line = next((c for c in staff if c.tag == _tag("path")), None) if staff is not None else None
            if line is None:
                continue
            nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", line.get("d"))]
            rows.append((m, nums[0], nums[2]))
        rows_per_sys.append(rows)
    if not any(rows_per_sys):
        return grid
    if grid is None:
        first = next(r for r in rows_per_sys if r)
        n_full = len(first)
        end = first[-1][2]
        start = _content_start(first[0][0])
        width = (end - start) / n_full
        grid = [end - (n_full - k) * width for k in range(1, n_full + 1)]
    for rows in rows_per_sys:
        s_start = _content_start(rows[0][0]) if rows else 0
        for k, (m, a, b) in enumerate(rows):
            if k >= len(grid):
                break
            if k == 0:
                src_a, dst_a, hdr = s_start, s_start, s_start
            else:
                src_a, dst_a, hdr = rows[k - 1][2], grid[k - 1], None
            src_b, dst_b = b, grid[k]
            ratio = (dst_b - dst_a) / (src_b - src_a) if src_b != src_a else 1.0

            def fx(x, src_a=src_a, dst_a=dst_a, ratio=ratio, hdr=hdr):
                if hdr is not None and x < hdr - 1:
                    return x          # clef / key signature / bar number stay where they are
                return dst_a + (x - src_a) * ratio

            _remap(m, fx, skip=("clef", "keySig", "meterSig") if k == 0 else ())
    return grid


def add_note_names(root, labels):
    """Write the international note name inside every note head."""
    for note in root.iter(_tag("g")):
        if "note" not in _classes(note) or note.get("id") not in labels:
            continue
        head = next((c for c in note if "notehead" in _classes(c)), None)
        use = next((c for c in head if c.tag == _tag("use")), None) if head is not None else None
        if use is None:
            continue
        m = re.match(r"translate\(([\d.\-]+),\s*([\d.\-]+)\)\s*scale\(([\d.]+)", use.get("transform", ""))
        if not m:
            continue
        tx, ty, sc = float(m.group(1)), float(m.group(2)), float(m.group(3))
        glyph = use.get(f"{{{XLINK_NS}}}href", "")[1:5]
        name = labels[note.get("id")]
        k = sc / 0.72
        head_w = (304 if glyph == "E0A2" else 212) * k
        hollow = glyph in ("E0A3", "E0A2")          # half / whole notes have an open head
        fs = ((100 if hollow else 118) if len(name) > 1 else (125 if hollow else 150)) * k
        txt = ET.SubElement(head, _tag("text"), {
            "x": _fmt(tx + head_w / 2), "y": _fmt(ty + fs * 0.36), "font-size": f"{fs:.0f}px",
            "font-weight": "bold", "text-anchor": "middle", "stroke": "none",
            "fill": "#ffffff" if glyph == "E0A4" else "#000000",  # white on solid heads
        })
        txt.text = name


def style_svg(svg, labels, grid=None):
    """Post-process Verovio's SVG: equal-width bars, sans-serif lyrics, note names inside
    the note heads (international notation) and a clear title / instrument heading.
    Returns (svg_string, grid)."""
    font = f"{LYRIC_FONT}, sans-serif"
    try:
        root = ET.fromstring(svg)
        grid = equalize_bars(root, grid)
        add_note_names(root, labels)
        # Lyrics a little smaller than the layout assumed, so neighbouring words keep a gap.
        for syl in root.iter(_tag("g")):
            if "syl" in _classes(syl):
                for t in syl.iter(_tag("tspan")):
                    fs = t.get("font-size", "")
                    if fs.endswith("px") and fs != "0px":
                        t.set("font-size", f"{float(fs[:-2]) * LYRIC_SHRINK:.0f}px")
        # Title (bigger, bold) and instrument name (smaller) on their own lines above the staff.
        for head in root.iter(_tag("g")):
            if "pgHead" in _classes(head):
                big = [t for t in head.iter(_tag("tspan")) if t.get("font-size") == "306px"]
                for i, t in enumerate(big):
                    t.set("font-size", "420px" if i == 0 else "270px")
                    if i == 0:
                        t.set("font-weight", "bold")
        out = ET.tostring(root, encoding="unicode")
    except Exception:
        out = svg  # never lose the score because of cosmetic post-processing
    return out.replace('font-family="Times, serif"', f'font-family="{font}"'), grid


def render_score(notes, words, title, fifths, shift, inst_id):
    """Return (png_bytes_of_page_1, pdf_bytes_of_all_pages)."""
    xml_str, labels, per_line = build_musicxml(notes, words, title, fifths, shift, inst_id)
    tk = verovio.toolkit(False)  # don't load fonts yet; the path is set just below
    # BUGFIX: Streamlit runs the script in a worker thread, where Verovio falls
    # back to a non-existent build-time font path ("Bravura font could not be
    # loaded"). Point the toolkit at the fonts bundled with the package.
    font_dir = os.path.join(os.path.dirname(verovio.__file__), "data")
    if os.path.isdir(font_dir):
        tk.setResourcePath(font_dir)
    tk.setOptions({
        "scale": SCORE_SCALE, "pageWidth": PAGE_WIDTH, "pageHeight": PAGE_HEIGHT,
        "adjustPageHeight": 1, "svgViewBox": 1,
        "breaks": "encoded",      # exactly MEASURES_PER_LINE bars per line
        # Same minimum width for every bar, sized so `per_line` bars exactly fill a line.
        "measureMinWidth": max(10, min(30, int(BAR_ROOM / per_line / 87.5))),
        "lyricSize": LYRIC_SIZE, "lyricWordSpace": 1.2, "lyricTopMinMargin": 2.5,
    })
    if not tk.loadData(xml_str):
        raise ValueError("Verovio could not read the generated MusicXML.")

    # BUGFIX: the old fix_svg() replaced Verovio's <svg ...> tag, which removed
    # xmlns:xlink and crashed cairosvg ("unbound prefix"), and forced a wrong
    # viewBox. Verovio's own SVG is valid, so just let cairosvg scale it.
    pages, grid = [], None
    for p_i in range(1, tk.getPageCount() + 1):
        page_svg, grid = style_svg(tk.renderToSVG(p_i), labels, grid)
        pages.append(page_svg)
    png_bytes = cairosvg.svg2png(bytestring=pages[0].encode("utf-8"),
                                 output_width=1400, background_color="white")

    writer = PdfWriter()
    for svg_page in pages:
        p_pdf = cairosvg.svg2pdf(bytestring=svg_page.encode("utf-8"),
                                 output_width=595, background_color="white")
        writer.append(io.BytesIO(p_pdf))
    pdf_out = io.BytesIO()
    writer.write(pdf_out)
    return png_bytes, pdf_out.getvalue()


def make_vcb_qr():
    payload = "00020101021138570010A00000072701270006970436011304810008708110208QRIBFTTA53037045802VN6304"
    crc = 0xFFFF
    for b in payload.encode("utf-8"):
        crc ^= (b << 8)
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if (crc & 0x8000) else (crc << 1)
            crc &= 0xFFFF
    img = qrcode.make(f"{payload}{crc:04X}", border=1)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
try:
    hdr = st.context.headers.get("Accept-Language", "en").split(",")[0].split("-")[0].lower()
    def_lang = hdr if hdr in LANGS else "en"
except Exception:
    def_lang = "en"

keys = list(LANGS.keys())
lang = st.selectbox("🌐 Language:", keys, index=keys.index(def_lang), format_func=lambda k: LANGS[k][0])
t = LANGS[lang]
st.title(t[2])

r1c1, r1c2 = st.columns(2)
song_title = r1c1.text_input(t[15], placeholder="My Song", key="song_title")
inst_key = r1c2.selectbox(t[3], list(INSTRUMENTS.keys()), format_func=lambda k: INSTRUMENTS[k][0], key="inst_key")

r2c1, r2c2 = st.columns(2)
v_lang = r2c1.selectbox(t[4], keys, index=keys.index(lang), format_func=lambda k: LANGS[k][0])
target_key = r2c2.selectbox(t[5], list(KEY_OPTIONS.keys()), format_func=lambda k: KEY_OPTIONS[k][0], key="target_key")

# Fixed keys keep the uploaded file and choices when the UI language (and so the labels) changes.
uploaded = st.file_uploader(t[6], type=("mp3", "wav"), key="uploader")

if not uploaded:
    st.session_state.pop("result", None)

if uploaded and st.button(t[7]):
    try:
        with st.spinner(t[8]):
            prog = st.progress(0.0)
            notes, words, lyr = analyze_audio(uploaded.getvalue(), uploaded.name,
                                              inst_key != "drums", LANGS[v_lang][1], prog)
            prog.empty()
        if not notes:
            st.session_state.pop("result", None)
            st.warning(t[9])
        else:
            # BUGFIX: keep the analysis in session_state. Before, everything lived
            # inside `if st.button(...)`, so editing the lyrics (or clicking a
            # download button) triggered a rerun and wiped the whole result.
            st.session_state["run_id"] = st.session_state.get("run_id", 0) + 1
            st.session_state["result"] = {"id": st.session_state["run_id"], "notes": notes,
                                          "words": words, "lyrics": " ".join(lyr)}
    except Exception as e:
        st.error(f"Error: {e}")

res = st.session_state.get("result")
if uploaded and res:
    try:
        notes = res["notes"]
        root_pc, (orig_fifths, orig_label) = detect_root_and_fifths([x[0] for x in notes])
        if target_key == "auto":
            shift, final_fifths, final_label = 0, orig_fifths, orig_label
        else:
            final_label, t_pc, final_fifths = KEY_OPTIONS[target_key]
            shift = t_pc - root_pc
            if shift > 6:
                shift -= 12
            elif shift < -6:
                shift += 12

        st.success(t[10].format(inst=INSTRUMENTS[inst_key][0], key=final_label, n=len(notes)))

        if inst_key != "drums":
            ed = st.text_area(t[11], value=res["lyrics"], key=f"lyrics_{res['id']}", height=100)
            fwords = ed.split() if ed.strip() != res["lyrics"].strip() else res["words"]
        else:
            fwords = []
        ftitle = song_title.strip() if song_title.strip() else t[16]

        png_bytes, pdf_bytes = render_score(notes, fwords, ftitle, final_fifths, shift, inst_key)
        st.image(png_bytes, caption=t[12], use_container_width=True)

        b1, b2 = st.columns(2)
        b1.download_button(t[13], png_bytes, f"{inst_key}_sheet_music.png", "image/png")
        b2.download_button(t[14], pdf_bytes, f"{inst_key}_sheet_music.pdf", "application/pdf")
    except Exception as e:
        st.error(f"Error: {e}")

st.divider()
with st.expander(t[17], expanded=False):
    c_qr, c_txt = st.columns([1, 2.5])
    c_qr.image(make_vcb_qr(), width=145)
    c_txt.markdown("**Vietcombank** (`BFTVVNVX`) • STK: `0481000870811` • Chủ TK: `NGUYEN DUC THO`")
