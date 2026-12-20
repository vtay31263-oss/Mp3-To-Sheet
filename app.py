import gc, io, os, re, tempfile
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
song_title = r1c1.text_input(t[15], placeholder="My Song")
inst_key = r1c2.selectbox(t[3], list(INSTRUMENTS.keys()), format_func=lambda k: INSTRUMENTS[k][0])

r2c1, r2c2 = st.columns(2)
v_lang = r2c1.selectbox(t[4], keys, index=keys.index(lang), format_func=lambda k: LANGS[k][0])
target_key = r2c2.selectbox(t[5], list(KEY_OPTIONS.keys()), format_func=lambda k: KEY_OPTIONS[k][0])

uploaded = st.file_uploader(t[6], type=("mp3", "wav"))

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
def build_musicxml(notes_dur, words, title, fifths, shift, inst_id):
    inst_name, min_m, max_m, inst_shift = INSTRUMENTS[inst_id]
    clean_inst = inst_name.split(" ", 1)[1]
    xml = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" "http://musicxml.org">',
        '<score-partwise version="3.1">',
        f'<work><work-title>{title}</work-title></work>',
        f'<part-list><score-part id="P1"><part-name>{clean_inst}</part-name></score-part></part-list>',
        '<part id="P1">'
    ]
    measures, cur_m, cur_beats = [], [], 0
    for idx, (m, units) in enumerate(notes_dur):
        u = 4 if units >= 18 else (2 if units >= 10 else 1)
        if cur_beats + u > 8 and cur_m:
            measures.append(cur_m)
            cur_m, cur_beats = [], 0
        cur_m.append((m + shift + inst_shift, u, words[idx] if idx < len(words) else ""))
        cur_beats += u
    if cur_m:
        measures.append(cur_m)

    for m_idx, m_notes in enumerate(measures):
        xml.append(f'<measure number="{m_idx + 1}">')
        if m_idx == 0:
            if inst_id == "drums":
                xml.append('<attributes><divisions>2</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>percussion</sign><line>2</line></clef></attributes>')
            elif inst_id == "guitar":
                xml.append(f'<attributes><divisions>2</divisions><key><fifths>{fifths}</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line><clef-octave-change>-1</clef-octave-change></clef></attributes>')
            else:
                xml.append(f'<attributes><divisions>2</divisions><key><fifths>{fifths}</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>')
        for n_i, (m, u, word) in enumerate(m_notes):
            ntype = {1: "eighth", 2: "quarter", 4: "half"}[u]
            xml.append('<note>')
            if inst_id == "drums":
                d_step, d_oct = ("F", 4) if m < 62 else ("C", 5)
                xml.append(f'<unpitched><display-step>{d_step}</display-step><display-octave>{d_oct}</display-octave></unpitched>')
            else:
                step, alter, octv = midi_to_xml_pitch(m, fifths, min_m, max_m)
                xml.append(f'<pitch><step>{step}</step><alter>{alter}</alter><octave>{octv}</octave></pitch>')
            xml.append(f'<duration>{u}</duration><type>{ntype}</type>')
            if inst_id == "violin" and m_idx == 0 and n_i == 0:
                xml.append('<notations><technical><down-bow/></technical></notations>')
            if word and inst_id != "drums":
                clean_w = word.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                xml.append(f'<lyric number="1"><text>{clean_w}</text></lyric>')
            xml.append('</note>')
        xml.append('</measure>')
    xml.append('</part></score-partwise>')
    return "\n".join(xml)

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
if uploaded and st.button(t[7]):
    with st.spinner(t[8]):
        with tempfile.TemporaryDirectory() as tmp:
            try:
                p = os.path.join(tmp, uploaded.name)
                with open(p, "wb") as f:
                    f.write(uploaded.getbuffer())
                n_chk = max(1, int(np.ceil(librosa.get_duration(path=p) / 30.0)))
                all_notes_dur, al_words, raw_lyr = [], [], []
                rec, prog = sr.Recognizer(), st.progress(0.0)
                for ci in range(n_chk):
                    y, sr_r = librosa.load(p, sr=16000, offset=ci * 30.0, duration=30.0)
                    if len(y) < 1600:
                        continue
                    f0, vcd, _ = librosa.pyin(y, fmin=librosa.note_to_hz("C3"), fmax=librosa.note_to_hz("C6"), sr=sr_r)
                    mids = librosa.hz_to_midi(f0)
                    cn, cur, cnt = [], None, 0
                    for i, v in enumerate(vcd):
                        m = int(round(mids[i])) if (v and not np.isnan(mids[i])) else None
                        if m == cur:
                            cnt += 1
                        else:
                            if cur is not None and cnt >= 6:
                                cn.append((cur, cnt))
                            cur, cnt = m, 1
                    cw = []
                    if inst_key != "drums":
                        try:
                            wp = os.path.join(tmp, f"c_{ci}.wav")
                            sf.write(wp, y, 16000)
                            with sr.AudioFile(wp) as src:
                                txt = rec.recognize_google(rec.record(src), language=LANGS[v_lang][1])
                                cw = txt.split()
                                raw_lyr.append(txt)
                        except Exception:
                            pass
                    for ni in range(len(cn)):
                        al_words.append(cw[ni] if ni < len(cw) else "")
                    all_notes_dur.extend(cn)
                    del y, f0, vcd, mids
                    gc.collect()
                    prog.progress(min(1.0, (ci + 1) / n_chk))

                if not all_notes_dur:
                    st.warning(t[9])
                else:
                    root_pc, (orig_fifths, orig_label) = detect_root_and_fifths([x[0] for x in all_notes_dur])
                    if target_key == "auto":
                        shift, final_fifths, final_label = 0, orig_fifths, orig_label
                    else:
                        t_label, t_pc, final_fifths = KEY_OPTIONS[target_key]
                        shift = (t_pc - root_pc)
                        if shift > 6:
                            shift -= 12
                        elif shift < -6:
                            shift += 12
                        final_label = t_label

                    inst_display = INSTRUMENTS[inst_key][0]
                    st.success(t[10].format(inst=inst_display, key=final_label, n=len(all_notes_dur)))
                    flyr = " ".join(raw_lyr)
                    if inst_key != "drums":
                        ed = st.text_area(t[11], value=flyr, height=100)
                        fwords = ed.split() if ed.strip() != flyr.strip() else al_words
                    else:
                        fwords = []
                    ftitle = song_title.strip() if song_title.strip() else t[16]

                    xml_str = build_musicxml(all_notes_dur, fwords, ftitle, final_fifths, shift, inst_key)
                    tk = verovio.toolkit()
                    tk.setOptions({"scale": 40, "pageWidth": 2100, "pageHeight": 2970, "adjustPageHeight": 1, "svgViewBox": 1})
                    tk.loadData(xml_str)
                    fix_svg = lambda s: re.sub(r'<svg[^>]*>', '<svg xmlns="' + 'http://' + 'www.w3.org/2000/svg" width="1400" height="1980" viewBox="0 0 2100 2970">', s, count=1)

                    svg_p1 = fix_svg(tk.renderToSVG(1))
                    png_bytes = cairosvg.svg2png(bytestring=svg_p1.encode("utf-8"))
                    st.image(png_bytes, caption=t[12], use_container_width=True)

                    writer = PdfWriter()
                    for p_i in range(1, tk.getPageCount() + 1):
                        p_svg = fix_svg(tk.renderToSVG(p_i))
                        p_pdf = cairosvg.svg2pdf(bytestring=p_svg.encode("utf-8"))
                        writer.append(io.BytesIO(p_pdf))
                    pdf_out = io.BytesIO()
                    writer.write(pdf_out)

                    b1, b2 = st.columns(2)
                    b1.download_button(t[13], png_bytes, f"{inst_key}_sheet_music.png", "image/png")
                    b2.download_button(t[14], pdf_out.getvalue(), f"{inst_key}_sheet_music.pdf", "application/pdf")
            except Exception as e:
                st.error(f"Error: {e}")

st.divider()
with st.expander(t[17], expanded=False):
    c_qr, c_txt = st.columns([1, 2.5])
    c_qr.image(make_vcb_qr(), width=145)
    c_txt.markdown("**Vietcombank** (`BFTVVNVX`) • STK: `0481000870811` • Chủ TK: `NGUYEN DUC THO`")
                        b1, b2 = st.columns(2)
                    b1.download_button(t[13], png_bytes, f"{inst_key}_sheet_music.png", "image/png")
                    b2.download_button(t[14], pdf_out.getvalue(), f"{inst_key}_sheet_music.pdf", "application/pdf")
            except Exception as e:
                st.error(f"Error: {e}")

st.divider()
with st.expander(t[17], expanded=False):
    c_qr, c_txt = st.columns([1, 2.5])
    c_qr.image(make_vcb_qr(), width=145)
    c_txt.markdown("**Vietcombank** (`BFTVVNVX`) • STK: `0481000870811` • Chủ TK: `NGUYEN DUC THO`")

