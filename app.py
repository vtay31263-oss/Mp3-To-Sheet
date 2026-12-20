import gc, io, os, tempfile
import numpy as np
import librosa, soundfile as sf
import matplotlib.pyplot as plt
import speech_recognition as sr
import streamlit as st

st.set_page_config(page_title="MP3 to Pro Sheet Music & Lyrics", page_icon="🎵", layout="centered")
DONATE_URL = "https://paypal.com"

LANGS = {
    "en": ("English (Global)", "en-US", "🎵 Pro MP3 to Sheet Music & Lyrics", "Auto-detects Key (Sharps ♯ / Flats ♭ like F♯, B♭), Treble Clef, 4/4 barlines, notes & aligned lyrics.", "Vocal Language:", "Upload Audio (MP3/WAV)", "Generate Pro Sheet Music", "Analyzing key, melody & lyrics...", "No clear melody detected.", "Done! Key: {key} ({n} notes).", "Full Lyrics (Editable):", "Preview", "⬇️ Download PNG", "📄 Download PDF", "Song Title:", "Transcribed Sheet Music", "☕ Buy me a coffee"),
    "vi": ("Tiếng Việt (Việt Nam)", "vi-VN", "🎵 Chuyển MP3 sang Sheet Nhạc Chuẩn Nhạc Lý", "Tự động nhận diện giọng (Hóa biểu Fa thăng ♯, Si giáng ♭ đầu khuông), vạch nhịp 4/4, ký hiệu nốt quốc tế và khớp lời dưới từng nốt.", "Ngôn ngữ giọng hát:", "Chọn file nhạc (MP3/WAV)", "Tạo Sheet Nhạc Chuẩn Nhạc Lý", "Đang phân tích giọng, nốt nhạc & chép lời...", "Không nhận diện được giai điệu rõ.", "Hoàn tất! Giọng: {key} ({n} nốt).", "Lời bài hát toàn bài (Có thể sửa):", "Xem trước", "⬇️ Tải Ảnh (PNG)", "📄 Tải PDF", "Tên bài hát:", "Bản Nhạc Ký Âm", "☕ Mời tác giả ly cà phê"),
    "ja": ("日本語 (日本)", "ja-JP", "🎵 無料 MP3 楽譜・歌詞作成", "調号(♯/♭)自動判定・ト音記号・4/4拍子・歌詞付き楽譜を作成。", "ボーカル言語:", "音声ファイル (MP3/WAV)", "楽譜を生成", "解析中...", "メロディ未検出", "完了！調性: {key}（{n}音符）", "歌詞（編集可能）:", "プレビュー", "⬇️ PNG保存", "📄 PDF保存", "曲名:", "Transcribed Sheet Music", "☕ コーヒーをおごる"),
    "ko": ("한국어 (대한민국)", "ko-KR", "🎵 무료 MP3 전문 악보 변환", "조표(♯/♭) 자동 인식, 높은음자리표, 마디선 및 가사 정렬.", "보컬 언어:", "오디오 업로드 (MP3/WAV)", "악보 생성", "분석 중...", "멜로디 미감지", "완료! 조성: {key} ({n}음표)", "전체 가사 (수정 가능):", "미리보기", "⬇️ PNG 다운로드", "📄 PDF 다운로드", "곡 제목:", "Transcribed Sheet Music", "☕ 커피 후원하기"),
    "zh": ("中文 (简体/繁體)", "zh-CN", "🎵 免费 MP3 专业五线谱与歌词", "自动识别调号(♯/♭)、高音谱号、小节线及歌词对齐导出PNG/PDF。", "人声语言:", "上传音频 (MP3/WAV)", "生成专业乐谱", "正在分析...", "未检测到旋律", "完成！调性: {key}（{n} 音符）", "完整歌词（可编辑）:", "预览", "⬇️ 下载 PNG", "📄 下载 PDF", "歌曲名称:", "Transcribed Sheet Music", "☕ 请作者喝杯咖啡"),
    "es": ("Español", "es-ES", "🎵 MP3 a Partitura Profesional", "Detecta armadura (♯/♭), Clave de Sol, compases y letra alineada.", "Idioma vocal:", "Subir audio (MP3/WAV)", "Generar Partitura", "Analizando...", "Sin melodía clara", "¡Listo! Tonalidad: {key} ({n} notas)", "Letra (Editable):", "Vista previa", "⬇️ Descargar PNG", "📄 Descargar PDF", "Título:", "Transcribed Sheet Music", "☕ Invítame un café"),
    "fr": ("Français", "fr-FR", "🎵 MP3 en Partition Professionnelle", "Détecte l'armure (♯/♭), Clé de Sol, mesures et paroles alignées.", "Langue vocale:", "Importer audio (MP3/WAV)", "Générer la Partition", "Analyse en cours...", "Aucune mélodie", "Terminé ! Tonalité : {key} ({n} notes)", "Paroles (Modifiables):", "Aperçu", "⬇️ Télécharger PNG", "📄 Télécharger PDF", "Titre:", "Transcribed Sheet Music", "☕ Offrez-moi un café")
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
st.write(t[3])

c1, c2 = st.columns(2)
song_title = c1.text_input(t[14], placeholder="My Song")
v_lang = c2.selectbox(t[4], keys, index=keys.index(lang), format_func=lambda k: LANGS[k][0])
uploaded = st.file_uploader(t[5], type=("mp3", "wav"))

KEY_SIGS = {"C / Am": ("none", (), ()), "G / Em (1♯: F♯)": ("sharp", (10,), (5,)), "D / Bm (2♯: F♯, C♯)": ("sharp", (10, 7), (5, 0)), "A / F♯m (3♯: F♯, C♯, G♯)": ("sharp", (10, 7, 11), (5, 0, 7)), "F / Dm (1♭: B♭)": ("flat", (6,), (10,)), "B♭ / Gm (2♭: B♭, E♭)": ("flat", (6, 9), (10, 3)), "E♭ / Cm (3♭: B♭, E♭, A♭)": ("flat", (6, 9, 5), (10, 3, 8))}

def detect_key(notes):
    pcs = tuple(m % 12 for m in notes)
    fs, cs, gs, bb, eb = pcs.count(6), pcs.count(1), pcs.count(8), pcs.count(10), pcs.count(3)
    if bb > fs and bb >= 2: return "B♭ / Gm (2♭: B♭, E♭)" if eb >= 2 else "F / Dm (1♭: B♭)"
    if fs >= 2: return ("A / F♯m (3♯: F♯, C♯, G♯)" if gs >= 2 else "D / Bm (2♯: F♯, C♯)") if cs >= 2 else "G / Em (1♯: F♯)"
    return "C / Am"

def note_info(m, flat):
    octv, pc = (m // 12) - 1, m % 12
    ns = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B") if flat else ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    st_p = (0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6, 6) if flat else (0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6)
    ac = ("", "♭", "", "♭", "", "", "♭", "", "♭", "", "♭", "") if flat else ("", "♯", "", "♯", "", "", "♯", "", "♯", "", "♯", "")
    return (octv - 4) * 7 + st_p[pc], ac[pc], f"{ns[pc]}{octv}"

def build_sheet(notes, words, title, key_name):
    per_line = 16
    lines = max(1, (len(notes) + per_line - 1) // per_line)
    stype, spos, spcs = KEY_SIGS[key_name]
    flat, soff = (stype == "flat"), len(spos) * 0.45
    fig, ax = plt.subplots(figsize=(12, 3.0 * lines + 0.8), dpi=150)
    ax.set_xlim(0, per_line + 3.2); ax.set_ylim(-lines * 16, 8); ax.axis("off")
    ax.text((per_line + 3.2) / 2, 5.5, title, fontsize=16, fontweight="bold", ha="center")
    ax.text(per_line + 2.6, 3.8, f"Key: {key_name}", fontsize=9.5, style="italic", ha="right")
    for l in range(lines):
        by, ex = -l * 16 - 2, per_line + 2.6
        for sl in range(2, 11, 2): ax.plot((0.5, ex), (by + sl, by + sl), color="black", lw=1)
        ax.plot((0.5, 0.5), (by + 2, by + 10), color="black", lw=1.3)
        ax.plot((ex, ex), (by + 2, by + 10), color="black", lw=1.8 if l == lines - 1 else 1.2)
        tv = np.linspace(0, 2.3 * np.pi, 70); r = 0.28 * (1 - tv / (3.2 * np.pi))
        ax.plot(0.9 + r * np.sin(tv), by + 4.0 + r * 3.8 * np.cos(tv), color="black", lw=1.6)
        ax.plot((0.9, 0.9), (by - 1.5, by + 11.5), color="black", lw=1.5); ax.scatter((0.75,), (by - 1.5,), color="black", s=25)
        for idx_s, sp in enumerate(spos): ax.text(1.45 + idx_s * 0.4, by + sp, "♯" if stype == "sharp" else "♭", fontsize=13, fontweight="bold", va="center", ha="center")
        if l == 0:
            ax.text(1.65 + soff, by + 8, "4", fontsize=12, fontweight="bold", va="center", ha="center")
            ax.text(1.65 + soff, by + 4, "4", fontsize=12, fontweight="bold", va="center", ha="center")
        s_idx = l * per_line
        for i, m in enumerate(notes[s_idx : s_idx + per_line]):
            idx, x, dm = s_idx + i, 2.4 + soff + i * 0.92, (m + 12 if m < 58 else m)
            pos, acc, _ = note_info(dm, flat); _, _, r_lbl = note_info(m, flat); y = by + pos
            if pos <= 0:
                for lg in range(0, pos - 1, -2): ax.plot((x - 0.3, x + 0.3), (by + lg, by + lg), color="black", lw=1)
            elif pos >= 12:
                for lg in range(12, pos + 1, 2): ax.plot((x - 0.3, x + 0.3), (by + lg, by + lg), color="black", lw=1)
            if acc and (dm % 12) not in spcs: ax.text(x - 0.38, y, acc, fontsize=11, va="center", ha="center")
            ax.scatter((x,), (y,), color="black", s=80, zorder=3)
            sd = 1 if pos < 6 else -1
            ax.plot((x + 0.13 * sd, x + 0.13 * sd), (y, y + 3.0 * sd), color="black", lw=1.2)
            if (i + 1) % 4 == 0 and (i + 1) < per_line: ax.plot((x + 0.46, x + 0.46), (by + 2, by + 10), color="black", lw=1)
            ax.text(x, by - 3.4, r_lbl, fontsize=8, fontweight="bold", ha="center")
            if idx < len(words) and words[idx]: ax.text(x, by - 5.6, words[idx], fontsize=8.5, color="#0055aa", ha="center")
    plt.tight_layout()
    png, pdf = io.BytesIO(), io.BytesIO()
    plt.savefig(png, format="png", bbox_inches="tight", facecolor="white"); plt.savefig(pdf, format="pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig); png.seek(0); pdf.seek(0)
    return png, pdf

if uploaded and st.button(t[6]):
    with st.spinner(t[7]):
        with tempfile.TemporaryDirectory() as tmp:
            try:
                p = os.path.join(tmp, uploaded.name)
                with open(p, "wb") as f: f.write(uploaded.getbuffer())
                n_chk = max(1, int(np.ceil(librosa.get_duration(path=p) / 30.0)))
                all_notes, al_words, raw_lyr = list(), list(), list()
                rec, prog = sr.Recognizer(), st.progress(0.0)
                for ci in range(n_chk):
                    y, sr_r = librosa.load(p, sr=16000, offset=ci * 30.0, duration=30.0)
                    if len(y) < 1600: continue
                    f0, vcd, _ = librosa.pyin(y, fmin=librosa.note_to_hz("C3"), fmax=librosa.note_to_hz("C6"), sr=sr_r)
                    mids = librosa.hz_to_midi(f0)
                    cn, cur, cnt = list(), None, 0
                    for i, v in enumerate(vcd):
                        m = int(round(mids[i])) if (v and not np.isnan(mids[i])) else None
                        if m == cur: cnt += 1
                        else:
                            if cur is not None and cnt >= 4: cn.append(cur)
                            cur, cnt = m, 1
                    cw = list()
                    try:
                        wp = os.path.join(tmp, f"c_{ci}.wav"); sf.write(wp, y, 16000)
                        with sr.AudioFile(wp) as src:
                            txt = rec.recognize_google(rec.record(src), language=LANGS[v_lang][1])
                            cw = txt.split(); raw_lyr.append(txt)
                    except Exception: pass
                    for ni in range(len(cn)): al_words.append(cw[ni] if ni < len(cw) else "")
                    all_notes.extend(cn)
                    del y, f0, vcd, mids; gc.collect()
                    prog.progress(min(1.0, (ci + 1) / n_chk))
                if not all_notes: st.warning(t[8])
                else:
                    dkey = detect_key(all_notes)
                    st.success(t[9].format(key=dkey, n=len(all_notes)))
                    flyr = " ".join(raw_lyr)
                    ed = st.text_area(t[10], value=flyr, height=110)
                    fwords = ed.split() if ed.strip() != flyr.strip() else al_words
                    ftitle = song_title.strip() if song_title.strip() else t[15]
                    png_b, pdf_b = build_sheet(all_notes, fwords, ftitle, dkey)
                    st.image(png_b, caption=t[11], use_container_width=True)
                    b1, b2 = st.columns(2)
                    b1.download_button(t[12], png_b.getvalue(), "pro_sheet_music.png", "image/png")
                    b2.download_button(t[13], pdf_b.getvalue(), "pro_sheet_music.pdf", "application/pdf")
            except Exception as e:
                st.error(f"Error: {e}")

st.divider()
st.link_button(t[16], DONATE_URL, use_container_width=True)

import gc, io, os, tempfile
import numpy as np
import librosa, soundfile as sf
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import speech_recognition as sr
import streamlit as st

st.set_page_config(page_title="MP3 to Pro Sheet Music & Lyrics", page_icon="🎵", layout="centered")
DONATE_URL = "https://paypal.com"

LANGS = {
    "en": ("English (Global)", "en-US", "🎵 Pro MP3 to Sheet Music & Lyrics", "Auto-detects Key Signature (Sharps ♯ / Flats ♭), Treble Clef, 4/4 barlines, international notes & aligned lyrics.", "Vocal Language:", "Upload Audio (MP3/WAV)", "Generate Pro Sheet Music", "Analyzing key, melody & lyrics...", "No clear melody detected.", "Done! Key: {key} ({n} notes).", "Full Lyrics (Editable):", "Preview (Page 1)", "⬇️ Download PNG", "📄 Download Multi-page PDF (A4)", "Song Title:", "Transcribed Sheet Music", "☕ Buy me a coffee"),
    "vi": ("Tiếng Việt (Việt Nam)", "vi-VN", "🎵 Chuyển MP3 sang Sheet Nhạc Chuẩn Nhạc Lý", "Tự động nhận diện giọng (Hóa biểu Fa thăng ♯, Si giáng ♭ chuẩn vị trí), vạch nhịp 4/4, ký hiệu nốt quốc tế và xuất PDF chuẩn khổ A4.", "Ngôn ngữ giọng hát:", "Chọn file nhạc (MP3/WAV)", "Tạo Sheet Nhạc Chuẩn Nhạc Lý", "Đang phân tích giọng, nốt nhạc & chép lời...", "Không nhận diện được giai điệu rõ.", "Hoàn tất! Giọng: {key} ({n} nốt).", "Lời bài hát toàn bài (Có thể sửa):", "Xem trước (Trang 1)", "⬇️ Tải Ảnh (PNG)", "📄 Tải PDF Chuẩn A4", "Tên bài hát:", "Bản Nhạc Ký Âm", "☕ Mời tác giả ly cà phê"),
    "ja": ("日本語 (日本)", "ja-JP", "🎵 無料 MP3 楽譜・歌詞作成", "調号(♯/♭)自動判定・ト音記号・4/4拍子・A4複数ページPDF出力。", "ボーカル言語:", "音声ファイル (MP3/WAV)", "楽譜を生成", "解析中...", "メロディ未検出", "完了！調性: {key}（{n}音符）", "歌詞（編集可能）:", "プレビュー", "⬇️ PNG保存", "📄 PDF保存", "曲名:", "Transcribed Sheet Music", "☕ コーヒーをおごる"),
    "ko": ("한국어 (대한민국)", "ko-KR", "🎵 무료 MP3 전문 악보 변환", "조표(♯/♭) 자동 인식, 높은음자리표, 마디선 및 A4 다중 페이지 PDF.", "보컬 언어:", "오디오 업로드 (MP3/WAV)", "악보 생성", "분석 중...", "멜로디 미감지", "완료! 조성: {key} ({n}음표)", "전체 가사 (수정 가능):", "미리보기", "⬇️ PNG 다운로드", "📄 PDF 다운로드", "곡 제목:", "Transcribed Sheet Music", "☕ 커피 후원하기"),
    "zh": ("中文 (简体/繁體)", "zh-CN", "🎵 免费 MP3 专业五线谱与歌词", "自动识别调号(♯/♭)、标准高音谱号、小节线及A4分页PDF导出。", "人声语言:", "上传音频 (MP3/WAV)", "生成专业乐谱", "正在分析...", "未检测到旋律", "完成！调性: {key}（{n} 音符）", "完整歌词（可编辑）:", "预览", "⬇️ 下载 PNG", "📄 下载 PDF", "歌曲名称:", "Transcribed Sheet Music", "☕ 请作者喝杯咖啡"),
    "es": ("Español", "es-ES", "🎵 MP3 a Partitura Profesional", "Detecta armadura (♯/♭), Clave de Sol, compases y PDF A4.", "Idioma vocal:", "Subir audio (MP3/WAV)", "Generar Partitura", "Analizando...", "Sin melodía clara", "¡Listo! Tonalidad: {key} ({n} notas)", "Letra (Editable):", "Vista previa", "⬇️ Descargar PNG", "📄 Descargar PDF", "Título:", "Transcribed Sheet Music", "☕ Invítame un café"),
    "fr": ("Français", "fr-FR", "🎵 MP3 en Partition Professionnelle", "Détecte l'armure (♯/♭), Clé de Sol, mesures et PDF A4.", "Langue vocale:", "Importer audio (MP3/WAV)", "Générer la Partition", "Analyse en cours...", "Aucune mélodie", "Terminé ! Tonalité : {key} ({n} notes)", "Paroles (Modifiables):", "Aperçu", "⬇️ Télécharger PNG", "📄 Télécharger PDF", "Titre:", "Transcribed Sheet Music", "☕ Offrez-moi un café")
}

try:
    hdr = st.context.headers.get("Accept-Language", "en").split(",")[0].split("-")[0].lower()
    def_lang = hdr if hdr in LANGS else "en"
except Exception:
    def_lang = "en"

keys = list(LANGS.keys())
lang = st.selectbox("🌐 Language:", keys, index=keys.index(def_lang), format_func=lambda k: LANGS[k][0])
t = LANGS[lang]
st.title(t[2]); st.write(t[3])

c1, c2 = st.columns(2)
song_title = c1.text_input(t[14], placeholder="My Song")
v_lang = c2.selectbox(t[4], keys, index=keys.index(lang), format_func=lambda k: LANGS[k][0])
uploaded = st.file_uploader(t[5], type=("mp3", "wav"))

# Vị trí chuẩn nhạc lý trên khuông khóa Sol (Dòng 1=2, Dòng 2=4, Dòng 3=6, Dòng 4=8, Dòng 5=10)
KEY_SIGS = {
    "C / Am": ("none", (), ()),
    "G / Em (1♯: F♯)": ("sharp", (10,), (5,)),
    "D / Bm (2♯: F♯, C♯)": ("sharp", (10, 7), (5, 0)),
    "A / F♯m (3♯: F♯, C♯, G♯)": ("sharp", (10, 7, 11), (5, 0, 7)),
    "F / Dm (1♭: B♭)": ("flat", (6,), (10,)),
    "B♭ / Gm (2♭: B♭, E♭)": ("flat", (6, 9), (10, 3)),
    "E♭ / Cm (3♭: B♭, E♭, A♭)": ("flat", (6, 9, 5), (10, 3, 8))
}

def detect_key(notes):
    pcs = tuple(m % 12 for m in notes)
    fs, cs, gs, bb, eb = pcs.count(6), pcs.count(1), pcs.count(8), pcs.count(10), pcs.count(3)
    if bb > fs and bb >= 2: return "B♭ / Gm (2♭: B♭, E♭)" if eb >= 2 else "F / Dm (1♭: B♭)"
    if fs >= 2: return ("A / F♯m (3♯: F♯, C♯, G♯)" if gs >= 2 else "D / Bm (2♯: F♯, C♯)") if cs >= 2 else "G / Em (1♯: F♯)"
    return "C / Am"

def note_info(m, flat):
    octv, pc = (m // 12) - 1, m % 12
    ns = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B") if flat else ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    st_p = (0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6, 6) if flat else (0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6)
    ac = ("", "♭", "", "♭", "", "", "♭", "", "♭", "", "♭", "") if flat else ("", "♯", "", "♯", "", "", "♯", "", "♯", "", "♯", "")
    return (octv - 4) * 7 + st_p[pc], ac[pc], f"{ns[pc]}{octv}"

def draw_treble_clef(ax, x0, by):
    # Vẽ Khóa Sol chuẩn hình dáng vòng xoáy quanh dòng 2 (G4 = by + 4)
    theta = np.linspace(-0.5 * np.pi, 2.5 * np.pi, 100)
    r = 0.35 * (theta + 0.5 * np.pi) / (3.0 * np.pi)
    ax.plot(x0 + r * np.cos(theta), by + 4.0 + r * 3.2 * np.sin(theta), color="black", lw=1.5)
    # Vòng đỉnh khóa Sol và trục dọc
    top_t = np.linspace(0, np.pi, 40)
    ax.plot(x0 + 0.12 * np.sin(top_t), by + 9.5 + 2.2 * np.sin(top_t), color="black", lw=1.4)
    ax.plot((x0, x0 - 0.08), (by + 11.5, by - 1.8), color="black", lw=1.5)
    ax.scatter((x0 - 0.22,), (by - 1.8,), color="black", s=28)

def build_pages(notes, words, title, key_name):
    per_line = 16
    lines_per_page = 7
    total_lines = max(1, (len(notes) + per_line - 1) // per_line)
    num_pages = max(1, (total_lines + lines_per_page - 1) // lines_per_page)
    stype, spos, spcs = KEY_SIGS[key_name]
    flat, soff = (stype == "flat"), len(spos) * 0.42

    pdf_buf = io.BytesIO()
    first_png = io.BytesIO()

    with PdfPages(pdf_buf) as pdf:
        for p_idx in range(num_pages):
            start_line = p_idx * lines_per_page
            end_line = min(total_lines, start_line + lines_per_page)
            page_lines = end_line - start_line

            fig, ax = plt.subplots(figsize=(11.69, 16.53), dpi=150)  # Khổ giấy A4 chuẩn
            ax.set_xlim(0, per_line + 3.2)
            ax.set_ylim(-lines_per_page * 16 - 4, 12)
            ax.axis("off")

            if p_idx == 0:
                ax.text((per_line + 3.2) / 2, 8.5, title, fontsize=18, fontweight="bold", ha="center")
                ax.text(per_line + 2.6, 5.2, f"Key: {key_name}", fontsize=10, style="italic", ha="right")
            else:
                ax.text(per_line + 2.6, 8.5, f"{title} - Page {p_idx + 1}", fontsize=10, color="#555555", ha="right")

            for local_l in range(page_lines):
                l = start_line + local_l
                by = -local_l * 16 - 2
                ex = per_line + 2.6
                for sl in range(2, 11, 2):
                    ax.plot((0.5, ex), (by + sl, by + sl), color="black", lw=1)
                ax.plot((0.5, 0.5), (by + 2, by + 10), color="black", lw=1.3)
                ax.plot((ex, ex), (by + 2, by + 10), color="black", lw=2.0 if l == total_lines - 1 else 1.2)
                draw_treble_clef(ax, 0.95, by)

                for idx_s, sp in enumerate(spos):
                    ax.text(1.5 + idx_s * 0.38, by + sp, "♯" if stype == "sharp" else "♭", fontsize=13, fontweight="bold", va="center", ha="center")
                if l == 0:
                    ax.text(1.75 + soff, by + 8, "4", fontsize=12, fontweight="bold", va="center", ha="center")
                    ax.text(1.75 + soff, by + 4, "4", fontsize=12, fontweight="bold", va="center", ha="center")

                s_idx = l * per_line
                for i, m in enumerate(notes[s_idx : s_idx + per_line]):
                    idx = s_idx + i
                    x = 2.5 + soff + i * 0.91
                    dm = m + 12 if m < 58 else m
                    pos, acc, _ = note_info(dm, flat)
                    _, _, r_lbl = note_info(m, flat)
                    y = by + pos
                    if pos <= 0:
                        for lg in range(0, pos - 1, -2): ax.plot((x - 0.3, x + 0.3), (by + lg, by + lg), color="black", lw=1)
                    elif pos >= 12:
                        for lg in range(12, pos + 1, 2): ax.plot((x - 0.3, x + 0.3), (by + lg, by + lg), color="black", lw=1)
                    if acc and (dm % 12) not in spcs:
                        ax.text(x - 0.36, y, acc, fontsize=11, va="center", ha="center")
                    ax.scatter((x,), (y,), color="black", s=85, zorder=3)
                    sd = 1 if pos < 6 else -1
                    ax.plot((x + 0.13 * sd, x + 0.13 * sd), (y, y + 3.0 * sd), color="black", lw=1.2)
                    if (i + 1) % 4 == 0 and (i + 1) < per_line:
                        ax.plot((x + 0.45, x + 0.45), (by + 2, by + 10), color="black", lw=1)
                    ax.text(x, by - 3.4, r_lbl, fontsize=8, fontweight="bold", ha="center")
                    if idx < len(words) and words[idx]:
                        ax.text(x, by - 5.6, words[idx], fontsize=8.5, color="#0055aa", ha="center")

            plt.tight_layout()
            if p_idx == 0:
                plt.savefig(first_png, format="png", bbox_inches="tight", facecolor="white")
            pdf.savefig(fig, bbox_inches="tight", facecolor="white")
            plt.close(fig)

    first_png.seek(0)
    pdf_buf.seek(0)
    return first_png, pdf_buf

if uploaded and st.button(t[6]):
    with st.spinner(t[7]):
        with tempfile.TemporaryDirectory() as tmp:
            try:
                p = os.path.join(tmp, uploaded.name)

