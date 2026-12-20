import gc, io, os, tempfile
import numpy as np
import librosa, soundfile as sf
import matplotlib.pyplot as plt
import speech_recognition as sr
import streamlit as st

st.set_page_config(page_title="MP3 to Pro Sheet Music & Lyrics", page_icon="🎵", layout="centered")
DONATE_URL = "https://paypal.com"

LANGS = {
    "en": ("English (Global)", "en-US", "🎵 Pro MP3 to Sheet Music & Lyrics", "Auto-detects Key Signature (Sharps ♯ / Flats ♭ like F♯, B♭), draws Treble Clef, 4/4 barlines, international notes, and aligned lyrics.", "Vocal Language:", "Upload Audio (MP3/WAV)", "Generate Pro Sheet Music", "Analyzing key signature, melody & lyrics...", "No clear melody detected.", "Done! Detected Key: {key} ({n} notes).", "Full Lyrics (Editable):", "Preview", "⬇️ Download PNG", "📄 Download PDF", "Song Title:", "Transcribed Sheet Music", "☕ Buy me a coffee"),
    "vi": ("Tiếng Việt (Việt Nam)", "vi-VN", "🎵 Chuyển MP3 sang Sheet Nhạc Chuẩn Nhạc Lý", "Tự động nhận diện giọng (Hóa biểu Fa thăng ♯, Si giáng ♭ đầu khuông), chia vạch nhịp 4/4, ký hiệu nốt quốc tế và khớp lời dưới từng nốt.", "Ngôn ngữ giọng hát:", "Chọn file nhạc (MP3/WAV)", "Tạo Sheet Nhạc Chuẩn Nhạc Lý", "Đang phân tích giọng, nốt nhạc & chép lời...", "Không nhận diện được giai điệu rõ.", "Hoàn tất! Giọng nhận diện: {key} ({n} nốt).", "Lời bài hát toàn bài (Có thể sửa):", "Xem trước", "⬇️ Tải Ảnh (PNG)", "📄 Tải PDF", "Tên bài hát:", "Bản Nhạc Ký Âm", "☕ Mời tác giả ly cà phê"),
    "ja": ("日本語 (日本)", "ja-JP", "🎵 無料 MP3 楽譜・歌詞作成（調号・小節線対応）", "調号（シャープ♯・フラット♭）を自動判定し、ト音記号・4/4拍子・歌詞付き楽譜を作成。", "ボーカル言語:", "音声ファイル (MP3/WAV)", "楽譜を生成", "解析中...", "メロディを検出できませんでした。", "完了！調性: {key}（{n}音符）", "歌詞（編集可能）:", "プレビュー", "⬇️ PNG保存", "📄 PDF保存", "曲名:", "Transcribed Sheet Music", "☕ コーヒーをおごる"),
    "ko": ("한국어 (대한민국)", "ko-KR", "🎵 무료 MP3 전문 악보 및 가사 변환", "조표(샵♯, 플랫♭) 자동 인식, 높은음자리표, 마디선 및 음표 아래 가사 정렬.", "보컬 언어:", "오디오 업로드 (MP3/WAV)", "악보 생성", "분석 중...", "멜로디를 감지하지 못했습니다.", "완료! 조성: {key} ({n}음표)", "전체 가사 (수정 가능):", "미리보기", "⬇️ PNG 다운로드", "📄 PDF 다운로드", "곡 제목:", "Transcribed Sheet Music", "☕ 커피 한 잔 후원하기"),
    "zh": ("中文 (简体/繁體)", "zh-CN", "🎵 免费 MP3 专业五线谱与歌词", "自动识别调号（升号♯/降号♭）、高音谱号、小节线及歌词对齐导出PNG/PDF。", "人声语言:", "上传音频 (MP3/WAV)", "生成专业乐谱", "正在分析调性与旋律...", "未检测到清晰旋律。", "完成！识别调性: {key}（共 {n} 音符）", "完整歌词（可编辑）:", "预览", "⬇️ 下载 PNG", "📄 下载 PDF", "歌曲名称:", "Transcribed Sheet Music", "☕ 请作者喝杯咖啡"),
    "es": ("Español", "es-ES", "🎵 MP3 a Partitura Profesional y Letra", "Detecta armadura (♯/♭), Clave de Sol, compases y letra alineada.", "Idioma vocal:", "Subir audio (MP3/WAV)", "Generar Partitura", "Analizando...", "No se detectó melodía.", "¡Listo! Tonalidad: {key} ({n} notas)", "Letra (Editable):", "Vista previa", "⬇️ Descargar PNG", "📄 Descargar PDF", "Título:", "Transcribed Sheet Music", "☕ Invítame un café"),
    "fr": ("Français", "fr-FR", "🎵 MP3 en Partition Professionnelle", "Détecte l'armure (♯/♭), Clé de Sol, mesures et paroles alignées.", "Langue vocale:", "Importer audio (MP3/WAV)", "Générer la Partition", "Analyse en cours...", "Aucune mélodie détectée.", "Terminé ! Tonalité : {key} ({n} notes)", "Paroles (Modifiables):", "Aperçu", "⬇️ Télécharger PNG", "📄 Télécharger PDF", "Titre:", "Transcribed Sheet Music", "☕ Offrez-moi un café")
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
uploaded = st.file_uploader(t[5], type=["mp3", "wav"])

# Bảng hóa biểu chuẩn nhạc lý: (Tên giọng, Loại dấu, Vị trí dòng/khe trên khóa Sol, Danh sách bậc thăng/giáng)
KEY_SIGS = {
    "C / Am": ("none", [], []),
    "G / Em (1♯: F♯)": ("sharp", [10], [5]),
    "D / Bm (2♯: F♯, C♯)": ("sharp", [10, 7], [5, 0]),
    "A / F♯m (3♯: F♯, C♯, G♯)": ("sharp", [10, 7, 11], [5, 0, 7]),
    "F / Dm (1♭: B♭)": ("flat", [6], [10]),
    "B♭ / Gm (2♭: B♭, E♭)": ("flat", [6, 9], [10, 3]),
    "E♭ / Cm (3♭: B♭, E♭, A♭)": ("flat", [6, 9, 5], [10, 3, 8])
}

def detect_key_signature(notes):
    if not notes:
        return "C / Am"
    pcs = [m % 12 for m in notes]
    # Đếm tần suất xuất hiện các nốt hóa (F#=6, C#=1, G#=8, Bb=10, Eb=3, Ab=8)
    f_sharp = pcs.count(6)
    c_sharp = pcs.count(1)
    g_sharp = pcs.count(8)
    b_flat = pcs.count(10)
    e_flat = pcs.count(3)
    if b_flat > f_sharp and b_flat >= 2:
        if e_flat >= 2:
            return "B♭ / Gm (2♭: B♭, E♭)"
        return "F / Dm (1♭: B♭)"
    elif f_sharp >= 2:
        if c_sharp >= 2:
            if g_sharp >= 2:
                return "A / F♯m (3♯: F♯, C♯, G♯)"
            return "D / Bm (2♯: F♯, C♯)"
        return "G / Em (1♯: F♯)"
    return "C / Am"

def get_note_visual(midi_num, use_flats):
    octave = (midi_num // 12) - 1
    pc = midi_num % 12
    if use_flats:
        names = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
        steps = [0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6, 6]
        acc = ["", "♭", "", "♭", "", "", "♭", "", "♭", "", "♭", ""]
    else:
        names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        steps = [0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6]
        acc = ["", "♯", "", "♯", "", "", "♯", "", "♯", "", "♯", ""]
    pos = (octave - 4) * 7 + steps[pc]
    return pos, acc[pc], f"{names[pc]}{octave}"

def draw_clef(ax, x0, by):
    tv = np.linspace(0, 2.3 * np.pi, 80)
    r = 0.28 * (1 - tv / (3.2 * np.pi))
    ax.plot(x0 + r * np.sin(tv), by + 4.0 + r * 3.8 * np.cos(tv), color="black", lw=1.6)
    ax.plot([x0, x0], [by - 1.5, by + 11.5], color="black", lw=1.5)
    ax.scatter([x0 - 0.15], [by - 1.5], color="black", s=25)

def build_sheet(notes, words_list, title, key_name):
    per_line = 16
    lines = max(1, (len(notes) + per_line - 1) // per_line)
    sig_type, sig_positions, sig_pcs = KEY_SIGS[key_name]
    use_flats = (sig_type == "flat")
    sig_offset = len(sig_positions) * 0.45

    fig, ax = plt.subplots(figsize=(12, 3.0 * lines + 0.8), dpi=150)
    ax.set_xlim(0, per_line + 3.2)
    ax.set_ylim(-lines * 16, 8)
    ax.axis("off")
    ax.text((per_line + 3.2) / 2, 5.5, title, fontsize=16, fontweight="bold", ha="center")
    ax.text(per_line + 2.6, 3.8, f"Key: {key_name}", fontsize=9.5, style="italic", ha="right")

    for l in range(lines):
        by = -l * 16 - 2
        end_x = per_line + 2.6
        for sl in range(2, 11, 2):
            ax.plot([0.5, end_x], [by + sl, by + sl], color="black", lw=1)
        # Vạch nhịp đầu và cuối dòng
        ax.plot([0.5, 0.5], [by + 2, by + 10], color="black", lw=1.3)
        ax.plot([end_x, end_x], [by + 2, by + 10], color="black", lw=1.8 if l == lines - 1 else 1.2)
        draw_clef(ax, 0.9, by)

        # Vẽ hóa biểu (Fa thăng # hoặc Si giáng b) ngay sau khóa Sol
        for idx_s, s_pos in enumerate(sig_positions):
            sym = "♯" if sig_type == "sharp" else "♭"
            ax.text(1.45 + idx_s * 0.4, by + s_pos, sym, fontsize=13, fontweight="bold", va="center", ha="center")

        # Vẽ số chỉ nhịp 4/4 ở dòng đầu tiên
        if l == 0:
            ax.text(1.65 + sig_offset, by + 8, "4", fontsize=12, fontweight="bold", va="center", ha="center")
            ax.text(1.65 + sig_offset, by + 4, "4", fontsize=12, fontweight="bold", va="center", ha="center")

        s_idx = l * per_line
        start_note_x = 2.4 + sig_offset
        for i, m in enumerate(notes[s_idx : s_idx + per_line]):
            idx = s_idx + i
            x = start_note_x + i * 0.92
            dm = m + 12 if m < 58 else m
            pos, acc_sym, note_label = get_note_visual(dm, use_flats)
            _, _, real_label = get_note_visual(m, use_flats)
            y = by + pos

            if pos <= 0:
                for lg in range(0, pos - 1, -2):
                    ax.plot([x - 0.3, x + 0.3], [by + lg, by + lg], color="black", lw=1)
            elif pos >= 12:
                for lg in range(12, pos + 1, 2):
                    ax.plot([x - 0.3, x + 0.3], [by + lg, by + lg], color="black", lw=1)

            # Chỉ vẽ dấu hóa bất thường nếu nốt đó không nằm sẵn trong hóa biểu đầu khuông
            if acc_sym and (dm % 12) not in sig_pcs:
                ax.text(x - 0.38, y, acc_sym, fontsize=11, va="center", ha="center")

            ax.scatter([x], [y], color="black", s=80, zorder=3)
            sd = 1 if pos < 6 else -1
            sx = x + 0.13 * sd
            ax.plot([sx, sx], [y, y + 3.0 * sd], color="black", lw=1.2)

            # Vạch chia ô nhịp mỗi 4 nốt (nhịp 4/4)
            if (i + 1) % 4 == 0 and (i + 1) < per_line:
                bar_x = x + 0.46
                ax.plot([bar_x, bar_x], [by + 2, by + 10], color="black", lw=1)

            ax.text(x, by - 3.4, real_label, fontsize=8, fontweight="bold", color="#111111", ha="center")
            if idx < len(words_list) and words_list[idx]:
                ax.text(x, by - 5.6, words_list[idx], fontsize=8.5, color="#0055aa", ha="center")

    plt.tight_layout()
    png, pdf = io.BytesIO(), io.BytesIO()
    plt.savefig(png, format="png", bbox_inches="tight", facecolor="white")
    plt.savefig(pdf, format="pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    png.seek(0); pdf.seek(0)
    return png, pdf

if uploaded and st.button(t[6]):
    with st.spinner(t[7]):
        with tempfile.TemporaryDirectory() as tmp:
            try:
                p = os.path.join(tmp, uploaded.name)
                with open(p, "wb") as f:
                    f.write(uploaded.getbuffer())
                total_dur = librosa.get_duration(path=p)
                chunk_sec = 30.0
