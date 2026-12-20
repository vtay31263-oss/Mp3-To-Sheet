import io, os, tempfile, urllib.parse
import numpy as np
import librosa, soundfile as sf
import matplotlib.pyplot as plt
import speech_recognition as sr
import streamlit as st

st.set_page_config(page_title="MP3 to Sheet Music & Lyrics", page_icon="🎵", layout="centered")

DONATE_URL = "https://paypal.com?" + urllib.parse.urlencode({
    "business": "skyboysock@gmail.com",
    "item_name": "Buy me a coffee - Free Sheet Music Tool",
    "currency_code": "USD"
})

LANGS = {
    "en": ("English (Global)", "en-US", "🎵 Free MP3 to Sheet Music & Lyrics", "Upload MP3/WAV. AI transcribes melody (C, D, E, F, G, A, B), lyrics, and exports PNG & PDF.", "Vocal Language:", "Upload Audio (MP3/WAV)", "Generate Sheet Music", "Analyzing melody & vocals...", "No clear melody detected. Try solo instrument/vocals.", "Detected {n} notes!", "Lyrics (Editable):", "No vocals detected.", "Preview", "⬇️ Download PNG", "📄 Download PDF", "Song Title (Optional):", "Transcribed Sheet Music", "☕ Buy me a coffee via PayPal", "Support this free tool to keep the server running!"),
    "vi": ("Tiếng Việt (Việt Nam)", "vi-VN", "🎵 Chuyển MP3 sang Sheet Nhạc & Lời Bài Hát", "Tải lên MP3/WAV. AI phân tích giai điệu (C, D, E, F, G, A, B), chép lời và xuất PNG & PDF.", "Ngôn ngữ giọng hát:", "Chọn file nhạc (MP3/WAV)", "Tạo Sheet Nhạc & Lời", "Đang phân tích nốt nhạc & lời...", "Không nhận diện được giai điệu rõ. Hãy thử bản độc tấu.", "Đã nhận diện {n} nốt!", "Lời bài hát (Có thể sửa):", "Không có lời hát.", "Xem trước", "⬇️ Tải Ảnh (PNG)", "📄 Tải PDF", "Tên bài hát (Tùy chọn):", "Bản Nhạc Ký Âm", "☕ Mời tác giả ly cà phê qua PayPal", "Ủng hộ tác giả duy trì trang web miễn phí này nhé!"),
    "ja": ("日本語 (日本)", "ja-JP", "🎵 無料 MP3 楽譜・歌詞作成", "MP3/WAVから国際音名(C,D,E,F,G,A,B)の楽譜と歌詞を自動作成しPNG/PDF出力。", "ボーカル言語:", "音声ファイル (MP3/WAV)", "楽譜と歌詞を生成", "解析中...", "メロディを検出できませんでした。", "{n} 個の音符を検出！", "歌詞（編集可能）:", "歌詞なし", "プレビュー", "⬇️ PNG保存", "📄 PDF保存", "曲名（任意）:", "Transcribed Sheet Music", "☕ PayPalでコーヒーをおごる", "無料ツールの運営をご支援ください！"),
    "ko": ("한국어 (대한민국)", "ko-KR", "🎵 무료 MP3 악보 및 가사 변환", "MP3/WAV를 국제 음계(C,D,E,F,G,A,B) 악보와 가사로 변환하여 PNG/PDF 제공.", "보컬 언어:", "오디오 업로드 (MP3/WAV)", "악보 및 가사 생성", "분석 중...", "멜로디를 감지하지 못했습니다.", "{n}개 음표 감지!", "가사 (수정 가능):", "가사 없음", "미리보기", "⬇️ PNG 다운로드", "📄 PDF 다운로드", "곡 제목 (선택):", "Transcribed Sheet Music", "☕ PayPal로 커피 후원하기", "무료 서비스 유지를 위해 후원해 주세요!"),
    "zh": ("中文 (简体/繁體)", "zh-CN", "🎵 免费 MP3 转五线谱与歌词", "上传MP3/WAV，AI自动生成国际音名(C,D,E,F,G,A,B)乐谱与歌词，支持PNG/PDF。", "人声语言:", "上传音频 (MP3/WAV)", "生成五线谱与歌词", "正在分析...", "未检测到清晰旋律。", "共识别 {n} 个音符！", "歌词（可编辑）:", "纯音乐无歌词", "预览", "⬇️ 下载 PNG", "📄 下载 PDF", "歌曲名称（选填）:", "Transcribed Sheet Music", "☕ 通过 PayPal 请作者喝咖啡", "欢迎请作者喝杯咖啡以维持服务器运行！"),
    "es": ("Español", "es-ES", "🎵 MP3 a Partitura y Letra Gratis", "Sube MP3/WAV. La IA crea partituras (C,D,E,F,G,A,B) y letra en PNG y PDF.", "Idioma vocal:", "Subir audio (MP3/WAV)", "Generar Partitura", "Analizando...", "No se detectó melodía clara.", "¡{n} notas detectadas!", "Letra (Editable):", "Sin voz detectada.", "Vista previa", "⬇️ Descargar PNG", "📄 Descargar PDF", "Título (Opcional):", "Transcribed Sheet Music", "☕ Invítame un café vía PayPal", "¡Apoya esta herramienta gratuita!"),
    "fr": ("Français", "fr-FR", "🎵 MP3 en Partition et Paroles", "Importez MP3/WAV. L'IA crée partitions (C,D,E,F,G,A,B) et paroles en PNG/PDF.", "Langue vocale:", "Importer audio (MP3/WAV)", "Générer la Partition", "Analyse en cours...", "Aucune mélodie détectée.", "{n} notes détectées !", "Paroles (Modifiables):", "Aucune voix détectée.", "Aperçu", "⬇️ Télécharger PNG", "📄 Télécharger PDF", "Titre (Optionnel):", "Transcribed Sheet Music", "☕ Offrez-moi un café via PayPal", "Soutenez cet outil gratuit !")
}

try:
    hdr = st.context.headers.get("Accept-Language", "en").split(",")[0].split("-")[0].lower()
    default_lang = hdr if hdr in LANGS else "en"
except Exception:
    default_lang = "en"

keys = list(LANGS.keys())
lang = st.selectbox("🌐 Language:", keys, index=keys.index(default_lang), format_func=lambda k: LANGS[k][0])
t = LANGS[lang]

st.title(t[2])
st.write(t[3])

c1, c2 = st.columns(2)
song_title = c1.text_input(t[15], placeholder="My Song")
v_lang = c2.selectbox(t[4], keys, index=keys.index(lang), format_func=lambda k: LANGS[k][0])
uploaded = st.file_uploader(t[5], type=["mp3", "wav"])

def make_sheet(notes, lyrics, title):
    per_line = 16
    lines = max(1, (len(notes) + per_line - 1) // per_line)
    fig, ax = plt.subplots(figsize=(12, 3.2 * lines + (2.0 if lyrics else 0.5)), dpi=150)
    ax.set_xlim(0, per_line + 2)
    ax.set_ylim(-lines * 15 - (8 if lyrics else 0), 8)
    ax.axis("off")
    ax.text((per_line + 2) / 2, 5.5, title, fontsize=16, fontweight="bold", ha="center")
    step_map = [0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6]
    sharp_map = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0]
    for l in range(lines):
        by = -l * 15 - 2
        for sl in range(2, 11, 2):
            ax.plot([0.5, per_line + 1.5], [by + sl, by + sl], color="black", lw=1)
        ax.text(0.8, by + 5, "𝄞", fontsize=36, va="center", ha="center")
        for i, (m, name) in enumerate(notes[l * per_line : (l + 1) * per_line]):
            x = i + 2.2
            pos = ((m // 12) - 5) * 7 + step_map[m % 12]
            y = by + pos
            if pos <= 0:
                for lg in range(0, pos - 1, -2):
                    ax.plot([x - 0.35, x + 0.35], [by + lg, by + lg], color="black", lw=1)
            elif pos >= 12:
                for lg in range(12, pos + 1, 2):
                    ax.plot([x - 0.35, x + 0.35], [by + lg, by + lg], color="black", lw=1)
            if sharp_map[m % 12]:
                ax.text(x - 0.45, y, "♯", fontsize=12, va="center", ha="center")
            ax.scatter([x], [y], color="black", s=95, zorder=3)
            sdir = 1 if pos < 6 else -1
            sx = x + 0.14 * sdir
            ax.plot([sx, sx], [y, y + 3.2 * sdir], color="black", lw=1.3)
            ax.text(x, by - 3.8, name, fontsize=9, fontweight="bold", ha="center")
    if lyrics:
        ly = -lines * 15 - 2
        ax.text(0.5, ly, "Lyrics:", fontsize=11, fontweight="bold")
        wrapped = "\n".join([lyrics[i:i+85] for i in range(0, len(lyrics), 85)])
        ax.text(0.5, ly - 1.5, wrapped, fontsize=10, va="top")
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
                y, sr_rate = librosa.load(p, sr=22050, duration=45)
                f0, voiced, _ = librosa.pyin(y, fmin=librosa.note_to_hz("C3"), fmax=librosa.note_to_hz("C6"), sr=sr_rate)
                mids = librosa.hz_to_midi(f0)
                names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
                notes, cur, cnt = [], None, 0
                for i, v in enumerate(voiced):
                    m = int(round(mids[i])) if (v and not np.isnan(mids[i])) else None
                    if m == cur:
                        cnt += 1
                    else:
                        if cur is not None and cnt >= 4:
                            notes.append((cur, f"{names[cur % 12]}{(cur // 12) - 1}"))
                        cur, cnt = m, 1
                notes = notes[:80]
                if not notes:
                    st.warning(t[8])
                else:
                    lyr = ""
                    try:
                        y16, _ = librosa.load(p, sr=16000, duration=45)
                        wp = p + ".wav"
                        sf.write(wp, y16, 16000)
                        rec = sr.Recognizer()
                        with sr.AudioFile(wp) as src:
                            lyr = rec.recognize_google(rec.record(src), language=LANGS[v_lang][1])
                    except Exception:
                        pass
                    st.success(t[9].format(n=len(notes)))
                    ed_lyr = st.text_area(t[10], value=lyr if lyr else t[11], height=90)
                    f_lyr = "" if ed_lyr == t[11] else ed_lyr
                    f_title = song_title.strip() if song_title.strip() else t[16]
                    png_b, pdf_b = make_sheet(notes, f_lyr, f_title)
                    st.image(png_b, caption=t[12], use_container_width=True)
                    b1, b2 = st.columns(2)
                    b1.download_button(t[13], png_b.getvalue(), "sheet_music.png", "image/png")
                    b2.download_button(t[14], pdf_b.getvalue(), "sheet_music.pdf", "application/pdf")
            except Exception as e:
                st.error(f"Error: {e}")

st.divider()
st.caption(t[18])
st.link_button(t[17], DONATE_URL, use_container_width=True)
