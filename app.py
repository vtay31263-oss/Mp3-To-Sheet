import io
import os
import tempfile
import numpy as np
import librosa
import soundfile as sf
import matplotlib.pyplot as plt
import speech_recognition as sr
import streamlit as st

st.set_page_config(page_title="MP3 to Sheet Music & Lyrics", page_icon="🎵", layout="centered")

TRANSLATIONS = {
    "en": {
        "name": "English (Global)",
        "speech_code": "en-US",
        "title": "🎵 Free MP3 to Sheet Music & Lyrics",
        "desc": "Upload an MP3 or WAV audio file. AI will transcribe the melody into standard notation (C, D, E, F, G, A, B), extract lyrics, and export PNG & PDF.",
        "vocal_lang": "Vocal Language (for Lyrics AI):",
        "upload": "Upload your audio file (MP3 or WAV)",
        "btn_generate": "Generate Sheet Music & Lyrics",
        "spinner": "Analyzing melody notes and transcribing vocals...",
        "warn_no_notes": "Could not detect clear melody notes. Please try a solo instrument or clear vocal track.",
        "success": "Success! Detected {count} musical notes.",
        "lyrics_label": "Extracted Lyrics (Editable before downloading):",
        "no_vocals": "No clear vocals detected (Instrumental track).",
        "preview": "Sheet Music Preview",
        "dl_png": "⬇️ Download Image (PNG)",
        "dl_pdf": "📄 Download Document (PDF)",
        "song_title": "Song Title (Optional):",
        "default_sheet_title": "Transcribed Sheet Music"
    },
    "vi": {
        "name": "Tiếng Việt (Việt Nam)",
        "speech_code": "vi-VN",
        "title": "🎵 Chuyển MP3 sang Sheet Nhạc & Lời Bài Hát",
        "desc": "Tải lên file MP3 hoặc WAV. AI sẽ tự động phân tích giai điệu sang ký hiệu nốt chuẩn quốc tế (C, D, E, F, G, A, B), chép lời và xuất file PNG & PDF.",
        "vocal_lang": "Ngôn ngữ giọng hát (để AI chép lời):",
        "upload": "Chọn file âm thanh của bạn (MP3 hoặc WAV)",
        "btn_generate": "Tạo Sheet Nhạc & Lời Bài Hát",
        "spinner": "Đang phân tích cao độ nốt nhạc và chép lời bài hát...",
        "warn_no_notes": "Không nhận diện được giai điệu rõ ràng. Hãy thử bản thu 1 nhạc cụ hoặc giọng hát rõ hơn.",
        "success": "Thành công! Đã nhận diện được {count} nốt nhạc.",
        "lyrics_label": "Lời bài hát trích xuất (Có thể sửa lại trước khi tải):",
        "no_vocals": "Không phát hiện giọng hát rõ ràng (Bản nhạc không lời).",
        "preview": "Xem trước Sheet Nhạc",
        "dl_png": "⬇️ Tải về Ảnh (PNG)",
        "dl_pdf": "📄 Tải về Tài Liệu (PDF)",
        "song_title": "Tên bài hát (Tùy chọn):",
        "default_sheet_title": "Bản Nhạc Ký Âm"
    },
    "ja": {
        "name": "日本語 (日本)",
        "speech_code": "ja-JP",
        "title": "🎵 無料 MP3 楽譜・歌詞自動作成",
        "desc": "MP3またはWAVファイルをアップロードすると、AIがメロディを国際標準音名（C, D, E, F, G, A, B）で楽譜化し、歌詞を抽出してPNGとPDFを作成します。",
        "vocal_lang": "ボーカル言語（歌詞認識用）:",
        "upload": "音声ファイルをアップロード (MP3 / WAV)",
        "btn_generate": "楽譜と歌詞を生成する",
        "spinner": "メロディと歌詞を解析しています...",
        "warn_no_notes": "明確なメロディを検出できませんでした。ソロ楽器やクリアなボーカル音源をお試しください。",
        "success": "完了！ {count} 個の音符を検出しました。",
        "lyrics_label": "抽出された歌詞（ダウンロード前に編集可能）:",
        "no_vocals": "明確なボーカルが検出されませんでした（インストゥルメンタル）。",
        "preview": "楽譜プレビュー",
        "dl_png": "⬇️ 画像をダウンロード (PNG)",
        "dl_pdf": "📄 PDFをダウンロード (PDF)",
        "song_title": "曲名（任意）:",
        "default_sheet_title": "Transcribed Sheet Music"
    },
    "ko": {
        "name": "한국어 (대한민국)",
        "speech_code": "ko-KR",
        "title": "🎵 무료 MP3 악보 및 가사 자동 변환",
        "desc": "MP3 또는 WAV 파일을 업로드하면 AI가 멜로디를 국제 표준 음계(C, D, E, F, G, A, B) 악보로 변환하고 가사를 추출하여 PNG 및 PDF로 제공합니다.",
        "vocal_lang": "보컬 언어 (가사 인식용):",
        "upload": "오디오 파일 업로드 (MP3 또는 WAV)",
        "btn_generate": "악보 및 가사 생성하기",
        "spinner": "멜로디 음정과 가사를 분석하는 중입니다...",
        "warn_no_notes": "뚜렷한 멜로디를 감지하지 못했습니다. 솔로 악기나 선명한 보컬 파일을 사용해 보세요.",
        "success": "성공! {count}개의 음표를 감지했습니다.",
        "lyrics_label": "추출된 가사 (다운로드 전 수정 가능):",
        "no_vocals": "선명한 보컬이 감지되지 않았습니다 (연주곡).",
        "preview": "악보 미리보기",
        "dl_png": "⬇️ 이미지 다운로드 (PNG)",
        "dl_pdf": "📄 문서 다운로드 (PDF)",
        "song_title": "곡 제목 (선택 사항):",
        "default_sheet_title": "Transcribed Sheet Music"
    },
    "zh": {
        "name": "中文 (简体/繁體)",
        "speech_code": "zh-CN",
        "title": "🎵 免费 MP3 转五线谱与歌词",
        "desc": "上传 MP3 或 WAV 音频文件，AI 将自动识别旋律并生成国际标准音名（C, D, E, F, G, A, B）乐谱与歌词，支持导出 PNG 和 PDF。",
        "vocal_lang": "人声语言（用于歌词识别）：",
        "upload": "上传音频文件（MP3 或 WAV）",
        "btn_generate": "生成五线谱与歌词",
        "spinner": "正在分析旋律音高并识别歌词...",
        "warn_no_notes": "未能检测到清晰的旋律音符，请尝试上传独奏乐器或清晰人声。",
        "success": "转换成功！共识别到 {count} 个音符。",
        "lyrics_label": "提取的歌词（下载前可自由编辑）：",
        "no_vocals": "未检测到清晰人声（纯音乐）。",
        "preview": "五线谱预览",
        "dl_png": "⬇️ 下载图片 (PNG)",
        "dl_pdf": "📄 下载文档 (PDF)",
        "song_title": "歌曲名称（选填）：",
        "default_sheet_title": "Transcribed Sheet Music"
    },
    "es": {
        "name": "Español (España / Latinoamérica)",
        "speech_code": "es-ES",
        "title": "🎵 Convertir MP3 a Partitura y Letra Gratis",
        "desc": "Sube un archivo MP3 o WAV. La IA transcribirá la melodía en notación internacional (C, D, E, F, G, A, B), extraerá la letra y creará archivos PNG y PDF.",
        "vocal_lang": "Idioma vocal (para transcribir letra):",
        "upload": "Sube tu archivo de audio (MP3 o WAV)",
        "btn_generate": "Generar Partitura y Letra",
        "spinner": "Analizando notas musicales y transcribiendo voz...",
        "warn_no_notes": "No se detectaron notas claras. Prueba con un instrumento solista o voz clara.",
        "success": "¡Éxito! Se detectaron {count} notas musicales.",
        "lyrics_label": "Letra extraída (Editable antes de descargar):",
        "no_vocals": "No se detectó voz clara (Pista instrumental).",
        "preview": "Vista previa de la partitura",
        "dl_png": "⬇️ Descargar Imagen (PNG)",
        "dl_pdf": "📄 Descargar Documento (PDF)",
        "song_title": "Título de la canción (Opcional):",
        "default_sheet_title": "Transcribed Sheet Music"
    },
    "fr": {
        "name": "Français (France)",
        "speech_code": "fr-FR",
        "title": "🎵 Convertir MP3 en Partition et Paroles Gratuit",
        "desc": "Importez un fichier MP3 ou WAV. L'IA transcrit la mélodie en notation internationale (C, D, E, F, G, A, B), extrait les paroles et génère des fichiers PNG et PDF.",
        "vocal_lang": "Langue vocale (pour les paroles) :",
        "upload": "Importez votre fichier audio (MP3 ou WAV)",
        "btn_generate": "Générer la Partition et les Paroles",
        "spinner": "Analyse des notes et transcription des paroles en cours...",
        "warn_no_notes": "Aucune mélodie claire détectée. Essayez un instrument solo ou une voix claire.",
        "success": "Succès ! {count} notes musicales détectées.",
        "lyrics_label": "Paroles extraites (Modifiables avant téléchargement) :",
        "no_vocals": "Aucune voix claire détectée (Piste instrumentale).",
        "preview": "Aperçu de la partition",
        "dl_png": "⬇️ Télécharger l'image (PNG)",
        "dl_pdf": "📄 Télécharger le document (PDF)",
        "song_title": "Titre de la chanson (Optionnel) :",
        "default_sheet_title": "Transcribed Sheet Music"
    },
    "de": {
        "name": "Deutsch (Deutschland)",
        "speech_code": "de-DE",
        "title": "🎵 Kostenlos MP3 in Noten & Songtext umwandeln",
        "desc": "Laden Sie eine MP3- oder WAV-Datei hoch. Die KI transkribiert die Melodie in internationale Notation (C, D, E, F, G, A, B), erkennt den Text und erstellt PNG & PDF.",
        "vocal_lang": "Gesangssprache (für Texterkennung):",
        "upload": "Audiodatei hochladen (MP3 oder WAV)",
        "btn_generate": "Noten & Text generieren",
        "spinner": "Melodie und Gesang werden analysiert...",
        "warn_no_notes": "Keine klare Melodie erkannt. Bitte versuchen Sie ein Soloinstrument oder klaren Gesang.",
        "success": "Erfolg! {count} Musiknoten erkannt.",
        "lyrics_label": "Erkannter Songtext (Vor dem Download bearbeitbar):",
        "no_vocals": "Kein klarer Gesang erkannt (Instrumentalstück).",
        "preview": "Notenvorschau",
        "dl_png": "⬇️ Bild herunterladen (PNG)",
        "dl_pdf": "📄 Dokument herunterladen (PDF)",
        "song_title": "Songtitel (Optional):",
        "default_sheet_title": "Transcribed Sheet Music"
    }
}

def detect_user_language():
    try:
        accept_lang = st.context.headers.get("Accept-Language", "en")
        primary_lang = accept_lang.split(",")[0].split("-")[0].lower()
        if primary_lang in TRANSLATIONS:
            return primary_lang
    except Exception:
        pass
    return "en"

detected_lang = detect_user_language()
lang_keys = list(TRANSLATIONS.keys())

selected_lang = st.selectbox(
    "🌐 Language / Ngôn ngữ:",
    options=lang_keys,
    index=lang_keys.index(detected_lang),
    format_func=lambda k: TRANSLATIONS[k]["name"]
)

t = TRANSLATIONS[selected_lang]

st.title(t["title"])
st.write(t["desc"])

col_meta1, col_meta2 = st.columns(2)
with col_meta1:
    custom_title = st.text_input(t["song_title"], placeholder="My Song")
with col_meta2:
    vocal_lang_key = st.selectbox(
        t["vocal_lang"],
        options=lang_keys,
        index=lang_keys.index(selected_lang),
        format_func=lambda k: TRANSLATIONS[k]["name"]
    )

uploaded_file = st.file_uploader(t["upload"], type=["mp3", "wav"])

def midi_to_staff_pos(midi_num):
    note_in_octave = midi_num % 12
    octave = (midi_num // 12) - 1
    step_map = [0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6]
    sharp_map = [False, True, False, True, False, False, True, False, True, False, True, False]
    pos = (octave - 4) * 7 + step_map[note_in_octave]
    return pos, sharp_map[note_in_octave]
import io
import os
import tempfile
import urllib.parse
import numpy as np
import librosa
import soundfile as sf
import matplotlib.pyplot as plt
import speech_recognition as sr
import streamlit as st

st.set_page_config(page_title="MP3 to Sheet Music & Lyrics", page_icon="🎵", layout="centered")

# Tạo link nhận ủng hộ trực tiếp qua ví PayPal của bạn
PAYPAL_EMAIL = "skyboysock@gmail.com"
params = urllib.parse.urlencode({
    "cmd": "_donations",
    "business": PAYPAL_EMAIL,
    "item_name": "Buy me a coffee - Support Free Sheet Music Tool",
    "currency_code": "USD"
})
DONATE_URL = f"https://paypal.com?{params}"

TRANSLATIONS = {
    "en": {
        "name": "English (Global)",
        "speech_code": "en-US",
        "title": "🎵 Free MP3 to Sheet Music & Lyrics",
        "desc": "Upload an MP3 or WAV audio file. AI will transcribe the melody into standard notation (C, D, E, F, G, A, B), extract lyrics, and export PNG & PDF.",
        "vocal_lang": "Vocal Language (for Lyrics AI):",
        "upload": "Upload your audio file (MP3 or WAV)",
        "btn_generate": "Generate Sheet Music & Lyrics",
        "spinner": "Analyzing melody notes and transcribing vocals...",
        "warn_no_notes": "Could not detect clear melody notes. Please try a solo instrument or clear vocal track.",
        "success": "Success! Detected {count} musical notes.",
        "lyrics_label": "Extracted Lyrics (Editable before downloading):",
        "no_vocals": "No clear vocals detected (Instrumental track).",
        "preview": "Sheet Music Preview",
        "dl_png": "⬇️ Download Image (PNG)",
        "dl_pdf": "📄 Download Document (PDF)",
        "song_title": "Song Title (Optional):",
        "default_sheet_title": "Transcribed Sheet Music",
        "donate_btn": "☕ Buy me a coffee via PayPal (Support this free tool)",
        "donate_note": "If this free tool helped you, consider buying me a coffee via PayPal to keep the server running!"
    },
    "vi": {
        "name": "Tiếng Việt (Việt Nam)",
        "speech_code": "vi-VN",
        "title": "🎵 Chuyển MP3 sang Sheet Nhạc & Lời Bài Hát",
        "desc": "Tải lên file MP3 hoặc WAV. AI sẽ tự động phân tích giai điệu sang ký hiệu nốt chuẩn quốc tế (C, D, E, F, G, A, B), chép lời và xuất file PNG & PDF.",
        "vocal_lang": "Ngôn ngữ giọng hát (để AI chép lời):",
        "upload": "Chọn file âm thanh của bạn (MP3 hoặc WAV)",
        "btn_generate": "Tạo Sheet Nhạc & Lời Bài Hát",
        "spinner": "Đang phân tích cao độ nốt nhạc và chép lời bài hát...",
        "warn_no_notes": "Không nhận diện được giai điệu rõ ràng. Hãy thử bản thu 1 nhạc cụ hoặc giọng hát rõ hơn.",
        "success": "Thành công! Đã nhận diện được {count} nốt nhạc.",
        "lyrics_label": "Lời bài hát trích xuất (Có thể sửa lại trước khi tải):",
        "no_vocals": "Không phát hiện giọng hát rõ ràng (Bản nhạc không lời).",
        "preview": "Xem trước Sheet Nhạc",
        "dl_png": "⬇️ Tải về Ảnh (PNG)",
        "dl_pdf": "📄 Tải về Tài Liệu (PDF)",
        "song_title": "Tên bài hát (Tùy chọn):",
        "default_sheet_title": "Bản Nhạc Ký Âm",
        "donate_btn": "☕ Mời tác giả ly cà phê qua PayPal (Ủng hộ duy trì web)",
        "donate_note": "Nếu công cụ miễn phí này hữu ích với bạn, hãy ủng hộ tác giả một ly cà phê qua PayPal nhé!"
    },
    "ja": {
        "name": "日本語 (日本)",
        "speech_code": "ja-JP",
        "title": "🎵 無料 MP3 楽譜・歌詞自動作成",
        "desc": "MP3またはWAVファイルをアップロードすると、AIがメロディを国際標準音名（C, D, E, F, G, A, B）で楽譜化し、歌詞を抽出してPNGとPDFを作成します。",
        "vocal_lang": "ボーカル言語（歌詞認識用）:",
        "upload": "音声ファイルをアップロード (MP3 / WAV)",
        "btn_generate": "楽譜と歌詞を生成する",
        "spinner": "メロディと歌詞を解析しています...",
        "warn_no_notes": "明確なメロディを検出できませんでした。ソロ楽器やクリアなボーカル音源をお試しください。",
        "success": "完了！ {count} 個の音符を検出しました。",
        "lyrics_label": "抽出された歌詞（ダウンロード前に編集可能）:",
        "no_vocals": "明確なボーカルが検出されませんでした（インストゥルメンタル）。",
        "preview": "楽譜プレビュー",
        "dl_png": "⬇️ 画像をダウンロード (PNG)",
        "dl_pdf": "📄 PDFをダウンロード (PDF)",
        "song_title": "曲名（任意）:",
        "default_sheet_title": "Transcribed Sheet Music",
        "donate_btn": "☕ PayPalでコーヒーをおごる（無料ツールを支援）",
        "donate_note": "この無料ツールがお役に立ちましたら、サーバー維持のためにご支援いただけると嬉しいです！"
    },
    "ko": {
        "name": "한국어 (대한민국)",
        "speech_code": "ko-KR",
        "title": "🎵 무료 MP3 악보 및 가사 자동 변환",
        "desc": "MP3 또는 WAV 파일을 업로드하면 AI가 멜로디를 국제 표준 음계(C, D, E, F, G, A, B) 악보로 변환하고 가사를 추출하여 PNG 및 PDF로 제공합니다.",
        "vocal_lang": "보컬 언어 (가사 인식용):",
        "upload": "오디오 파일 업로드 (MP3 또는 WAV)",
        "btn_generate": "악보 및 가사 생성하기",
        "spinner": "멜로디 음정과 가사를 분석하는 중입니다...",
        "warn_no_notes": "뚜렷한 멜로디를 감지하지 못했습니다. 솔로 악기나 선명한 보컬 파일을 사용해 보세요.",
        "success": "성공! {count}개의 음표를 감지했습니다.",
        "lyrics_label": "추출된 가사 (다운로드 전 수정 가능):",
        "no_vocals": "선명한 보컬이 감지되지 않았습니다 (연주곡).",
        "preview": "악보 미리보기",
        "dl_png": "⬇️ 이미지 다운로드 (PNG)",
        "dl_pdf": "📄 문서 다운로드 (PDF)",
        "song_title": "곡 제목 (선택 사항):",
        "default_sheet_title": "Transcribed Sheet Music",
        "donate_btn": "☕ PayPal로 커피 한 잔 후원하기 (무료 서비스 지원)",
        "donate_note": "이 무료 도구가 도움이 되셨다면 서버 운영을 위해 커피 한 잔을 후원해 주세요!"
    },
    "zh": {
        "name": "中文 (简体/繁體)",
        "speech_code": "zh-CN",
        "title": "🎵 免费 MP3 转五线谱与歌词",
        "desc": "上传 MP3 或 WAV 音频文件，AI 将自动识别旋律并生成国际标准音名（C, D, E, F, G, A, B）乐谱与歌词，支持导出 PNG 和 PDF。",
        "vocal_lang": "人声语言（用于歌词识别）：",
        "upload": "上传音频文件（MP3 或 WAV）",
        "btn_generate": "生成五线谱与歌词",
        "spinner": "正在分析旋律音高并识别歌词...",
        "warn_no_notes": "未能检测到清晰的旋律音符，请尝试上传独奏乐器或清晰人声。",
        "success": "转换成功！共识别到 {count} 个音符。",
        "lyrics_label": "提取的歌词（下载前可自由编辑）：",
        "no_vocals": "未检测到清晰人声（纯音乐）。",
        "preview": "五线谱预览",
        "dl_png": "⬇️ 下载图片 (PNG)",
        "dl_pdf": "📄 下载文档 (PDF)",
        "song_title": "歌曲名称（选填）：",
        "default_sheet_title": "Transcribed Sheet Music",
        "donate_btn": "☕ 通过 PayPal 请作者喝杯咖啡（支持免费工具）",
        "donate_note": "如果这个免费工具对您有帮助，欢迎通过 PayPal 请作者喝杯咖啡以维持服务器运行！"
    },
    "es": {
        "name": "Español (España / Latinoamérica)",
        "speech_code": "es-ES",
        "title": "🎵 Convertir MP3 a Partitura y Letra Gratis",
        "desc": "Sube un archivo MP3 o WAV. La IA transcribirá la melodía en notación internacional (C, D, E, F, G, A, B), extraerá la letra y creará archivos PNG y PDF.",
        "vocal_lang": "Idioma vocal (para transcribir letra):",
        "upload": "Sube tu archivo de audio (MP3 o WAV)",
        "btn_generate": "Generar Partitura y Letra",
        "spinner": "Analizando notas musicales y transcribiendo voz...",
        "warn_no_notes": "No se detectaron notas claras. Prueba con un instrumento solista o voz clara.",
        "success": "¡Éxito! Se detectaron {count} notas musicales.",
        "lyrics_label": "Letra extraída (Editable antes de descargar):",
        "no_vocals": "No se detectó voz clara (Pista instrumental).",
        "preview": "Vista previa de la partitura",
        "dl_png": "⬇️ Descargar Imagen (PNG)",
        "dl_pdf": "📄 Descargar Documento (PDF)",
        "song_title": "Título de la canción (Opcional):",
        "default_sheet_title": "Transcribed Sheet Music",
        "donate_btn": "☕ Invítame un café vía PayPal (Apoya esta herramienta)",
        "donate_note": "Si esta herramienta gratuita te ayudó, ¡considéralo para mantener el servidor activo!"
    },
    "fr": {
        "name": "Français (France)",
        "speech_code": "fr-FR",
        "title": "🎵 Convertir MP3 en Partition et Paroles Gratuit",
        "desc": "Importez un fichier MP3 ou WAV. L'IA transcrit la mélodie en notation internationale (C, D, E, F, G, A, B), extrait les paroles et génère des fichiers PNG et PDF.",
        "vocal_lang": "Langue vocale (pour les paroles) :",
        "upload": "Importez votre fichier audio (MP3 ou WAV)",
        "btn_generate": "Générer la Partition et les Paroles",
        "spinner": "Analyse des notes et transcription des paroles en cours...",
        "warn_no_notes": "Aucune mélodie claire détectée. Essayez un instrument solo ou une voix claire.",
        "success": "Succès ! {count} notes musicales détectées.",
        "lyrics_label": "Paroles extraites (Modifiables avant téléchargement) :",
        "no_vocals": "Aucune voix claire détectée (Piste instrumentale).",
        "preview": "Aperçu de la partition",
        "dl_png": "⬇️ Télécharger l'image (PNG)",
        "dl_pdf": "📄 Télécharger le document (PDF)",
        "song_title": "Titre de la chanson (Optionnel) :",
        "default_sheet_title": "Transcribed Sheet Music",
        "donate_btn": "☕ Offrez-moi un café via PayPal (Soutenir cet outil)",
        "donate_note": "Si cet outil gratuit vous a aidé, pensez à m'offrir un café pour soutenir le projet !"
    },
    "de": {
        "name": "Deutsch (Deutschland)",
        "speech_code": "de-DE",
        "title": "🎵 Kostenlos MP3 in Noten & Songtext umwandeln",
        "desc": "Laden Sie eine MP3- oder WAV-Datei hoch. Die KI transkribiert die Melodie in internationale Notation (C, D, E, F, G, A, B), erkennt den Text und erstellt PNG & PDF.",
        "vocal_lang": "Gesangssprache (für Texterkennung):",
        "upload": "Audiodatei hochladen (MP3 oder WAV)",
        "btn_generate": "Noten & Text generieren",
        "spinner": "Melodie und Gesang werden analysiert...",
        "warn_no_notes": "Keine klare Melodie erkannt. Bitte versuchen Sie ein Soloinstrument oder klaren Gesang.",
        "success": "Erfolg! {count} Musiknoten erkannt.",
        "lyrics_label": "Erkannter Songtext (Vor dem Download bearbeitbar):",
        "no_vocals": "Kein klarer Gesang erkannt (Instrumentalstück).",
        "preview": "Notenvorschau",
        "dl_png": "⬇️ Bild herunterladen (PNG)",
        "dl_pdf": "📄 Dokument herunterladen (PDF)",
        "song_title": "Songtitel (Optional):",

