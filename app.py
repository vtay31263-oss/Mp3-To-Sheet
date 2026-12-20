import io
import os
import tempfile
import numpy as np
import librosa
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Chuyển MP3 sang Sheet Nhạc", page_icon="🎵")
st.title("🎵 Chuyển MP3 sang Sheet Nhạc Miễn Phí")
st.write("Tải lên bản thu âm MP3 (tốt nhất là Piano, Guitar độc tấu hoặc giọng hát). Hệ thống sẽ tự động phân tích cao độ và xuất ra ảnh Sheet nhạc.")

uploaded_file = st.file_uploader("Chọn file nhạc (MP3 hoặc WAV)", type=["mp3", "wav"])

def midi_to_staff_pos(midi_num):
    # Quy đổi số MIDI sang vị trí dòng/khe trên khuông nhạc khóa Sol (C4 = 0)
    note_in_octave = midi_num % 12
    octave = (midi_num // 12) - 1
    # Ánh xạ 12 bán âm sang 7 bậc nốt tự nhiên (Do, Re, Mi, Fa, Sol, La, Si)
    step_map = [0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 6]
    sharp_map = [False, True, False, True, False, False, True, False, True, False, True, False]
    pos = (octave - 4) * 7 + step_map[note_in_octave]
    return pos, sharp_map[note_in_octave]

def create_sheet_image(notes_list):
    notes_per_line = 20
    num_lines = max(1, (len(notes_list) + notes_per_line - 1) // notes_per_line)
    
    fig, ax = plt.subplots(figsize=(12, 2.8 * num_lines), dpi=150)
    ax.set_xlim(0, notes_per_line + 2)
    ax.set_ylim(-num_lines * 14, 6)
    ax.axis("off")
    
    for line_idx in range(num_lines):
        base_y = -line_idx * 14
        # Vẽ 5 dòng kẻ khuông nhạc (E4=2, G4=4, B4=6, D5=8, F5=10)
        for staff_line in:
            ax.plot([0.5, notes_per_line + 1.5], [base_y + staff_line, base_y + staff_line], color="black", linewidth=1)
        
        # Ký hiệu khóa Sol đầu dòng
        ax.text(0.8, base_y + 5, "𝄞", fontsize=36, va="center", ha="center")
        
        line_notes = notes_list[line_idx * notes_per_line : (line_idx + 1) * notes_per_line]
        for i, (midi_num, note_name) in enumerate(line_notes):
            x = i + 2.2
            pos, is_sharp = midi_to_staff_pos(midi_num)
            y = base_y + pos
            
            # Vẽ dòng kẻ phụ nếu nốt nằm ngoài khuông (ví dụ Do trung C4 = 0)
            if pos <= 0:
                for ledger in range(0, pos - 1, -2):
                    ax.plot([x - 0.35, x + 0.35], [base_y + ledger, base_y + ledger], color="black", linewidth=1)
            elif pos >= 12:
                for ledger in range(12, pos + 1, 2):
                    ax.plot([x - 0.35, x + 0.35], [base_y + ledger, base_y + ledger], color="black", linewidth=1)
            
            # Vẽ dấu thăng (#) nếu có
            if is_sharp:
                ax.text(x - 0.45, y, "♯", fontsize=12, va="center", ha="center")
                
            # Vẽ đầu nốt nhạc
            ax.scatter([x], [y], color="black", s=90, zorder=3)
            # Vẽ đuôi nốt nhạc
            stem_dir = 1 if pos < 6 else -1
            stem_x = x + 0.14 if stem_dir == 1 else x - 0.14
            ax.plot([stem_x, stem_x], [y, y + 3.2 * stem_dir], color="black", linewidth=1.3)
            # Ghi tên nốt nhỏ bên dưới để dễ đọc
            ax.text(x, base_y - 3.5, note_name, fontsize=8, color="#333333", ha="center")

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf

def extract_notes(audio_path):
    y, sr = librosa.load(audio_path, sr=22050, duration=45)
    f0, voiced_flag, _ = librosa.pyin(
        y, fmin=librosa.note_to_hz('C3'), fmax=librosa.note_to_hz('C6'), sr=sr
    )
    midi_notes = librosa.hz_to_midi(f0)
    
    extracted = []
    current_midi = None
    count = 0
    
    for i, voiced in enumerate(voiced_flag):
        m = int(round(midi_notes[i])) if (voiced and not np.isnan(midi_notes[i])) else None
        if m == current_midi:
            count += 1
        else:
            if current_midi is not None and count >= 4:
                name = librosa.midi_to_note(current_midi)
                extracted.append((current_midi, name))
            current_midi = m
            count = 1
    return extracted[:80] # Giới hạn 80 nốt đầu tiên để hiển thị rõ nét

if uploaded_file is not None:
    st.audio(uploaded_file)
    if st.button("Bắt đầu chuyển đổi sang Sheet nhạc"):
        with st.spinner("Đang phân tích cao độ và vẽ khuông nhạc..."):
            with tempfile.TemporaryDirectory() as tmpdir:
                try:
                    input_path = os.path.join(tmpdir, uploaded_file.name)
                    with open(input_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    notes = extract_notes(input_path)
                    if not notes:
                        st.warning("Không nhận diện được giai điệu rõ ràng từ file này. Hãy thử bản thu âm 1 nhạc cụ rõ tiếng hơn.")
                    else:
                        img_buffer = create_sheet_image(notes)
                        st.success(f"Đã nhận diện được {len(notes)} nốt nhạc!")
                        st.image(img_buffer, caption="Bản xem trước Sheet nhạc", use_container_width=True)
                        st.download_button(
                            label="⬇️ Tải về ảnh Sheet Nhạc (PNG)",
                            data=img_buffer.getvalue(),
                            file_name="sheet_nhac.png",
                            mime="image/png"
                        )
                except Exception as e:
                    st.error(f"Đã xảy ra lỗi: {str(e)}")
