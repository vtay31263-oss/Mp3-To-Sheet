import os
import subprocess
import tempfile
import streamlit as st
from basic_pitch.inference import predict_and_save
from basic_pitch import ICASSP_2022_MODEL_PATH
from music21 import converter

st.set_page_config(page_title="Chuyển MP3 sang Sheet Nhạc", page_icon="🎵")
st.title("🎵 Chuyển MP3 sang Sheet Nhạc Miễn Phí")
st.write("Tải lên bản thu âm MP3 (tốt nhất là Piano/Guitar độc tấu). AI sẽ tự động phân tích và xuất ra file PDF.")

uploaded_file = st.file_uploader("Chọn file MP3 của bạn", type=["mp3", "wav"])

if uploaded_file is not None:
    st.audio(uploaded_file)
    if st.button("Bắt đầu chuyển đổi sang Sheet nhạc"):
        with st.spinner("AI đang nghe và chép nốt nhạc (mất khoảng 15–30 giây)..."):
            with tempfile.TemporaryDirectory() as tmpdir:
                try:
                    input_path = os.path.join(tmpdir, uploaded_file.name)
                    with open(input_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    predict_and_save(
                        audio_path_list=[input_path],
                        output_directory=tmpdir,
                        save_midi=True,
                        sonify_midi=False,
                        save_model_outputs=False,
                        save_notes=False,
                        model_or_path=ICASSP_2022_MODEL_PATH
                    )

                    midi_files = [f for f in os.listdir(tmpdir) if f.endswith(".mid")]
                    if not midi_files:
                        st.error("Không nhận diện được nốt nhạc từ file này.")
                    else:
                        midi_path = os.path.join(tmpdir, midi_files[0])
                        score = converter.parse(midi_path)
                        ly_path = os.path.join(tmpdir, "sheet.ly")
                        score.write("lily", fp=ly_path)

                        subprocess.run(["lilypond", "-o", os.path.join(tmpdir, "sheet"), ly_path], check=True)
                        pdf_output = os.path.join(tmpdir, "sheet.pdf")

                        if os.path.exists(pdf_output):
                            with open(pdf_output, "rb") as pdf_file:
                                pdf_bytes = pdf_file.read()
                            st.success("Chuyển đổi thành công!")
                            st.download_button(
                                label="⬇️ Tải về Sheet Nhạc (PDF)",
                                data=pdf_bytes,
                                file_name="sheet_nhac.pdf",
                                mime="application/pdf"
                            )
                        else:
                            st.error("Lỗi khi tạo file PDF khuông nhạc.")
                except Exception as e:
                    st.error(f"Đã xảy ra lỗi: {str(e)}")
