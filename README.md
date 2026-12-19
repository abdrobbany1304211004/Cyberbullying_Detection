# Aplikasi Deteksi Ujaran Kebencian & Perundungan Siber (Media Sosial X)

Aplikasi web interaktif berbasis **Streamlit** untuk menguji dan membandingkan performa 3 arsitektur Transformer (**DistilBERT Monolingual Indonesia**, **DistilBERT Multilingual**, dan **XLM-RoBERTa Base**) hasil penelitian Tugas Akhir.

## Cara Menjalankan Aplikasi (Lokal)

1. **Siapkan bobot model (`saved_models/`):**
   - Aplikasi akan **mengunduh otomatis** folder `saved_models/` dari Google Drive saat pertama kali dijalankan jika folder belum ada secara lokal.
   - Atau unduh manual dari tautan Google Drive:
     [Google Drive — Saved Models & Artefak TA](https://drive.google.com/drive/folders/1HUadlbKdXNElm16Do9k_MwwipbgzIWfx?hl=ID)
   - Pastikan susunan foldernya menjadi seperti ini:
   ```text
   Aplikasi Detecting Cyberbullying/
   ├── app.py
   ├── preprocessing.py
   ├── requirements.txt
   ├── saved_models/
   │   ├── models_registry.json
   │   ├── distilbert_indo/
   │   ├── distilbert_multi/
   │   └── xlm_roberta/
   └── paket_model_streamlit/
       ├── hasil_komparasi_multiseed_3model.csv
       ├── tabel_cm_3_model_final.csv
       ├── tabel_konfigurasi_parameter.csv
       └── *.png
   ```
2. **Instal pustaka (jika belum ada):**
   ```bash
   pip install -r requirements.txt
   ```
3. **Jalankan aplikasi Streamlit:**
   ```bash
   streamlit run app.py
   ```

## Deploy Online (Website Streamlit)

- **Direkomendasikan — Hugging Face Spaces (Gratis, RAM 16 GB):**
  1. Buat Space baru di https://huggingface.co/spaces dengan SDK **Streamlit** (atau hubungkan dari GitHub).
  2. Unggah/sinkronkan berkas proyek ini (`app.py`, `preprocessing.py`, `requirements.txt`, `paket_model_streamlit/`).
  3. Saat aplikasi pertama kali menyala, `saved_models/` akan otomatis diunduh dari Google Drive (pastikan akses folder Google Drive disetel ke *Anyone with the link*).
- **Alternatif — Streamlit Community Cloud (`share.streamlit.io`):**
  Hubungkan langsung ke repositori GitHub dengan *Main file path* `app.py`. *(Catatan: karena batas RAM gratis Streamlit Cloud sekitar 1 GB, model `DistilBERT Indo` berjalan paling stabil sedangkan `XLM-RoBERTa Base` berukuran 1,06 GB lebih aman dijalankan di Hugging Face Spaces).*


