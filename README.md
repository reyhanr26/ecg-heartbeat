# ECG Heartbeat Classification — Streamlit App

Kerangka aplikasi Streamlit untuk klasifikasi heartbeat ECG (216 titik sinyal per beat, 5 kelas AAMI: `N`, `S`, `V`, `F`, `Q`).

## Struktur Project

- `app.py` — UI utama Streamlit (Single Beat Inspector, Batch Inference & Export CSV, System & Limitations).
- `src/ecg_schema.py` — Kontrak skema kolom (`Signal_000`–`Signal_215`), validasi input, dan parser manual.
- `src/model_adapter.py` — Adapter model (`BaseHeartbeatModel` + `MockHeartbeatModel` sementara sebelum model terlatih diintegrasikan).
- `data/sample_test.csv` — 25 sampel seimbang (5 per kelas) yang diambil dari `test.csv` agar aplikasi ringan dijalankan.
- `tests/test_app_logic.py` — Unit test untuk validasi input dan kontrak output model.

## Cara Menjalankan

```powershell
py -m streamlit run app.py
```

## Cara Menjalankan Unit Test

```powershell
py -m unittest discover -s tests -v
```

## Checklist Integrasi Model Terlatih

Saat model terlatih sudah siap, cukup ubah `load_model()` di `src/model_adapter.py` tanpa perlu mengubah `app.py`:

1. Simpan file model (mis. `models/model.pt`, `.keras`, `.onnx`, atau `.joblib`) dan scaler jika ada.
2. Buat subclass `BaseHeartbeatModel` yang mengimplementasikan `predict_batch(signals: np.ndarray) -> List[PredictionResult]`.
3. Pastikan urutan kelas output selaras dengan `CLASS_ORDER = ["N", "S", "V", "F", "Q"]`.
