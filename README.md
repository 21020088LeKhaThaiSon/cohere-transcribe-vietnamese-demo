# Vietnamese Speech-to-Text Demo with Cohere

Ứng dụng web demo speech-to-text tiếng Việt, sử dụng hoàn toàn Cohere Transcribe API.

## 1) Cài đặt

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Nếu bạn không muốn dùng môi trường ảo (venv), có thể cài trực tiếp:

```powershell
pip install -r requirements.txt
```
## 1.1) Tải dataset về thư mục `dataset/`

Dataset Mozilla Common Voice Tiếng Việt được lưu trữ tại:

https://mozilladatacollective.com/datasets/cmn2cojzk01gimm07zqlmypmn

Hãy tải toàn bộ nội dung, giải nén và copy tất cả file ở thư mục `cv-corpus-25.0-2026-03-09/vi` , tạo thư mục `dataset/`, chuyển hết file sang thư mục `dataset/` ở thư mục gốc của project để các lệnh bên dưới hoạt động đúng.


## 2) Cấu hình biến môi trường

Tạo file `.env` dựa trên `.env.example` và điền API key.

```env
COHERE_API_KEY=your_cohere_api_key_here
COHERE_TRANSCRIBE_MODEL=cohere-transcribe-03-2026
COHERE_TRANSCRIBE_LANGUAGE=vi
COHERE_TIMEOUT_SECONDS=60
```

## 3) Chạy ứng dụng

```powershell
$env:COHERE_API_KEY="your_cohere_api_key_here"
uvicorn app.main:app --reload --port 8000
```

Mở trình duyệt: `http://127.0.0.1:8000`

Kiểm tra nhanh server:

```powershell
curl.exe http://127.0.0.1:8000/api/health
```

## 4) API Endpoint

- `POST /api/transcribe`
- Form-data: `file` (audio file)
- Định dạng hỗ trợ: `flac, mp3, mpeg, mpga, ogg, wav`
- Giới hạn: `<= 25MB`

### Vi du curl

```powershell
curl.exe -X POST "http://127.0.0.1:8000/api/transcribe" `
  -F "file=@dataset/clips/common_voice_vi_21833241.mp3"
```

### Mẫu demo có sẵn

Bạn có thể load mẫu trực tiếp từ giao diện hoặc truy cập API:

- `GET /api/samples`
- `GET /api/samples/common_voice_vi_23901118.mp3`
- `GET /api/samples/common_voice_vi_23901121.mp3`
- `GET /api/samples/common_voice_vi_23901286.mp3`

## 5) Benchmark nhanh trên dataset

Chạy batch nhỏ để lấy baseline WER/CER trên audio tiếng Việt trong Common Voice.

```powershell
$env:COHERE_API_KEY="your_cohere_api_key_here"
py scripts/evaluate_batch.py --tsv dataset/train.tsv --audio-dir dataset/clips --limit 5
```

Kết quả sẽ được lưu trong thư mục `results/` và in tóm tắt WER/CER ra terminal.
Mỗi lần chạy sẽ cập nhật thêm file CSV summary:

- `results/cohere_vi_benchmark_summary.csv` cho tung luot
- `results/cohere_vi_benchmark_summary_final.csv` cho tong ket cuoi cung

Nếu muốn chạy lặp mỗi 1 phút, mỗi lần 5 file ngẫu nhiên:

```powershell
$env:COHERE_API_KEY="your_cohere_api_key_here"
py scripts/evaluate_batch.py --tsv dataset/train.tsv --audio-dir dataset/clips --runs 0 --interval-seconds 60
```

Bạn có thể dùng Ctrl+C để dừng chương trình.

