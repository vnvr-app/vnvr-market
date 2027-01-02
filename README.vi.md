[English](README.md) · **Tiếng Việt**

# Thư viện model VNVR

[![Facebook](https://img.shields.io/badge/Facebook-VNVR%20Vietnam-0866FF?logo=facebook&logoColor=white)](https://www.facebook.com/groups/vnvrapp) [![Discord](https://img.shields.io/badge/Discord-Tham%20gia-5865F2?logo=discord&logoColor=white)](https://discord.gg/Akb7XrJgYg)

Các model AI mọi người chia sẻ cho [VNVR](https://github.com/vnvr-app/vnvr-desktop). Model ở đây hiện trong app tại **AI › Thư viện model**.

Mỗi model đều đã được repo này mở, chạy thử và có người duyệt đọc qua. Như vậy là model chạy được trong VNVR và giấy phép cho dùng trong công việc. Việc này không nói lên model nhận diện đúng đến đâu, nên hãy thử trên một camera trước.

## Chia sẻ model của bạn

Bạn cần một model ONNX thuộc loại YOLOX, YOLOv5, YOLOv8 hoặc YOLO11, và có quyền chia sẻ nó.

1. Đặt file `.onnx` ở một địa chỉ https lâu dài: GitHub Release hoặc Hugging Face.
2. Fork repo này, thêm thư mục `models/<id>/` với ba file. Chép [`models/yolox-s-pets`](models/yolox-s-pets) ra để làm mẫu.
3. Mở pull request. Hệ thống tự tải model, so `sha256` và chạy thử. Sai chỗ nào sẽ ghi rõ trong phần tóm tắt của lần kiểm tra.
4. Người duyệt đọc rồi merge. Vài phút sau model có trong app.

| File | Nội dung |
|---|---|
| `vnvr-model.json` | Cách VNVR chạy model ([mọi trường](https://github.com/vnvr-app/vnvr-desktop/blob/main/docs/reference/ai-detectors.vi.md)). Ở thư viện, `source`, `sha256`, `license` và `classes` là bắt buộc |
| `market.json` | `author`, `homepage`, `description` (`en`, thêm `vi` nếu được), `url` của file `.onnx`, `minApp` (`0.8.0`), `trainingData` |
| `README.md` | Model dùng để làm gì, train thế nào, yếu ở đâu |

Lấy sha256 bằng `shasum -a 256 model.onnx` (Windows: `certutil -hashfile model.onnx SHA256`).

Kiểm tra trước trên máy của bạn:

```bash
pip install -r tools/requirements.txt
python tools/market.py check --root . --only <id>
```

**Bản mới** là một pull request sửa thư mục đó và tăng `version`. VNVR báo có bản mới cho người đang dùng, không tự cập nhật.

## Model được nhận

- Giấy phép: Apache-2.0, MIT, BSD, ISC, MPL-2.0, CC0-1.0, CC-BY-4.0, Unlicense. VNVR được dùng trong kinh doanh nên không nhận AGPL, GPL, phi thương mại hay chỉ để nghiên cứu. Model train bằng công cụ của Ultralytics thường là AGPL-3.0.
- Tối đa 200 MB, một đầu vào float32, toán tử ONNX chuẩn, opset 22 trở xuống, trọng số nằm trong file.
- Không nhận model nhận ra một người cụ thể, hay phân loại người theo nguồn gốc, tôn giáo, sức khoẻ và tương tự.
- Không đưa hình ảnh vào repo này.

Khi mở pull request, bạn xác nhận mình được phép chia sẻ model theo giấy phép của nó. Model có vấn đề? [Mở issue](https://github.com/vnvr-app/vnvr-market/issues/new).

## Cách hoạt động

Khi merge, file model được chép vào release `models` của repo và `index.json` được ghi ở nhánh `index` cho VNVR đọc. App chỉ tải từ release đó và so sha256, nên file không thể bị đổi sau khi duyệt. Xoá thư mục là gỡ model khỏi thư viện; máy đã cài vẫn giữ.

Phần kiểm tra và công cụ dùng Apache-2.0. Mỗi model có giấy phép riêng.
