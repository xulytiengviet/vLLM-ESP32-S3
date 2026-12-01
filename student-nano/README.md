# Student Nano — VTLP on ESP32-S3 (experimental port)

Độc lập với firmware tiếng Anh gốc. Kế thừa WiFi SoftAP từ vLLM-ESP32-S3; runtime mới tương thích kiến trúc Student-396K v0.2. MIT cho mã nguồn; trọng số và converter không phát hành công khai. Mục tiêu zero PSRAM, 4 MB Flash, ngân sách 384 KiB SRAM. ESP32-S3 có 512 KiB SRAM vật lý chia IRAM/DRAM; heap khả dụng phụ thuộc hệ thống. 9,33–20 token/s là mục tiêu đo trên thiết bị, không phải kết quả Student. Số tốc độ README gốc thuộc model khác.

## Model và bộ nhớ
4 lớp, 96 dim, 4 heads, FF=256, RMSNorm (epsilon FP32), GELU, learned position embeddings, 286 IDs (uint16). Context cứng 256, không ring-wrap vì learned positions; 1 BOS + tối đa 223 prompt + 32 output. Hai cache INT4, scale FP32 mỗi vector: 2 × 4 × 256 × (48+4) = 106.496 byte (104 KiB). Workspace có thêm scratch <116 KiB, logits 1144 B. Trọng số từ NPZ trit5 được repack 2-bit (4 trit/byte), không mất thông tin trọng số tam phân; tăng payload so với 5 trit/byte, nhưng tránh chia 3 trong dot. FP32 embeddings/positions/norm ở Flash const. INT4 KV là xấp xỉ mới chưa được benchmark chất lượng. Không tuyên bố BitNet SIMD/native speed. So sánh logits/token với PyTorch và test chất lượng là release gates.

## Cài đặt (ESP-IDF 5.4.2, Python + numpy)
```powershell
git clone https://github.com/xulytiengviet/vLLM-ESP32-S3.git
cd vLLM-ESP32-S3
python -m pip install numpy
python student-nano/tools/export_weights.py --artifacts C:/Student-396K-Reasoner-v0.2/artifacts
idf.py -C student-nano set-target esp32s3
idf.py -C student-nano build
idf.py -C student-nano -p COM5 flash monitor
```
Dùng checkpoint riêng đã được cấp quyền (student-trit.npz và trit-manifest.json). Header sinh cục bộ, bị gitignore. Không phân phối firmware chứa weights chưa có quyền. CI dùng --fixture tổng hợp, chat API từ chối inference fixture; tuyệt đối không coi fixture là model đã huấn luyện.

Kết nối WiFi Student-Nano, mật khẩu ngẫu nhiên theo boot in qua serial (helper gốc). Truy cập http://192.168.4.1 ; không cần Internet, không CDN. HTTP không mã hóa tầng ứng dụng, chỉ dùng mạng riêng; không chuyển tiếp ra Internet. UI nhập UTF-8 literal, mã CVNSS lowercase đã xác nhận, hoặc JSON token IDs từ converter local. Chế độ literal không khôi phục dấu; code mode không nhận ngoại ngữ, phải giữ ngoại ngữ qua literal IDs. Output là chuỗi token sinh, không tự chuyển CQN hay G2P, không phải chatbot hướng dẫn tổng quát. Không có converter độc quyền trên chip. Một request tại một thời điểm, không lưu lịch sử; giữ ngữ cảnh trong request. Không lệnh giả lập khi thiếu weights.

## Benchmark thật
Kết nối AP rồi chạy python student-nano/tools/bench_device.py --runs 20 > nano-benchmark.json. Đo prefill, TTFT, decode tok/s (không gồm prefill), e2e, heap minimum, largest block, PSRAM heap. Số đo 0 khi <2 token không dùng tính median. Ghi board, clock, flash, SDK, model SHA, WiFi client, độ dài prompt. Để nghiệm thu: >=9,33 tok/s median trên workload xác định, hướng tới 20; không reboot/OOM, heap minimum >=32 KiB; kiểm tra linker DRAM/IRAM + heap thực tế trong ngân sách 384 KiB; chạy soak 24h; đo chất lượng INT4 cache so với Trit v0.2. Chưa có thiết bị vật lý trong phiên này. Build/host test không chứng minh tốc độ hoặc RAM end-to-end.

## Lộ trình
Tích hợp router CVNSS4.0, chuẩn hóa dấu/typo, bảo vệ literal và B27-G2P qua bảng dữ liệu được cấp quyền. Bypass neural cho mã đã xác nhận; G2P là âm vị, không phải waveform. Student v0.2 còn dưới baseline tần suất ở diagnostic; không tự sửa hồ sơ. Xem https://github.com/xulytiengviet/Student và https://xulytiengviet.github.io/Student/ .

## Kiểm tra số học trên máy chủ với checkpoint thật
[host-check.json](reports/host-check.json): repack trit5 → 2-bit 100% đúng giá trị trit, payload 297.664 B (~290,69 KiB). Mô phỏng PyTorch KV INT4 trên ID ngẫu nhiên seed 42, top-1 đồng thuận với mô hình Trit full attention lần lượt 87,5%, 100%, 99,22%, 100% ở 8/32/128/256 token. Không phải kiểm thử C++ hoặc accuracy tiếng Việt hay tốc độ MCU. Cần test chất lượng thực tế và phần cứng.
