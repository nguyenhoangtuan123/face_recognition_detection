# Hệ thống Nhận diện Cảm xúc Khuôn mặt (Facial Emotion Recognition - FER)

Dự án này ứng dụng Deep Learning và Computer Vision để phân loại cảm xúc trên khuôn mặt người. Mô hình được thiết kế với hai kiến trúc khác nhau (Custom CNN và MobileNetV2 + Attention) nhằm so sánh hiệu năng. Hệ thống hỗ trợ nhận diện qua hình ảnh upload (Giao diện Streamlit) và Real-time (Webcam bằng OpenCV).

## 1. Cấu trúc thư mục

```text
emotion_recognition/
├── dataset/                  # Tự động tải từ Kaggle bằng kagglehub (chứa train/test)
├── requirements.txt          # Các thư viện phụ thuộc
├── utils.py                  # Mã nguồn tải dữ liệu, Data Augmentation, tính metrics và vẽ biểu đồ
├── model.py                  # Kiến trúc các mô hình Custom CNN & MobileNetV2
├── train.py                  # File chính để huấn luyện mô hình
├── realtime_webcam.py        # Ứng dụng nhận diện cảm xúc theo thời gian thực (Camera)
├── app.py                    # Giao diện Web (Streamlit)
└── README.md                 # Tài liệu này
```

## 2. Hướng dẫn chạy dự án

### Cài đặt môi trường
1. Yêu cầu có Python 3.8 - 3.11. Cài đặt các thư viện cần thiết bằng lệnh:
```bash
pip install -r requirements.txt
```
*(Nếu bạn có GPU NVIDIA, `tensorflow` sẽ tự động nhận diện và cấu hình CUDA thông qua hàm `configure_gpu()` trong `train.py`).*

### Quá trình Huấn luyện
Chạy lệnh sau để tải Dataset (FER2013) tự động và tiến hành huấn luyện.
Bạn có thể chọn model `cnn` hoặc `mobilenet`:
```bash
python train.py --model cnn --epochs 50 --batch_size 64
```
Sau khi train xong, mô hình tốt nhất sẽ được lưu dưới dạng `model_cnn.h5` và `model_cnn.onnx`.

### Chạy ứng dụng Streamlit (Web App)
```bash
streamlit run app.py
```
Ứng dụng sẽ mở trên trình duyệt, cho phép bạn upload hình ảnh để dự đoán cảm xúc.

### Chạy ứng dụng Real-time (Webcam)
```bash
python realtime_webcam.py --model_path model_cnn.h5
```
Nhấn phím `q` để thoát.

---

## 3. Lý thuyết và Giải thích chuyên sâu

### 3.1 Cách hoạt động của CNN trong nhận diện cảm xúc
Mạng Neural Tích chập (CNN) hoạt động như một hệ thống trích xuất đặc trưng hình ảnh tự động:
- **Lớp Conv2D (Tích chập)**: Quét qua bức ảnh bằng các bộ lọc (filter). Ở các lớp đầu, nó nhận diện các cạnh, góc (ví dụ: mép miệng, viền mắt). Ở các lớp sâu hơn, nó nhận diện các đặc trưng phức tạp hơn như "nụ cười" hoặc "mày nhíu".
- **Lớp Pooling (Trích chọn đặc trưng)**: Thu nhỏ kích thước ảnh (giảm độ phân giải không gian), giúp giảm khối lượng tính toán và làm cho mô hình nhận diện tốt hơn ngay cả khi khuôn mặt bị dịch chuyển (Translation invariance).
- **Lớp Dense (Fully Connected)**: Kết hợp các đặc trưng đã trích xuất từ các lớp trên để đưa ra quyết định cuối cùng bằng hàm Softmax (cho ra % từng loại cảm xúc).

### 3.2 Vì sao chọn kiến trúc này?
- **Custom CNN**: 
  - Gồm 3 blocks (mỗi block có 2 Conv2D, BatchNormalization, MaxPooling2D và Dropout). 
  - *Tại sao?* Kiến trúc này đủ sâu để học đặc trưng của ảnh 48x48 pixel, nhưng không quá lớn để gây ra Overfitting nghiêm trọng. `BatchNormalization` giúp dữ liệu qua mỗi layer ổn định, tăng tốc quá trình hội tụ.
- **MobileNetV2 + Attention (Transfer Learning)**: 
  - *Tại sao?* MobileNetV2 là một mô hình vô cùng nhẹ (nhờ Depthwise Separable Convolution) nên có tốc độ inference cực nhanh trên CPU/Camera real-time.
  - Tích hợp thêm **Channel Attention Module** (lấy cảm hứng từ CBAM) để giúp mạng "tập trung" (nhân trọng số cao) vào các Feature Map (kênh) quan trọng, thay vì xem xét đồng đều mọi kênh.

### 3.3 Các biện pháp giảm Overfitting và cải thiện Accuracy
Trong quá trình xây dựng mã nguồn, những kỹ thuật sau đã được áp dụng:
1. **Data Augmentation** (`ImageDataGenerator`): Phóng to, lật ngang, xoay góc, chỉnh độ sáng giúp mô hình học cách tổng quát hóa với các khuôn mặt ở nhiều điều kiện khác nhau.
2. **Dropout**: Xóa ngẫu nhiên (với xác suất 25%-50%) các kết nối nơ-ron, buộc mạng phải học cách đưa ra quyết định dự phòng thay vì phụ thuộc quá mức vào 1 nơ-ron cụ thể.
3. **EarlyStopping**: Dừng ngay quá trình train nếu như Validation Loss bắt đầu tăng trở lại (dấu hiệu của Overfitting), và phục hồi bộ trọng số tốt nhất (`restore_best_weights=True`).
4. **ReduceLROnPlateau**: Khi quá trình học bị "chững lại" (loss không giảm), giảm Learning Rate giúp mô hình tìm được điểm cực tiểu toàn cục dễ dàng hơn.

### 3.4 Các lỗi thường gặp (Common Issues)
1. **Vấn đề OOM (Out Of Memory) GPU**: 
   - *Cách giải quyết*: Đã có cấu hình `tf.config.experimental.set_memory_growth(gpu, True)` trong code. Nếu vẫn bị, hãy giảm `batch_size` xuống 32 hoặc 16.
2. **Không tải được dataset do Kagglehub**:
   - *Nguyên nhân*: Thư viện `kagglehub` cần xác thực API trên các hệ thống mới, hoặc thiếu `kaggle.json`.
   - *Cách giải quyết*: Hãy đặt file `kaggle.json` vào `~/.kaggle/` (Linux/Mac) hoặc `C:\Users\<USER>\.kaggle\` (Windows).
3. **Xung đột phiên bản thư viện**: 
   - *Cách giải quyết*: Luôn sử dụng môi trường ảo (`conda` hoặc `venv`) và cài theo `requirements.txt`. OpenCV có thể gặp vấn đề thiếu `libGL`, khi đó thay `opencv-python` bằng `opencv-python-headless`.
4. **Nhận diện sai ở môi trường ánh sáng phức tạp**: 
   - Haar Cascade là thuật toán cổ điển, đôi khi sẽ bị nhầm lẫn (phát hiện sai mặt). Nếu muốn mạnh hơn có thể tích hợp **MTCNN** hoặc **MediaPipe Face Detection**.
