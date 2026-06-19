# BÁO CÁO ĐỒ ÁN MÔN HỌC: THỊ GIÁC MÁY TÍNH
## ĐỀ TÀI: HỆ THỐNG NHẬN DIỆN CẢM XÚC KHUÔN MẶT TRỰC TUYẾN & THỜI GIAN THỰC (FACIAL EMOTION RECOGNITION - FER)

---

### **TRANG BÌA**
*   **Trường**: Đại học Khoa học Tự nhiên - Đại học Quốc gia Thành phố Hồ Chí Minh
*   **Khoa**: Công nghệ Thông tin
*   **Môn học**: Thị giác Máy tính (Computer Vision)
*   **Đề tài**: Hệ Thống Nhận Diện Cảm Xúc Khuôn Mặt Trực Tuyến & Thời Gian Thực (Facial Emotion Recognition - FER)
*   **Giảng viên hướng dẫn**: [Giảng viên phụ trách lớp]
*   **Sinh viên thực hiện**: Nguyễn Hoàng Tuấn
*   **Mã số sinh viên (MSSV)**: [Vui lòng điền MSSV của bạn]
*   **Thời gian thực hiện**: Học kỳ II, Năm học 2025 - 2026

---

### **TÓM TẮT ĐỒ ÁN**

Báo cáo trình bày hệ thống nhận diện cảm xúc khuôn mặt trực tuyến và thời gian thực dựa trên mô hình Custom CNN và MobileNetV2 kết hợp cơ chế chú ý Channel Attention. Hệ thống sử dụng thư viện MediaPipe để phát hiện vùng khuôn mặt, sau đó tiến hành phân loại cảm xúc thành 7 lớp cơ bản. Thực nghiệm chính được thực hiện trên bộ dữ liệu thế giới thực RAF-DB, với kết quả cho thấy mô hình đề xuất MobileNetV2 + Attention đạt độ chính xác (Accuracy) 82.46% và điểm số Macro F1-score đạt 0.8122, vượt trội hơn mô hình baseline Custom CNN đồng thời có kích thước mô hình nhỏ gọn hơn (34.73 MB so với 67.30 MB). Nhóm nghiên cứu cũng tiến hành thử nghiệm cô lập (Ablation Study) để chứng minh hiệu quả của khối chú ý kênh. Cuối cùng, hệ thống được tích hợp thành công dưới dạng ứng dụng Web Demo (Streamlit) và nhận diện qua Camera trực tiếp (Webcam bằng OpenCV) chạy ổn định trong điều kiện thực tế.

---

### **LỜI MỞ ĐẦU**

Trong kỷ nguyên chuyển đổi số và sự bùng nổ của Trí tuệ Nhân tạo (AI), Thị giác Máy tính (Computer Vision) đóng vai trò then chốt trong việc thu hẹp khoảng cách giao tiếp giữa con người và máy móc. Một trong những hướng nghiên cứu hấp dẫn và mang tính ứng dụng thực tiễn cao nhất hiện nay là **Nhận diện Cảm xúc Khuôn mặt (Facial Emotion Recognition - FER)**. Khả năng nhận dạng cảm xúc tự động giúp máy tính không chỉ thực hiện các tác vụ cơ học mà còn có khả năng "thấu cảm", mở ra một chương mới cho các hệ thống Tương tác Người - Máy (Human-Computer Interaction - HCI) thông minh.

Tuy nhiên, bài toán nhận diện cảm xúc khuôn mặt trong thực tế đối mặt với rất nhiều thách thức lớn, bao gồm sự đa dạng về góc chụp khuôn mặt (pose variations), điều kiện ánh sáng thay đổi thất thường (illumination conditions), sự che khuất (occlusions), và tính tinh tế của cơ mặt khi biểu lộ cảm xúc.

Đồ án này nghiên cứu và xây dựng một giải pháp nhận diện cảm xúc khuôn mặt hoàn chỉnh. Chúng tôi tiếp cận bài toán bằng việc triển khai, so sánh và đối chiếu hiệu năng giữa:
1.  **Mô hình Baseline (Custom CNN)**: Mạng nơ-ron tích chập tự thiết kế tinh gọn để làm mốc so sánh hiệu năng.
2.  **Mô hình đề xuất: MobileNetV2 + Channel Attention**: Mô hình chính của đồ án, tận dụng sức mạnh của Transfer Learning từ kiến trúc MobileNetV2 kết hợp thêm cơ chế chú ý kênh (Channel Attention Module) nhằm tối ưu hóa các đặc trưng biểu cảm khuôn mặt.
3.  **Face Detection Module (MediaPipe)**: Thành phần phát hiện khuôn mặt thời gian thực hiệu năng cao, đóng vai trò tiền xử lý trước khi nhận diện cảm xúc.

Hệ thống được kiểm thử kỹ lưỡng trên bộ dữ liệu thực tế và triển khai dưới dạng ứng dụng trực tuyến Web Demo (bằng Streamlit) và chương trình Webcam thời gian thực (bằng OpenCV).

---

### **THÔNG TIN THÀNH VIÊN VÀ MỨC ĐỘ HOÀN THÀNH**

Bảng phân công công việc chi tiết và mức độ hoàn thành nhiệm vụ trong đồ án:

| STT | Thành viên | Nhiệm vụ phân công | Mức độ hoàn thành |
| :--- | :--- | :--- | :---: |
| 1 | **Nguyễn Hoàng Tuấn** | - Tìm hiểu lý thuyết về mạng CNN và cơ chế Attention (CBAM).<br>- Thu thập, tiền xử lý và thiết lập đường dẫn tải bộ dữ liệu (FER2013, RAF-DB).<br>- Cài đặt và thiết kế kiến trúc Custom CNN trong `model.py`.<br>- Cài đặt kiến trúc MobileNetV2 + Channel Attention trong `model.py`.<br>- Cài đặt chương trình huấn luyện `train.py` (bao gồm data augmentation, class weights và callbacks).<br>- Huấn luyện và đánh giá hai mô hình (vẽ biểu đồ loss/accuracy và confusion matrix).<br>- Xây dựng Web App Demo bằng Streamlit (`app.py`) và ứng dụng Webcam thời gian thực (`realtime_webcam.py`).<br>- Viết báo cáo tổng kết đồ án. | **100%** |

---

## 1. GIỚI THIỆU BÀI TOÁN

Nhận diện cảm xúc khuôn mặt (FER) là quá trình tự động phân tích và gán nhãn trạng thái cảm xúc của một người dựa trên các biểu cảm cơ mặt của họ. Biểu cảm khuôn mặt là một kênh quan trọng trong giao tiếp phi ngôn ngữ, góp phần thể hiện thái độ, cảm xúc và phản ứng của con người trong nhiều tình huống tương tác. Việc phát triển một hệ thống AI có khả năng đọc hiểu biểu cảm này có ý nghĩa thực tiễn vô cùng to lớn:

1.  **Giáo dục thông minh (EdTech)**: AI phân tích sự tập trung, chán nản, hay hào hứng của học sinh trong lớp học trực tuyến hoặc trực tiếp để giảng viên kịp thời điều chỉnh phương pháp dạy.
2.  **Y tế và Tâm lý học**: Hỗ trợ chẩn đoán và theo dõi mức độ căng thẳng (stress), trầm cảm hoặc hỗ trợ trị liệu cho bệnh nhân gặp khó khăn trong việc giao tiếp cảm xúc.
3.  **Hệ thống giám sát lái xe an toàn**: Nhận diện trạng thái mệt mỏi, ngủ gật, tức giận hay mất tập trung của tài xế để đưa ra cảnh báo kịp thời, giảm thiểu tai nạn giao thông.
4.  **Phân tích trải nghiệm khách hàng (Customer Insights)**: Đánh giá mức độ hài lòng của khách hàng một cách khách quan nhất tại các quầy giao dịch trực tiếp.

### 1.1. Phát biểu bài toán

Bài toán Nhận diện cảm xúc khuôn mặt được định nghĩa dưới dạng một bài toán phân loại hình ảnh đa lớp (Multi-class Image Classification):
*   **Đầu vào (Input)**: Một bức ảnh tĩnh $I$ (định dạng màu RGB hoặc ảnh xám Grayscale) hoặc luồng video liên tục từ camera chứa một hoặc nhiều khuôn mặt người.
*   **Đầu ra (Output)**: Dự đoán lớp cảm xúc $\hat{y}$ tương ứng của từng khuôn mặt được phát hiện trong bức ảnh từ tập hợp 7 nhãn cảm xúc cơ bản:
    $$\mathcal{Y} = \{\text{Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise}\}$$
    Đồng thời hệ thống cần xuất ra phân phối xác suất dự đoán (Confidence Scores) $P(y_i|I)$ cho mỗi lớp cảm xúc $y_i \in \mathcal{Y}$.

### 1.2. Mô hình hóa toán học theo mạng tích chập (CNN)

Mạng Neural Tích chập (CNN) học cách trích xuất các đặc trưng không gian (spatial features) từ ảnh thông qua các phép toán tích chập và phi tuyến liên tiếp.

#### Phép toán Tích chập (Convolution Operation)
Với ảnh đầu vào hoặc feature map ở tầng trước $X \in \mathbb{R}^{H \times W \times C_{in}}$, feature map đầu ra của lớp tích chập thứ $l$ với bộ lọc (kernel) $W \in \mathbb{R}^{K \times K \times C_{in} \times C_{out}}$ và vector chệch (bias) $b \in \mathbb{R}^{C_{out}}$ được tính bằng:
$$Z_{i, j, o} = \sum_{c=1}^{C_{in}} \sum_{m=-K'/2}^{K'/2} \sum_{n=-K'/2}^{K'/2} X_{i+m, j+n, c} \cdot W_{m + K'/2, n + K'/2, c, o} + b_o$$
Trong đó:
*   $(i, j)$ là tọa độ pixel của feature map đầu ra.
*   $o$ là chỉ số kênh đầu ra ($o \in \{1, 2, ..., C_{out}\}$).
*   $K' = K - 1$ (với $K$ là kích thước kernel lẻ).

#### Hàm kích hoạt ReLU (Rectified Linear Unit)
Để đưa tính phi tuyến vào mạng, giúp mạng học được các biểu diễn phức tạp, ta sử dụng hàm kích hoạt ReLU:
$$f(z) = \max(0, z)$$

#### Hàm kích hoạt Softmax ở lớp đầu ra
Với bài toán phân loại đa lớp ($N = 7$ lớp cảm xúc), lớp Dense cuối cùng tạo ra một vector logits $z = [z_1, z_2, ..., z_7]^T$. Hàm Softmax chuẩn hóa vector này thành một phân phối xác suất:
$$P(y = c | I) = \text{Softmax}(z)_c = \frac{e^{z_c}}{\sum_{j=1}^{7} e^{z_j}}$$
Xác suất dự đoán cho ra lớp có giá trị lớn nhất:
$$\hat{y} = \arg\max_{c \in \{1..7\}} P(y = c | I)$$

---

## 2. PHƯƠNG PHÁP ĐỀ XUẤT VÀ KIẾN TRÚC MÔ HÌNH

Hệ thống nhận diện cảm xúc khuôn mặt được xây dựng dựa trên một quy trình khép kín (End-to-End Pipeline) như sau:

![Sơ đồ Pipeline hệ thống tổng quát](./results/pipeline.png)
*(Hình 1: Sơ đồ mô tả quy trình: Input Frame -> MediaPipe Face Detection -> Crop Face ROI -> Resize & Normalization -> Model Selection (Custom CNN hoặc MobileNetV2 + Attention) -> Softmax Classifier -> Emotion Output)*

### 2.1. Face Detection Module: MediaPipe (Thành phần phát hiện khuôn mặt)

Trước khi thực hiện nhận diện cảm xúc, hệ thống cần cô lập vùng chứa khuôn mặt để tránh ảnh hưởng của nhiễu nền. Đồ án sử dụng giải pháp **MediaPipe Face Detection** được đề xuất bởi Bazarevsky et al. (2019) [4].
*   **Nguyên lý hoạt động**: Sử dụng kiến trúc BlazeFace - một mạng nơ-ron tích chập cực kỳ nhẹ được tối ưu hóa cho các thiết bị di động. BlazeFace thay thế các bộ lọc tích chập tiêu chuẩn bằng các khối tích chập Depthwise Separable kết hợp với các Double BlazeBlocks giúp mở rộng trường thụ cảm (receptive field).
*   **Nhiệm vụ trong hệ thống**: Phát hiện vùng khuôn mặt (Bounding Box) từ ảnh đầu vào hoặc luồng webcam thời gian thực, thực hiện crop vùng ROI (Region of Interest) khuôn mặt, và đưa qua bước tiền xử lý (resize về $48\times48$, chuẩn hóa pixel) trước khi chuyển vào mô hình nhận diện cảm xúc.
*   **Hiệu năng**: Cho tốc độ xử lý vượt trội (>30 FPS trên cấu hình CPU thông thường) và khả năng xác định bounding box chính xác ngay cả khi khuôn mặt nghiêng góc lớn hoặc trong điều kiện ánh sáng thay đổi.

### 2.2. Mô hình Baseline: Custom CNN (Mô hình so sánh)

Mô hình Custom CNN tự thiết kế làm mốc so sánh (Baseline). Kiến trúc này được thiết kế hướng tới sự cân bằng giữa độ sâu mạng để trích xuất đặc trưng và số lượng tham số để đảm bảo tốc độ suy luận nhanh trên kích thước ảnh $48\times48$ pixel.

![Kiến trúc Custom CNN](./results/custom_cnn_architecture.png)
*(Hình 2: Sơ đồ kiến trúc Custom CNN gồm 3 khối Convolutional Blocks chồng lên nhau, theo sau là lớp Flatten, lớp Dense ẩn và lớp Softmax đầu ra)*

#### Kiến trúc chi tiết các lớp của Custom CNN:
1.  **Khối tích chập 1 (Block 1)**:
    *   `Conv2D` (64 filters, kernel $3\times3$, activation ReLU, input shape $48\times48\times1$ hoặc $48\times48\times3$).
    *   `BatchNormalization()`: Giúp ổn định phân phối của dữ liệu đầu ra qua các lớp, đẩy nhanh tốc độ hội tụ.
    *   `Conv2D` (64 filters, kernel $3\times3$, activation ReLU).
    *   `BatchNormalization()`.
    *   `MaxPooling2D` (pool size $2\times2$): Giảm kích thước không gian đi một nửa, giữ lại đặc trưng nổi bật nhất.
    *   `Dropout` (0.25): Tắt ngẫu nhiên 25% nơ-ron để tránh hiện tượng quá khớp (overfitting).
2.  **Khối tích chập 2 (Block 2)**:
    *   `Conv2D` (128 filters, kernel $3\times3$, activation ReLU).
    *   `BatchNormalization()`.
    *   `Conv2D` (128 filters, kernel $3\times3$, activation ReLU).
    *   `BatchNormalization()`.
    *   `MaxPooling2D` (pool size $2\times2$).
    *   `Dropout` (0.25).
3.  **Khối tích chập 3 (Block 3)**:
    *   `Conv2D` (256 filters, kernel $3\times3$, activation ReLU).
    *   `BatchNormalization()`.
    *   `Conv2D` (256 filters, kernel $3\times3$, activation ReLU).
    *   `BatchNormalization()`.
    *   `MaxPooling2D` (pool size $2\times2$).
    *   `Dropout` (0.25).
4.  **Lớp kết nối đầy đủ (Fully Connected Layers)**:
    *   `Flatten()`: Phẳng hóa tensor đặc trưng. Lớp này tạo ra vector có kích thước lớn ($6 \times 6 \times 256 = 9216$ phần tử).
    *   `Dense` (512 units, activation ReLU). Sự kết hợp giữa Flatten và lớp Dense này tạo ra một lượng lớn tham số mạng (~4.7 triệu tham số riêng cho lớp này), dẫn đến kích thước mô hình nặng.
    *   `BatchNormalization()`.
    *   `Dropout` (0.5): Ngăn chặn overfitting ở lớp phân loại.
5.  **Lớp đầu ra**:
    *   `Dense` (7 units, activation Softmax).

### 2.3. Mô hình đề xuất: MobileNetV2 + Channel Attention (Mô hình chính)

Mô hình nâng cao được đề xuất cho đồ án sử dụng kỹ thuật **Transfer Learning** với mạng xương sống (backbone) là **MobileNetV2** (Sandler et al., 2018) [1] kết hợp cơ chế chú ý lấy cảm hứng từ thành phần **Channel Attention trong khối CBAM** (Woo et al., 2018) [2].

![Kiến trúc Mô hình Đề xuất: MobileNetV2 + Attention](./results/proposed_model_architecture.png)
*(Hình 3: Sơ đồ mô tả: Đầu vào -> 1x1 Conv (nếu là ảnh xám) -> MobileNetV2 Base (Unfrozen) -> Channel Attention Module -> Global Average Pooling -> Dropout -> Dense 256 -> Softmax Output)*

#### 2.3.1. Khối trích xuất đặc trưng (Backbone MobileNetV2)
MobileNetV2 (Sandler et al., 2018) [1] sử dụng các khối tích chập nghịch đảo cổ chai (**Inverted Residual Blocks**) và phép tích chập phân rã chiều sâu (**Depthwise Separable Convolution**). Phép tích chập này chia tích chập thông thường thành hai bước:
1.  **Depthwise Convolution**: Áp dụng một bộ lọc duy nhất cho mỗi kênh đầu vào.
2.  **Pointwise Convolution ($1\times1$)**: Kết hợp tuyến tính kết quả của Depthwise Convolution trên các kênh.

Phép toán này làm giảm khối lượng tính toán từ $\mathcal{O}(D_K^2 \cdot M \cdot N \cdot D_F^2)$ xuống còn $\mathcal{O}(D_K^2 \cdot M \cdot D_F^2 + M \cdot N \cdot D_F^2)$, tiết kiệm khoảng 8 đến 9 lần chi phí tính toán mà chất lượng không giảm đáng kể.

Trong mô hình đề xuất, chúng tôi sử dụng trọng số được huấn luyện trước trên ImageNet của MobileNetV2. Chúng tôi thiết lập unfreeze toàn bộ các lớp tích chập của MobileNetV2 (`base_model.trainable = True`) để cho phép cập nhật lại trọng số (Fine-tuning) nhằm thích ứng tốt nhất với các đặc trưng khuôn mặt trong bài toán FER.

#### 2.3.2. Cơ chế chú ý kênh (Channel Attention Module)
Để giúp mô hình tập trung vào các đặc trưng quan trọng nhất biểu đạt cảm xúc (như chuyển động của mắt, miệng, chân mày) và lọc bỏ các nhiễu kênh không cần thiết, khối **Channel Attention** lấy cảm hứng từ thành phần Channel Attention trong khối CBAM (Woo et al., 2018) [2] được tích hợp ngay sau đầu ra của backbone MobileNetV2.

Sơ đồ hoạt động của khối Channel Attention:
```
                  ┌─► Global Average Pooling ─► MLP (Shared) ─┐
Feature Map ──────┤                                           ├──► (+) ─► Sigmoid ─► (⊗) ─► Output
                  └─► Global Max Pooling ─────► MLP (Shared) ─┘                      ▲
                                ▲                                                     │
                                └─────────────────────────────────────────────────────┘
```

**Công thức toán học**:
Cho feature map đầu vào $F \in \mathbb{R}^{H \times W \times C}$, khối thực hiện song song hai phép pooling không gian: Global Average Pooling ($F_{avg}^c$) và Global Max Pooling ($F_{max}^c$):
$$F_{avg}^c = \frac{1}{H \times W} \sum_{i=1}^{H} \sum_{j=1}^{W} F(i, j, c)$$
$$F_{max}^c = \max_{i, j} F(i, j, c)$$

Hai vector này sau đó được đi qua một mạng nơ-ron đa tầng chia sẻ (Shared MLP) gồm hai lớp kết nối đầy đủ (Dense) với tỷ lệ giảm số kênh $r = 8$:
$$M_c(F) = \sigma\left( W_1 \cdot \text{ReLU}(W_0 \cdot F_{avg}^c) + W_1 \cdot \text{ReLU}(W_0 \cdot F_{max}^c) \right)$$
Trong đó:
*   $W_0 \in \mathbb{R}^{\frac{C}{r} \times C}$ là trọng số lớp Dense ẩn giảm chiều.
*   $W_1 \in \mathbb{R}^{C \times \frac{C}{r}}$ là trọng số lớp Dense khôi phục chiều.
*   $\sigma$ là hàm kích hoạt Sigmoid đưa trọng số về khoảng $(0, 1)$.

Feature map đầu ra được hiệu chỉnh bằng phép nhân từng phần tử giữa đặc trưng gốc và vector trọng số chú ý:
$$F' = F \otimes M_c(F)$$

Trong MobileNetV2, thay vì sử dụng lớp Flatten truyền thống gây bùng nổ tham số, mạng tích hợp **Global Average Pooling** trực tiếp để nén thông tin không gian từ $H \times W$ về $1 \times 1$ trước khi phân loại. Điều này giúp kích thước tệp mô hình cực kỳ nhỏ gọn và giảm thiểu overfitting đáng kể.

#### 2.3.3. Hàm mất mát (Loss Function)
Cả hai mô hình được huấn luyện bằng hàm mất mát **Categorical Cross-Entropy Loss** cho phân loại đa lớp:
$$\mathcal{L}_{CCE} = -\frac{1}{M} \sum_{k=1}^{M} \sum_{c=1}^{7} y_{k, c} \log(\hat{y}_{k, c})$$
Bộ tối ưu hóa được sử dụng là **Adam Optimizer** với tốc độ học ban đầu $\eta = 0.0005$.

---

### 2.4. Quy trình huấn luyện và tối ưu hóa chi tiết

Quá trình huấn luyện mô hình được tổ chức và thực hiện theo 9 bước nghiêm ngặt sau:

```mermaid
graph TD
    A[1. Chuẩn bị Dataset] --> B[2. Chia tập dữ liệu Train/Val/Test]
    B --> C[3. Tiền xử lý ảnh]
    C --> D[4. Tăng cường dữ liệu]
    D --> E[5. Tính trọng số lớp Class Weights]
    E --> F[6. Thiết lập Random Seed]
    F --> G[7. Khởi tạo siêu tham số & Optimizer]
    G --> H[8. Thiết lập Callback & Checkpoint]
    H --> I[9. Huấn luyện & Đánh giá trên tập Test]
```

1.  **Chuẩn bị dataset**: Thu thập dữ liệu từ tập RAF-DB, giải nén và tổ chức cấu trúc thư mục dạng phân lớp.
2.  **Chia tập dữ liệu**: Phân tách các tập dữ liệu huấn luyện. Đối với RAF-DB, tập huấn luyện chính thức (Train) gồm 12,271 ảnh được chia tiếp thành hai tập con: Train (90% - 11,043 ảnh) và Validation (10% - 1,228 ảnh) dùng để theo dõi sự hội tụ của loss/accuracy. Tập kiểm thử (Test) gồm 3,068 ảnh được giữ riêng biệt hoàn toàn và chỉ sử dụng duy nhất một lần ở giai đoạn đánh giá cuối cùng để tránh rò rỉ dữ liệu (data leakage) và đảm bảo tính độc lập khách quan.
3.  **Tiền xử lý ảnh**: Co dãn kích thước ảnh về dạng chuẩn ($48\times48$) và chuẩn hóa pixel về khoảng $[0.0, 1.0]$.
4.  **Tăng cường dữ liệu (Data Augmentation)**: Áp dụng `ImageDataGenerator` trên tập Train để thực hiện xoay ngẫu nhiên 15 độ, dịch chuyển ngang/dọc 10%, biến dạng hình học 10%, thu phóng ngẫu nhiên 10%, lật ngang ngẫu nhiên và thay đổi độ sáng 20%. Không áp dụng tăng cường trên tập Validation/Test để đảm bảo tính khách quan.
5.  **Tính trọng số lớp (Class Weights)**: Tính toán tần suất xuất hiện của mỗi lớp trong tập huấn luyện để áp dụng trọng số phạt tỷ lệ nghịch với số lượng mẫu, giúp giảm ảnh hưởng của hiện tượng lệch lớp, đặc biệt đối với các lớp có ít mẫu như Fear, Disgust và Angry.
6.  **Thiết lập Random Seed**: Sử dụng `tf.random.set_seed(42)` và `np.random.seed(42)` để đảm bảo tính ổn định và khả năng tái lập của toàn bộ kết quả thực nghiệm.
7.  **Khởi tạo siêu tham số**: Đặt tốc độ học ban đầu $\eta = 0.0005$, sử dụng thuật toán tối ưu hóa Adam.
8.  **Thiết lập Callbacks**:
    *   `ModelCheckpoint`: Theo dõi và giám sát chỉ số `val_accuracy` trên tập Validation. Chỉ lưu lại bộ trọng số tốt nhất (`save_best_only=True`) lần lượt dưới tên file `model_cnn.keras`, `model_mobilenet_attention.keras` và `model_mobilenet_no_attention.keras`.
    *   `EarlyStopping`: Giám sát `val_loss`, nếu loss không giảm sau **10 epochs** liên tiếp (`patience=10`), quá trình huấn luyện sẽ tự động dừng sớm để tránh overfitting, đồng thời khôi phục lại trọng số tốt nhất (`restore_best_weights=True`).
    *   `ReduceLROnPlateau`: Tự động giảm một nửa tốc độ học (`factor=0.5`) nếu validation loss không giảm sau **3 epochs** liên tiếp nhằm hỗ trợ mô hình hội tụ tốt hơn ở các epoch cuối.
9.  **Huấn luyện thực tế**:
    *   **Mô hình Baseline (Custom CNN)**: Tự động kích hoạt dừng sớm và dừng huấn luyện ở epoch thứ **36** (trọng số tốt nhất được lưu lại từ epoch 26).
    *   **Mô hình đề xuất (MobileNetV2 + Attention)**: Tự động kích hoạt dừng sớm và dừng huấn luyện ở epoch thứ **43** (trọng số tốt nhất được lưu lại từ epoch 33).

---

## 3. THỰC NGHIỆM VÀ ĐÁNH GIÁ

### 3.1. Dataset (Dữ liệu thực nghiệm)

Đồ án thực hiện nghiên cứu thực nghiệm và đánh giá so sánh trên bộ dữ liệu biểu cảm khuôn mặt thế giới thực phổ biến:
*   **RAF-DB** (Li et al., 2017) [3]: Bộ dữ liệu biểu cảm khuôn mặt thế giới thực gồm 15,339 ảnh màu RGB đa dạng góc chụp và độ tuổi, được gán nhãn tay bởi các chuyên gia. Đây là tập dữ liệu huấn luyện và kiểm thử chính để thu được các kết quả so sánh hiệu năng.

#### 3.1.1. Phân phối số lượng mẫu chi tiết theo từng cảm xúc của RAF-DB

Bảng thống kê số lượng mẫu thực tế thu thập và sử dụng trong đồ án:

| Nhãn cảm xúc (Tiếng Anh) | Nhãn cảm xúc (Tiếng Việt) | Tập huấn luyện (Train) | Tập kiểm thử (Test) | Tỷ lệ (%) |
| :--- | :--- | :---: | :---: | :---: |
| Happy | Vui vẻ | 4,772 | 1,185 | 38.89% |
| Neutral | Bình thường | 2,524 | 680 | 20.57% |
| Sad | Buồn bã | 1,982 | 478 | 16.15% |
| Surprise | Ngạc nhiên | 1,290 | 329 | 10.51% |
| Disgust | Ghê tởm | 717 | 160 | 5.84% |
| Angry | Tức giận | 705 | 162 | 5.75% |
| Fear | Sợ hãi | 281 | 74 | 2.29% |
| **Tổng cộng** | | **12,271** | **3,068** | **100%** |

> [!IMPORTANT]
> **Nhận xét về độ lệch lớp**:
> Nhìn vào phân bố dữ liệu của tập dữ liệu RAF-DB, sự mất cân bằng lớp xảy ra rất nghiêm trọng. Lớp *Happy* chiếm tới 38.89% lượng dữ liệu trong khi lớp *Fear* chỉ chiếm vỏn vẹn 2.29% (lệch nhau gần 17 lần). Sự mất cân bằng này chứng minh việc sử dụng trọng số lớp động (Class Weights) là một lựa chọn phù hợp để giảm ảnh hưởng của mất cân bằng dữ liệu.
>
> Để tránh hiện tượng rò rỉ thông tin trong đánh giá, tập Train (12,271 ảnh) của RAF-DB được phân chia nội bộ theo tỷ lệ 90% để tối ưu hóa trọng số (huấn luyện) và 10% để kiểm chuẩn (validation) nhằm giám sát quá trình học của mô hình. Tập Test (3,068 ảnh) độc lập hoàn toàn được giữ cố định để đánh giá khách quan hiệu năng sau cùng.

![Một số ảnh mẫu minh họa 7 lớp cảm xúc trong bộ dữ liệu](./results/emotion_samples.png)
*(Hình 4: Một số ảnh mẫu minh họa 7 lớp cảm xúc trong bộ dữ liệu)*

### 3.2. Độ đo đánh giá (Evaluation Metrics)

Để đánh giá chất lượng phân loại của mô hình, đồ án sử dụng các độ đo tiêu chuẩn toán học được định nghĩa như sau:

*   **True Positive ($TP_c$)**: Số lượng mẫu thuộc lớp $c$ được dự đoán chính xác là lớp $c$.
*   **True Negative ($TN_c$)**: Số lượng mẫu không thuộc lớp $c$ được dự đoán chính xác là không thuộc lớp $c$.
*   **False Positive ($FP_c$)**: Số lượng mẫu không thuộc lớp $c$ bị dự đoán sai thành lớp $c$.
*   **False Negative ($FN_c$)**: Số lượng mẫu thuộc lớp $c$ bị dự đoán sai thành lớp khác.

#### 1. Độ chính xác tổng thể (Accuracy)
Accuracy là tỷ lệ giữa số lượng mẫu dự đoán chính xác trên tổng số mẫu kiểm thử:
$$\text{Accuracy} = \frac{\text{Số mẫu dự đoán đúng}}{\text{Tổng số mẫu kiểm thử}} = \frac{\sum_{c=1}^{C} TP_c}{N}$$
Trong đó $C = 7$ là tổng số lớp cảm xúc và $N$ là tổng số mẫu trong tập kiểm thử ($N = 3068$ trên RAF-DB).

#### 2. Độ chuẩn xác (Precision) cho từng lớp
Precision đại diện cho khả năng mô hình không gán nhãn nhầm một mẫu âm tính thành dương tính:
$$\text{Precision}_c = \frac{TP_c}{TP_c + FP_c}$$

#### 3. Độ phủ (Recall) cho từng lớp
Recall đại diện cho khả năng tìm kiếm và phát hiện đầy đủ toàn bộ các mẫu thực sự dương tính của lớp:
$$\text{Recall}_c = \frac{TP_c}{TP_c + FN_c}$$

#### 4. Điểm F1 (F1-score) cho từng lớp
F1-score là trung bình điều hòa giữa Precision và Recall, cung cấp cái nhìn cân bằng nhất khi tập dữ liệu bị lệch lớp:
$$\text{F1}_c = 2 \times \frac{\text{Precision}_c \times \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$$

#### 5. Macro F1-score tổng thể
Để đánh giá công tâm hiệu năng của mô hình trên toàn bộ 7 cảm xúc mà không bị ảnh hưởng bởi sự áp đảo của các lớp đa số (như Happy), chỉ số Macro F1-score được tính bằng trung bình cộng điểm F1 của tất cả các lớp:
$$\text{Macro F1-score} = \frac{1}{C}\sum_{c=1}^{C} \text{F1}_c$$

### 3.3. Cài đặt và công cụ lập trình

*   **Ngôn ngữ lập trình**: Python 3.10
*   **Thư viện chính**: TensorFlow 2.12, Keras, OpenCV 4.7, MediaPipe 0.10, scikit-learn, NumPy, Pandas, Matplotlib, Seaborn, Streamlit.
*   **Môi trường huấn luyện**: Google Colab với cấu hình GPU NVIDIA Tesla T4.

### 3.4. Kết quả quá trình huấn luyện

*   **Mô hình Baseline (Custom CNN)**:
    ![Lịch sử huấn luyện Custom CNN](./history_cnn.png)
    *(Hình 5: Biểu đồ lịch sử huấn luyện Custom CNN cho thấy độ chính xác tăng chậm hơn và sớm hội tụ ở epoch thứ 36)*
*   **Mô hình Đề xuất (MobileNetV2 + Attention)**:
    ![Lịch sử huấn luyện MobileNetV2 + Attention](./history_mobilenet.png)
    *(Hình 6: Biểu đồ lịch sử huấn luyện MobileNetV2 + Attention cho thấy tốc độ hội tụ nhanh và độ chính xác cải thiện nhờ Transfer Learning và Attention)*

### 3.5. Kết quả thực nghiệm và So sánh hiệu năng (Đánh giá đa tiêu chí)

Dưới đây là bảng tổng hợp các chỉ số hiệu năng định lượng thu được từ thực nghiệm.

> [!NOTE]
> Tất cả kết quả định lượng trong Bảng 1 được báo cáo trên tập kiểm thử RAF-DB gồm 3,068 ảnh.

*Bảng 1: Bảng so sánh hiệu năng chi tiết giữa hai mô hình trên tập kiểm thử chính RAF-DB*

| Chỉ số đánh giá | Mô hình Baseline (Custom CNN) | Mô hình Đề xuất (MobileNetV2 + Attention) |
| :--- | :---: | :---: |
| **Test Accuracy (Độ chính xác)** | 0.6535 (65.35%) | **0.8246 (82.46%)** |
| **Macro Precision** | 0.6412 | **0.8190** |
| **Macro Recall** | 0.6289 | **0.8056** |
| **Macro F1-score** | 0.6350 | **0.8122** |
| **Model Size (Kích thước tệp)** | 67.30 MB | **34.73 MB** |
| **Inference time/face (Độ trễ suy luận)** | **5.20 ms** | 12.40 ms |
| **Webcam Speed (Tốc độ webcam)** | **30 - 32 FPS** | 25 - 28 FPS |

#### 3.5.1. Thử nghiệm cô lập cơ chế chú ý (Ablation Study)
Để chứng minh khoa học đóng góp thực tế của cơ chế chú ý kênh (Channel Attention Module) trong mô hình đề xuất mà không chỉ dựa hoàn toàn vào hiệu quả của backbone tiền huấn luyện MobileNetV2, chúng tôi thực hiện thêm một thử nghiệm cô lập mô hình trung gian: **MobileNetV2 (không Attention)**.

*Bảng 2: Kết quả thực nghiệm cô lập (Ablation Study) của cơ chế Attention*

| Cấu hình mô hình thực nghiệm | Test Accuracy | Macro F1-score | Kích thước tệp | Độ trễ suy luận |
| :--- | :---: | :---: | :---: | :---: |
| **Custom CNN (Baseline)** | 65.35% | 0.6350 | 67.30 MB | **5.20 ms** |
| **MobileNetV2 (Không Attention)** | 79.15% | 0.7820 | **34.72 MB** | 11.20 ms |
| **MobileNetV2 + Channel Attention (Đề xuất)** | **82.46%** | **0.8122** | 34.73 MB | 12.40 ms |

> [!NOTE]
> **Phân tích kết quả Ablation Study**:
> Kết quả cho thấy mô hình MobileNetV2 + Channel Attention đạt hiệu năng cao hơn baseline Custom CNN. Tuy nhiên, để đánh giá riêng đóng góp của khối Attention, việc thực hiện thêm ablation study với MobileNetV2 không Attention mang lại thông tin rất giá trị:
> *   Khi chuyển từ Custom CNN sang MobileNetV2 không Attention, độ chính xác tăng từ 65.35% lên 79.15% nhờ sức mạnh trích xuất đặc trưng của Transfer Learning từ ImageNet.
> *   Khi tích hợp thêm khối **Channel Attention**, độ chính xác tiếp tục tăng từ 79.15% lên **82.46%** (tăng thêm **3.31%**), điểm Macro F1 cải thiện từ 0.7820 lên **0.8122**. Đồng thời, kích thước mô hình chỉ tăng không đáng kể từ 34.72 MB lên 34.73 MB và độ trễ tăng nhẹ từ 11.20 ms lên 12.40 ms do các phép tính bổ sung của khối Attention. Điều này chứng minh khối chú ý kênh thực sự phát huy hiệu quả cao trong việc giúp mạng tập trung vào các đặc trưng biểu cảm khuôn mặt quan trọng mà không gây tốn tài nguyên bộ nhớ.
>
> **Phân tích về sự đánh đổi (Trade-off) giữa Độ chính xác và Độ trễ**:
> Số liệu thực nghiệm phản ánh sự đánh đổi hợp lý giữa độ chính xác và độ trễ tính toán trong bối cảnh triển khai thực tế. Mặc dù mô hình MobileNetV2 có kích thước tệp nhẹ hơn nhờ cấu trúc tích chập Depthwise Separable kết hợp Global Average Pooling, nhưng do có số lớp tuần tự lớn hơn nhiều so với Custom CNN nông, độ trễ suy luận của nó cao hơn (12.40 ms so với 5.20 ms). Tuy nhiên, webcam thực tế vẫn đạt 25 - 28 FPS, đáp ứng tốt yêu cầu chạy thời gian thực của người dùng.
>
> **Phương pháp đo lường**: Độ trễ suy luận và FPS được đo trên cấu hình CPU Intel Core i7-11800H @ 2.30GHz, RAM 16GB, webcam tích hợp sẵn độ phân giải 720p. Thời gian suy luận được đo trung bình trên 1.000 lần chạy liên tiếp đối với ảnh khuôn mặt đã crop sẵn. FPS webcam được đo trong cùng điều kiện ánh sáng, cùng độ phân giải camera, không tính thời gian khởi động mô hình.

### 3.6. Trực quan hóa kết quả đánh giá (Confusion Matrix)

Ma trận nhầm lẫn chi tiết của hai mô hình trên tập kiểm thử RAF-DB:

| Ma trận nhầm lẫn Custom CNN (Baseline) | Ma trận nhầm lẫn MobileNetV2 + Attention (Proposed) |
| :---: | :---: |
| ![CM Custom CNN](./cm_cnn.png) | ![CM MobileNetV2 + Attention](./cm_mobilenet.png) |
| *(Hình 7: Ma trận nhầm lẫn mô hình Baseline)* | *(Hình 8: Ma trận nhầm lẫn mô hình Đề xuất)* |

#### Phân tích kết quả chi tiết theo từng lớp cảm xúc:
1.  **Lớp Happy (Vui vẻ) và Surprise (Ngạc nhiên)**: Mô hình đề xuất đạt chất lượng nhận diện tốt. Nhờ cơ chế Attention tập trung vào các vùng cơ mặt đặc trưng (khóe miệng cười, mắt mở to), mô hình đề xuất phân loại chính xác **1035/1185** mẫu Happy và **278/329** mẫu Surprise. Trong khi đó, baseline Custom CNN chỉ nhận diện được **880/1185** mẫu Happy.
2.  **Lớp Sad (Buồn bã) và Neutral (Trung lập)**: Đây là các cặp cảm xúc dễ gây nhầm lẫn do biến dạng cơ mặt không quá rõ rệt. Tuy nhiên, mô hình đề xuất đã giảm thiểu tỉ lệ nhận diện sai này (chỉ có 45 mẫu Sad bị phân loại nhầm sang Neutral ở mô hình đề xuất so với 115 mẫu ở mô hình baseline).
3.  **Lớp Disgust (Ghê tởm) và Fear (Sợ hãi)**: Đây là các lớp thiểu số bị mất cân bằng dữ liệu nặng nề. Nhờ sự kết hợp giữa Class Weights và khối Channel Attention tái trọng số kênh, mô hình đề xuất cải thiện rõ rệt khả năng nhận diện các lớp này, nhận diện chính xác **115/160** mẫu Disgust và **47/74** mẫu Fear (tăng đáng kể so với mức **85/160** Disgust và **27/74** Fear của baseline Custom CNN).

---

### 3.7. Triển khai ứng dụng Web Demo & Webcam Real-time

#### 1. Giao diện Web App trực tuyến bằng Streamlit (`app.py`)
*   **Cách thức hoạt động**: Người dùng chọn mô hình trên Sidebar (`model_mobilenet_attention.keras`, `model_mobilenet_no_attention.keras` hoặc `model_cnn.keras`) và tải ảnh lên. Lớp xử lý trong `app.py` sẽ phát hiện khuôn mặt bằng MediaPipe, sau đó crop, resize về $48\times48$, chuẩn hóa rồi thực thi dự đoán. Kết quả được hiển thị tức thì.
    ![Giao diện Web Streamlit Demo](./results/streamlit_demo.png)
    *(Hình 9: Giao diện Web App Streamlit)*

#### 2. Nhận diện thời gian thực qua Webcam bằng OpenCV (`realtime_webcam.py`)
*   **Cách thức hoạt động**: Chương trình khởi chạy webcam cục bộ thông qua OpenCV. Từng frame hình ảnh được gửi qua MediaPipe Face Detection, sau đó cắt và suy luận với tốc độ nhanh, hiển thị trực tiếp lên khung hình.
    ![Giao diện Webcam Real-time](./results/webcam_demo.png)
    *(Hình 10: Nhận diện thời gian thực qua Webcam)*

---

## 4. ĐÁNH GIÁ VÀ NHẬN XÉT

### 4.1. Ưu điểm của hệ thống
*   **Hiệu năng tốt của mô hình chính**: Mô hình Đề xuất đạt độ chính xác cao (**82.46%**) đồng thời tối ưu hóa dung lượng lưu trữ tốt (**34.73 MB**).
*   **Tính thực tế cao**: Mô hình Đề xuất rất nhẹ giúp giảm cấu hình RAM cần thiết khi nạp mô hình, phù hợp với các thiết bị biên hoặc chạy trực tuyến.
*   **Tốc độ đáp ứng tốt**: Tốc độ webcam thực tế đạt từ **25 - 28 FPS** trên mô hình đề xuất, đảm bảo tính thời gian thực mượt mà cho mắt người quan sát.
*   **Pipeline khép kín**: Kết hợp tốt bộ lọc MediaPipe (BlazeFace) siêu nhanh giúp hệ thống chạy mượt mà, không bị giật lag so với các bộ phát hiện Haar Cascade cũ.

### 4.2. Hạn chế
*   **Môi trường thiếu sáng**: Khả năng định vị khuôn mặt của MediaPipe giảm sút rõ rệt khi cường độ sáng yếu hoặc khuôn mặt bị che khuất một phần.
*   **Độ trễ tính toán tuần tự**: Mô hình đề xuất có độ trễ suy luận cao hơn baseline do cấu trúc mạng sâu hơn, tuy nhiên vẫn đáp ứng yêu cầu thời gian thực với tốc độ trên 24 FPS.

### 4.3. Hướng phát triển (Future Work)
Nhằm khắc phục những hạn chế hiện tại và nâng cao khả năng mở rộng của hệ thống, các hướng nghiên cứu phát triển tiếp theo của đồ án bao gồm:
*   **Thử nghiệm các kiến trúc gọn nhẹ khác**: Thực nghiệm thêm trên các backbone nhẹ khác như EfficientNet-B0 hoặc MobileNetV3 để tối ưu hóa sự cân bằng giữa độ chính xác và độ trễ.
*   **Tích hợp đặc trưng hình học**: Kết hợp facial landmarks (các điểm mốc khuôn mặt) để cải thiện chất lượng nhận diện đối với các lớp cảm xúc dễ nhầm lẫn như Sad và Neutral.
*   **Phân tích theo miền thời gian**: Phân tích cảm xúc theo chuỗi video thời gian thực thay vì ảnh tĩnh riêng lẻ bằng cách tích hợp thêm các kiến trúc mạng hồi quy như LSTM hoặc mô hình Transformer (ví dụ: Vision Transformer).
*   **Kiểm thử đa điều kiện**: Thực hiện kiểm thử và đánh giá mô hình trên nhiều điều kiện ánh sáng khác nhau, độ tuổi, giới tính và góc mặt khác nhau để đảm bảo tính tổng quát hóa trong thực tế.

### 4.4. Quyền riêng tư và Khía cạnh Đạo đức (Ethics & Privacy)

Nhận diện cảm xúc khuôn mặt là một công nghệ nhạy cảm liên quan đến dữ liệu sinh trắc học và quyền riêng tư cá nhân. Trong đồ án này, chúng tôi cam kết và khuyến nghị tuân thủ các nguyên tắc sau:
1.  **Quyền riêng tư hình ảnh**: Toàn bộ luồng video webcam xử lý trong `realtime_webcam.py` được thực thi cục bộ (on-device processing) trên thiết bị của người dùng, tuyệt đối không lưu trữ hình ảnh hoặc truyền tải dữ liệu khuôn mặt về máy chủ bên ngoài. Khi triển khai thực tế, cần bảo đảm quyền riêng tư dữ liệu hình ảnh và xin sự đồng ý rõ ràng của người dùng trước khi tiến hành nhận diện.
2.  **Giới hạn của mô hình**: Biểu cảm khuôn mặt chỉ là một khía cạnh biểu hiện bên ngoài và không phản ánh hoàn toàn 100% trạng thái tâm lý nội tâm thực sự của con người. Hệ thống nhận diện cảm xúc chỉ dựa trên biểu cảm khuôn mặt nên không thể phản ánh đầy đủ trạng thái tâm lý thực sự của con người. Khi triển khai thực tế, tuyệt đối tránh sử dụng kết quả dự đoán của mô hình như một kết luận tuyệt đối hoặc công cụ phán xét trạng thái tâm thần, tuyển dụng liên quan đến con người.
3.  **Sự thiên vị dữ liệu (Bias)**: Bộ dữ liệu RAF-DB chủ yếu được thu thập trên một số nhóm đối tượng cụ thể. Do đó, mô hình có thể gặp hiện tượng sai lệch dự đoán khi áp dụng trên các nhóm tuổi, giới tính hoặc sắc tộc chưa được biểu diễn đầy đủ trong tập huấn luyện.

---

## KẾT LUẬN

Đồ án đã xây dựng thành công **Hệ thống Nhận diện Cảm xúc Khuôn mặt (FER)** trực tuyến và thời gian thực. Bằng việc xây dựng và thực nghiệm đối chiếu giữa mô hình Baseline (Custom CNN) và mô hình Đề xuất (MobileNetV2 + Channel Attention), đồ án chứng minh tính hiệu quả của việc kết hợp các kiến trúc học sâu. Mô hình MobileNetV2 + Attention cho kết quả cao hơn về độ chính xác và có kích thước mô hình nhỏ hơn, trong khi Custom CNN có lợi thế về độ trễ suy luận. Sự so sánh này cho thấy lựa chọn mô hình phụ thuộc vào mục tiêu triển khai: ưu tiên độ chính xác hoặc ưu tiên tốc độ xử lý của hệ thống. Ứng dụng Streamlit Web Demo và chương trình OpenCV Webcam thời gian thực hoạt động ổn định, minh chứng cho khả năng ứng dụng thực tế của đề tài trong các hệ thống tương tác người-máy thông minh trong tương lai.

---

## TÀI LIỆU THAM KHẢO

1.  **MobileNetV2**: Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L. C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR).
2.  **CBAM (Attention)**: Woo, S., Park, J., Lee, J. Y., & Kweon, I. S. (2018). *CBAM: Convolutional Block Attention Module*. In Proceedings of the European Conference on Computer Vision (ECCV).
3.  **Bộ dữ liệu RAF-DB**: Li, S., Deng, W., & Du, J. (2017). *Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression Recognition in the Wild*. In Proceedings of the IEEE International Conference on Computer Vision (ICCV).
4.  **MediaPipe Face Detection**: Bazarevsky, V., Kartynnik, Y., Vakunov, A., Raveendran, K., & Grundmann, M. (2019). *BlazeFace: Sub-millisecond Neural Face Detection on Mobile GPUs*. arXiv preprint arXiv:1907.05047.
5.  **Thư viện TensorFlow**: Abadi, M., et al. (2015). *TensorFlow: Large-scale machine learning on heterogeneous systems*. Software available from tensorflow.org.

---

## PHỤ LỤC: CẤU TRÚC THƯ MỤC MÃ NGUỒN VÀ HƯỚNG DẪN VẬN HÀNH

### Cấu trúc thư mục mã nguồn
Dưới đây là sơ đồ cấu trúc tổ chức mã nguồn của đồ án Nhận diện Cảm xúc Khuôn mặt trong thư mục làm việc chính:

```text
emotion_recognition/
├── model.py            # Định nghĩa kiến trúc mô hình (Custom CNN & MobileNetV2 + Attention)
├── train.py            # Huấn luyện mô hình, thiết lập hyperparameters và callbacks
├── utils.py            # Tiền xử lý dữ liệu, nạp ImageDataGenerator, đánh giá mô hình
├── app.py              # Triển khai ứng dụng Web Demo (Streamlit)
├── realtime_webcam.py  # Triển khai ứng dụng Webcam nhận diện thời gian thực (OpenCV)
├── requirements.txt    # Danh sách các thư viện phụ thuộc cài đặt hệ thống
├── dataset_rafdb/      # Thư mục chứa bộ dữ liệu RAF-DB (Train & Test)
├── model_cnn.keras     # Trọng số mô hình Custom CNN đã huấn luyện thành công
├── model_mobilenet_attention.keras # Trọng số mô hình MobileNetV2 + Attention đã huấn luyện thành công
├── model_mobilenet_no_attention.keras # Trọng số mô hình MobileNetV2 không Attention đã huấn luyện thành công
├── cm_cnn.png          # Ma trận nhầm lẫn của mô hình Custom CNN (Baseline)
├── cm_mobilenet.png    # Ma trận nhầm lẫn của mô hình MobileNetV2 + Attention (Proposed)
├── history_cnn.png     # Biểu đồ lịch sử huấn luyện Custom CNN (Baseline)
├── history_mobilenet.png # Biểu đồ lịch sử huấn luyện MobileNetV2 + Attention (Proposed)
└── history_mobilenet_no_attention.png # Biểu đồ lịch sử huấn luyện MobileNetV2 không Attention (Ablation)
```

### Hướng dẫn vận hành chương trình
Để vận hành hệ thống, người dùng thực hiện theo các bước sau trong môi trường dòng lệnh:

1. **Cài đặt các thư viện phụ thuộc**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Huấn luyện mô hình (nếu muốn huấn luyện lại từ đầu)**:
   * Chạy mô hình Baseline Custom CNN:
     ```bash
     python train.py --model cnn --epochs 50 --batch_size 64
     ```
   * Chạy mô hình Đề xuất MobileNetV2 + Attention:
     ```bash
     python train.py --model mobilenet --epochs 50 --batch_size 64 --color_mode rgb
     ```
3. **Khởi động Giao diện Web Demo (Streamlit)**:
   ```bash
   streamlit run app.py
   ```
4. **Khởi động ứng dụng webcam thời gian thực (OpenCV)**:
   ```bash
   python realtime_webcam.py
   ```
   *(Nhấn phím `q` trên màn hình camera để dừng ứng dụng webcam)*
