import streamlit as st
import cv2
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
import os
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Facial Emotion Recognition", page_icon="🎭", layout="wide")

# Định nghĩa các nhãn cảm xúc
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

@st.cache_resource
def load_emotion_model(model_path='model_mobilenet_attention.keras'):
    if not os.path.exists(model_path):
        return None
    model = load_model(model_path, compile=False)
    return model

def predict_emotion(face_img_rgb, model):
    """
    Tiền xử lý ảnh khuôn mặt (đầu vào là RGB) và trả về xác suất.
    """
    target_w, target_h = model.input_shape[1], model.input_shape[2]
    channels = model.input_shape[3]
    
    # Resize
    roi = cv2.resize(face_img_rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
    
    # Xử lý màu sắc dựa vào input_shape
    if channels == 1:
        roi = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        roi = np.expand_dims(roi, axis=-1)
    
    # Chuẩn hóa
    roi = roi.astype('float') / 255.0
    roi = np.expand_dims(roi, axis=0)
    
    # Dự đoán
    preds = model.predict(roi, verbose=0)[0]
    return preds

def main():
    st.title("🎭 Nhận diện Cảm xúc Khuôn mặt (FER)")
    st.write("Upload một bức ảnh chứa khuôn mặt, hệ thống AI sẽ phát hiện khuôn mặt và dự đoán cảm xúc của từng người.")

    # Sidebar cho tùy chọn mô hình
    st.sidebar.title("Cài đặt")
    model_choice = st.sidebar.selectbox(
        "Chọn mô hình đã huấn luyện:",
        ("model_mobilenet_attention.keras", "model_mobilenet_no_attention.keras", "model_cnn.keras")
    )
    
    model = load_emotion_model(model_choice)
    if model is None:
        st.sidebar.error(f"Không tìm thấy file `{model_choice}`. Vui lòng train mô hình trước hoặc kiểm tra lại tên file.")
        st.warning("Vui lòng huấn luyện mô hình bằng cách chạy file `train.py` trước khi sử dụng giao diện này.")
        return
    else:
        st.sidebar.success("Mô hình đã sẵn sàng!")
        st.sidebar.info(f"Mô hình đang chạy với ảnh: {model.input_shape[1]}x{model.input_shape[2]}, {model.input_shape[3]} kênh màu.")

    uploaded_file = st.file_uploader("Chọn một ảnh...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Đọc ảnh upload
        image = Image.open(uploaded_file)
        img_array = np.array(image.convert('RGB'))
        
        # Tạo bản copy để vẽ bounding box
        img_draw = img_array.copy()
        
        # Khởi tạo Face detector của MediaPipe
        try:
            import mediapipe as mp
            mp_face_detection = mp.solutions.face_detection
        except AttributeError:
            import mediapipe.python.solutions.face_detection as mp_face_detection
        
        faces_data = [] # Lưu trữ tọa độ khuôn mặt
        
        with mp_face_detection.FaceDetection(
            model_selection=1, # model 1 tốt hơn cho ảnh tĩnh, phân giải cao
            min_detection_confidence=0.5) as face_detection:
            
            results = face_detection.process(img_array)
            
            if results.detections:
                for detection in results.detections:
                    bboxC = detection.location_data.relative_bounding_box
                    ih, iw, _ = img_array.shape
                    x, y, w, h = int(bboxC.xmin * iw), int(bboxC.ymin * ih), \
                                 int(bboxC.width * iw), int(bboxC.height * ih)
                    
                    # Cân chỉnh toạ độ
                    x = max(0, x)
                    y = max(0, y)
                    w = min(iw - x, w)
                    h = min(ih - y, h)
                    
                    if w > 0 and h > 0:
                        faces_data.append((x, y, w, h))

        st.subheader(f"Đã phát hiện {len(faces_data)} khuôn mặt")
        
        if len(faces_data) == 0:
            st.error("Không phát hiện được khuôn mặt nào trong ảnh!")
            st.image(image, caption='Ảnh gốc', use_container_width=True)
            return

        # Duyệt qua từng khuôn mặt
        for idx, (x, y, w, h) in enumerate(faces_data):
            # Cắt ảnh khuôn mặt (Ảnh RGB gốc)
            face_roi_rgb = img_array[y:y+h, x:x+w]
            
            # Dự đoán
            preds = predict_emotion(face_roi_rgb, model)
            label_idx = np.argmax(preds)
            label = EMOTIONS[label_idx]
            prob = preds[label_idx]
            
            # Vẽ hình chữ nhật và label lên ảnh
            color = (0, 255, 0) # Xanh lá
            cv2.rectangle(img_draw, (x, y), (x+w, y+h), color, 3)
            cv2.putText(img_draw, f"{label}: {prob:.2f}", (x, max(10, y - 10)), 
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.5, w/100), color, 2)
            
            # Hiển thị thông tin chi tiết từng khuôn mặt ở dưới
            col1, col2 = st.columns([1, 2])
            with col1:
                st.write(f"**Khuôn mặt {idx+1}**: {label}")
                st.image(face_roi_rgb, width=150)
            
            with col2:
                # Vẽ bar chart xác suất
                fig, ax = plt.subplots(figsize=(6, 3))
                sns.barplot(x=preds, y=EMOTIONS, ax=ax, palette="viridis", orient="h")
                ax.set_xlim(0, 1)
                ax.set_xlabel("Xác suất")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
                
            st.markdown("---")

        st.subheader("Ảnh kết quả tổng thể")
        st.image(img_draw, caption='Ảnh đã nhận diện', use_container_width=True)

if __name__ == '__main__':
    main()
