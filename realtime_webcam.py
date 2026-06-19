import cv2
import numpy as np
from tensorflow.keras.models import load_model
import argparse
import os

# Định nghĩa các nhãn cảm xúc
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

def load_emotion_model(model_path='model_mobilenet_attention.keras'):
    if not os.path.exists(model_path):
        print(f"Không tìm thấy mô hình tại {model_path}. Vui lòng train mô hình trước.")
        return None
    try:
        model = load_model(model_path, compile=False)
        print(f"Đã tải thành công mô hình từ {model_path}")
        return model
    except Exception as e:
        print(f"Lỗi khi tải mô hình: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Nhận diện cảm xúc Real-time bằng Webcam")
    parser.add_argument('--model_path', type=str, default='model_mobilenet_attention.keras', help="Đường dẫn file mô hình .keras")
    args = parser.parse_args()

    model = load_emotion_model(args.model_path)
    if model is None:
        return

    # Trích xuất kích thước và số kênh màu mà model yêu cầu
    target_w, target_h = model.input_shape[1], model.input_shape[2]
    channels = model.input_shape[3]
    print(f"Mô hình yêu cầu input size: {target_w}x{target_h}, số kênh màu: {channels}")

    # Khởi tạo Face detector của MediaPipe
    try:
        import mediapipe as mp
        mp_face_detection = mp.solutions.face_detection
    except AttributeError:
        # Cách import tường minh
        import mediapipe.python.solutions.face_detection as mp_face_detection

    # Mở webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Không thể mở Webcam.")
        return

    print("Đang mở Webcam. Nhấn 'q' để thoát.")

    # Sử dụng context manager của MediaPipe
    with mp_face_detection.FaceDetection(
        model_selection=0, # 0 cho khoảng cách gần (webcam), 1 cho xa
        min_detection_confidence=0.5) as face_detection:
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Lật ảnh để hoạt động như gương
            frame = cv2.flip(frame, 1)
            
            # Chuyển ảnh sang RGB cho MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Nhận diện khuôn mặt bằng MediaPipe
            results = face_detection.process(rgb_frame)

            if results.detections:
                for detection in results.detections:
                    # Lấy tọa độ bounding box
                    bboxC = detection.location_data.relative_bounding_box
                    ih, iw, _ = frame.shape
                    x, y, w, h = int(bboxC.xmin * iw), int(bboxC.ymin * ih), \
                                 int(bboxC.width * iw), int(bboxC.height * ih)
                    
                    # Cân chỉnh lại toạ độ tránh vượt quá viền ảnh
                    x = max(0, x)
                    y = max(0, y)
                    w = min(iw - x, w)
                    h = min(ih - y, h)

                    # Vẽ khung chữ nhật quanh khuôn mặt
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                    
                    # Cắt ảnh khuôn mặt (ROI) từ ảnh gốc
                    face_roi = frame[y:y+h, x:x+w]
                    
                    if face_roi.shape[0] > 0 and face_roi.shape[1] > 0:
                        # Resize về kích thước model yêu cầu
                        roi = cv2.resize(face_roi, (target_w, target_h), interpolation=cv2.INTER_AREA)
                        
                        # Chuyển đổi màu sắc tùy thuộc vào model
                        if channels == 1:
                            roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                            roi = np.expand_dims(roi, axis=-1)
                        else:
                            roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                            
                        # Chuẩn hóa
                        roi = roi.astype('float') / 255.0
                        roi = np.expand_dims(roi, axis=0) # shape (1, W, H, C)

                        # Dự đoán
                        prediction = model.predict(roi, verbose=0)[0]
                        label_idx = int(np.argmax(prediction))
                        label = EMOTIONS[label_idx]
                        prob = prediction[label_idx]

                        # Hiển thị text lên màn hình
                        text = f"{label} ({prob*100:.1f}%)"
                        label_position = (x, y - 10 if y - 10 > 10 else y + 20)
                        cv2.putText(frame, text, label_position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.imshow('Emotion Detector', frame)

            # Nhấn 'q' để thoát
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
