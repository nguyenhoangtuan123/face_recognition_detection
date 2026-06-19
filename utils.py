import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def get_data_generators(data_dir='./dataset_rafdb', batch_size=64, img_size=(48, 48), color_mode='rgb'):
    """
    Hàm chuẩn bị DataLoader với Data Augmentation và tách tập Validation từ tập Train.
    - color_mode: 'grayscale' hoặc 'rgb'.
    Trả về: train_generator, validation_generator, test_generator
    """
    train_dir = os.path.join(data_dir, 'train')
    test_dir = os.path.join(data_dir, 'test')
    
    # 1. Data Augmentation cho tập Train và cấu hình validation_split
    train_datagen = ImageDataGenerator(
        rescale=1./255,             # Chuẩn hóa pixel về [0, 1]
        rotation_range=15,          # Xoay ảnh ngẫu nhiên 15 độ
        width_shift_range=0.1,      # Dịch ảnh ngang
        height_shift_range=0.1,     # Dịch ảnh dọc
        shear_range=0.1,            # Làm méo ảnh
        zoom_range=0.1,             # Phóng to/thu nhỏ
        horizontal_flip=True,       # Lật ngang ảnh ngẫu nhiên
        brightness_range=[0.8, 1.2],# Thay đổi độ sáng ngẫu nhiên
        fill_mode='nearest',        # Chế độ điền pixel khi augmentation tạo ra khoảng trống
        validation_split=0.1        # Phân chia 10% tập train làm validation
    )

    # 2. Tập Validation và Test KHÔNG ĐƯỢC data augmentation, chỉ chuẩn hóa pixel
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.1
    )
    test_datagen = ImageDataGenerator(rescale=1./255)

    # Khởi tạo Generator
    print("Loading Training Data (90% of Train Folder)...")
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        color_mode=color_mode,
        class_mode='categorical',
        subset='training',
        shuffle=True,
        seed=42
    )

    print("Loading Validation Data (10% of Train Folder)...")
    validation_generator = val_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        color_mode=color_mode,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
        seed=42
    )

    print("Loading Test Data (Strictly from Test Folder)...")
    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=img_size,
        batch_size=batch_size,
        color_mode=color_mode,
        class_mode='categorical',
        shuffle=False
    )

    return train_generator, validation_generator, test_generator

def get_class_weights(train_generator):
    """
    Tính toán trọng số lớp dựa trên phân phối thực tế của dữ liệu huấn luyện.
    Giúp AI học đều các lớp, đặc biệt hữu ích khi dữ liệu mất cân bằng (như RAF-DB).
    """
    labels = train_generator.classes
    classes = np.unique(labels)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=labels)
    class_weights = dict(zip(classes, weights))
    print(f"\nClass Weights đã được tự động tính toán:\n{class_weights}\n")
    return class_weights

def plot_training_history(history, save_path='training_history.png'):
    """
    Vẽ biểu đồ Loss và Accuracy trong quá trình huấn luyện
    """
    acc = history.history.get('accuracy', [])
    val_acc = history.history.get('val_accuracy', [])
    loss = history.history.get('loss', [])
    val_loss = history.history.get('val_loss', [])

    epochs = range(1, len(acc) + 1)

    plt.figure(figsize=(14, 5))

    # Biểu đồ Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, 'b', label='Training accuracy')
    if val_acc:
        plt.plot(epochs, val_acc, 'r', label='Validation accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    # Biểu đồ Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, 'b', label='Training loss')
    if val_loss:
        plt.plot(epochs, val_loss, 'r', label='Validation loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Đã lưu biểu đồ huấn luyện tại {save_path}")

def evaluate_model_performance(model, validation_generator, save_cm_path='confusion_matrix.png'):
    """
    Đánh giá mô hình: tính Accuracy, Precision, Recall, F1-score và vẽ Confusion Matrix.
    """
    print("\nĐang tiến hành đánh giá mô hình trên tập validation/test...")
    # Lấy nhãn thực tế
    y_true = validation_generator.classes
    # Dự đoán
    predictions = model.predict(validation_generator)
    y_pred = np.argmax(predictions, axis=1)

    class_names = list(validation_generator.class_indices.keys())

    # In classification report (Accuracy, Precision, Recall, F1)
    print("\n--- BÁO CÁO PHÂN LOẠI (Classification Report) ---")
    report = classification_report(y_true, y_pred, target_names=class_names)
    print(report)

    # Tính và vẽ Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('Thực tế (True Label)')
    plt.xlabel('Dự đoán (Predicted Label)')
    plt.tight_layout()
    plt.savefig(save_cm_path)
    plt.close()
    print(f"\nĐã lưu Confusion Matrix tại {save_cm_path}")
