import os
import argparse
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

from utils import get_data_generators, get_class_weights, plot_training_history, evaluate_model_performance
from model import build_custom_cnn, build_mobilenet_model

def configure_gpu():
    """Thiết lập GPU để tránh lỗi hết bộ nhớ (OOM) nếu có GPU."""
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"Đã tìm thấy và cấu hình {len(gpus)} GPU.")
        except RuntimeError as e:
            print(e)
    else:
        print("Không tìm thấy GPU. Quá trình huấn luyện sẽ chạy trên CPU.")

def main():
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình Nhận diện cảm xúc (FER)")
    parser.add_argument('--model', type=str, default='mobilenet', choices=['cnn', 'mobilenet', 'mobilenet_no_attention'],
                        help="Chọn mô hình để huấn luyện: 'cnn', 'mobilenet' hoặc 'mobilenet_no_attention'")
    parser.add_argument('--epochs', type=int, default=50, help="Tổng số epoch huấn luyện")
    parser.add_argument('--batch_size', type=int, default=64, help="Kích thước batch")
    parser.add_argument('--dataset_path', type=str, default='./dataset_rafdb', 
                        help="Đường dẫn đến thư mục dataset. VD: ./dataset_rafdb")
    parser.add_argument('--img_size', type=int, default=48, help="Kích thước ảnh vuông đầu vào (VD: 48, 100, 224)")
    parser.add_argument('--color_mode', type=str, default='rgb', choices=['grayscale', 'rgb'],
                        help="Hệ màu của ảnh (grayscale hoặc rgb)")
    args = parser.parse_args()

    configure_gpu()

    # 1. Chuẩn bị Dataset
    dataset_path = args.dataset_path
    if not os.path.exists(dataset_path):
        print(f"Không tìm thấy thư mục dataset tại: {dataset_path}. Vui lòng tải và đặt bộ dữ liệu RAF-DB đúng đường dẫn.")
        return
    print(f"Sử dụng dataset tại: {dataset_path}")

    # 2. Khởi tạo Data Generators
    img_size = (args.img_size, args.img_size)
    channels = 1 if args.color_mode == 'grayscale' else 3
    input_shape = (args.img_size, args.img_size, channels)
    num_classes = 7
    
    train_gen, val_gen, test_gen = get_data_generators(data_dir=dataset_path, 
                                                       batch_size=args.batch_size, 
                                                       img_size=img_size,
                                                       color_mode=args.color_mode)

    # Lấy class_weights để xử lý mất cân bằng dữ liệu
    class_weights = get_class_weights(train_gen)

    # 3. Khởi tạo Model
    print(f"\nĐang khởi tạo mô hình: {args.model.upper()}...")
    if args.model == 'cnn':
        model = build_custom_cnn(input_shape=input_shape, num_classes=num_classes)
        model_save_path = 'model_cnn.keras'
    elif args.model == 'mobilenet':
        model = build_mobilenet_model(input_shape=input_shape, num_classes=num_classes, use_attention=True)
        model_save_path = 'model_mobilenet_attention.keras'
    elif args.model == 'mobilenet_no_attention':
        model = build_mobilenet_model(input_shape=input_shape, num_classes=num_classes, use_attention=False)
        model_save_path = 'model_mobilenet_no_attention.keras'
    else:
        raise ValueError(f"Không nhận dạng được mô hình: {args.model}")
        
    # Tốc độ học 0.0005 (vừa phải) để Fine-tuning 50 lớp cuối mà không làm hỏng trọng số ImageNet
    model.compile(optimizer=Adam(learning_rate=0.0005),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    model.summary()

    # 4. Định nghĩa Callbacks
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1)
    checkpoint = ModelCheckpoint(model_save_path, monitor='val_accuracy', save_best_only=True, verbose=1)

    callbacks_list = [early_stop, reduce_lr, checkpoint]

    # 5. Huấn luyện mô hình (Học 1 lèo thẳng tiến, không chia Phase)
    print("\nBẮT ĐẦU HUẤN LUYỆN...")
    history = model.fit(
        train_gen,
        steps_per_epoch=max(1, train_gen.samples // train_gen.batch_size),
        validation_data=val_gen,
        validation_steps=max(1, val_gen.samples // val_gen.batch_size),
        epochs=args.epochs,
        callbacks=callbacks_list,
        class_weight=class_weights
    )

    # 6. Đánh giá và lưu biểu đồ
    plot_training_history(history, save_path=f'history_{args.model}.png')
    evaluate_model_performance(model, test_gen, save_cm_path=f'cm_{args.model}.png')
    

if __name__ == '__main__':
    main()
