import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, Input, GlobalAveragePooling2D, Multiply, Activation
from tensorflow.keras.applications import MobileNetV2

def build_custom_cnn(input_shape=(48, 48, 1), num_classes=7):
    """
    Xây dựng mô hình Convolutional Neural Network (CNN) tùy chỉnh từ đầu.
    - Conv2D: Trích xuất đặc trưng (cạnh, góc, texture).
    - BatchNormalization: Chuẩn hóa dữ liệu đầu ra của layer trước, giúp mô hình hội tụ nhanh hơn và giảm phụ thuộc vào khởi tạo trọng số.
    - MaxPooling2D: Giảm kích thước không gian (spatial dimensions), giữ lại các đặc trưng quan trọng nhất và giảm số lượng tham số.
    - Dropout: Tắt ngẫu nhiên các nơ-ron trong quá trình huấn luyện để tránh Overfitting.
    """
    model = Sequential([
        # Block 1
        Conv2D(64, (3, 3), padding='same', activation='relu', input_shape=input_shape),
        BatchNormalization(),
        Conv2D(64, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Block 2
        Conv2D(128, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        Conv2D(128, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Block 3
        Conv2D(256, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        Conv2D(256, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),

        # Fully Connected Layer
        Flatten(),
        Dense(512, activation='relu'),
        BatchNormalization(),
        Dropout(0.5),
        
        # Output Layer
        Dense(num_classes, activation='softmax') # Softmax cho phân loại đa lớp
    ])
    
    return model

def channel_attention_module(x, ratio=8):
    """
    Cơ chế Attention (Channel Attention) đơn giản lấy cảm hứng từ CBAM.
    Giúp mạng tập trung vào các kênh đặc trưng quan trọng nhất.
    """
    channel = x.shape[-1]
    
    # Shared layers
    l1 = Dense(channel // ratio, activation='relu', use_bias=False)
    l2 = Dense(channel, use_bias=False)
    
    # Global Average Pooling
    x1 = tf.reduce_mean(x, axis=[1, 2], keepdims=True)
    x1 = l1(x1)
    x1 = l2(x1)
    
    # Global Max Pooling
    x2 = tf.reduce_max(x, axis=[1, 2], keepdims=True)
    x2 = l1(x2)
    x2 = l2(x2)
    
    # Add and Sigmoid
    feats = x1 + x2
    feats = Activation('sigmoid')(feats)
    
    # Multiply with input
    out = Multiply()([x, feats])
    return out

def build_mobilenet_model(input_shape=(48, 48, 1), num_classes=7, use_attention=True):
    """
    Sử dụng Transfer Learning với MobileNetV2 kết hợp Attention mechanism (tùy chọn).
    Nếu đầu vào là 1 kênh (grayscale), sẽ tự động chuyển thành 3 kênh bằng Conv2D (1x1).
    Nếu đầu vào là 3 kênh (RGB), sẽ dùng trực tiếp.
    """
    inputs = Input(shape=input_shape)
    
    if input_shape[-1] == 1:
        # Chuyển 1 kênh thành 3 kênh bằng lớp Convolution
        x = Conv2D(3, (1, 1), padding='same', activation='relu')(inputs)
    else:
        # Giữ nguyên 3 kênh
        x = inputs
    
    # Load mô hình MobileNetV2 (bỏ phần Fully Connected - include_top=False)
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_tensor=x)
    
    # MỞ KHÓA (Unfreeze) TOÀN BỘ MobileNetV2 để mạng tự học đường nét khuôn mặt thay vì dùng kiến thức ImageNet cũ
    base_model.trainable = True
    # Đặt tên layer để dễ kiểm soát
    base_model._name = 'mobilenet_base'
        
    x = base_model.output
    
    # Thêm Attention Mechanism nếu được kích hoạt
    if use_attention:
        x = channel_attention_module(x)
    
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x) # Giảm overfitting
    
    x = Dense(256, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    
    outputs = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    return model
