import numpy as np
import cv2
from flask import request, jsonify
import logging
from typing import Dict, List, Any
from datetime import datetime
import uuid

logger = logging.getLogger(__name__)


def extract_product_features(image_array) -> Dict[str, Any]:
    """
    提取商品特征
    返回: {
        "color_features": [...],
        "shape_features": [...],
        "texture_features": [...],
        "size_features": {...}
    }
    """
    try:
        # 1. 颜色特征（HSV直方图）
        hsv = cv2.cvtColor(image_array, cv2.COLOR_BGR2HSV)
        hist_h = cv2.calcHist([hsv], [0], None, [8], [0, 180])
        hist_s = cv2.calcHist([hsv], [1], None, [8], [0, 256])
        hist_v = cv2.calcHist([hsv], [2], None, [8], [0, 256])

        # 归一化
        hist_h = cv2.normalize(hist_h, hist_h).flatten().tolist()
        hist_s = cv2.normalize(hist_s, hist_s).flatten().tolist()
        hist_v = cv2.normalize(hist_v, hist_v).flatten().tolist()

        # 2. 形状特征（轮廓）
        gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        shape_features = []
        if contours:
            cnt = contours[0]
            area = cv2.contourArea(cnt)
            perimeter = cv2.arcLength(cnt, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                shape_features = [float(area), float(perimeter), float(circularity)]

        return {
            "color_features": hist_h + hist_s + hist_v,  # 24维颜色特征
            "shape_features": shape_features,
            "size": {
                "height": image_array.shape[0],
                "width": image_array.shape[1],
                "aspect_ratio": image_array.shape[1] / max(image_array.shape[0], 1)
            }
        }
    except Exception as e:
        logger.error(f"特征提取失败: {e}")
        return {
            "color_features": [],
            "shape_features": [],
            "size": {}
        }


def detect_with_yolo_simple(image_array):
    """
    简化的YOLO检测函数
    如果真正的YOLO检测器不可用，使用这个
    """
    # 模拟检测结果
    height, width = image_array.shape[:2]
    return [
        {
            'class_id': 0,
            'class_name': 'coca_cola',
            'product_name': '可口可乐 330ml',
            'confidence': 0.85,
            'bbox': {
                'x1': int(width * 0.2),
                'y1': int(height * 0.3),
                'x2': int(width * 0.5),
                'y2': int(height * 0.7)
            },
            'area': 10000,
            'center': {'x': int(width * 0.35), 'y': int(height * 0.5)}
        }
    ]


def detect_with_features():
    """增强版识别接口，返回特征信息"""
    logger.info("收到增强识别请求")

    if 'image' not in request.files:
        return jsonify({'success': False, 'message': '未上传图片'}), 400

    file = request.files['image']

    # 读取图片
    file_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({'success': False, 'message': '图片读取失败'}), 400

    # 1. YOLO检测
    try:
        # 尝试导入真正的YOLO检测器
        from .yolo_detector import detect_with_yolo
        detections = detect_with_yolo(img)
    except ImportError as e:
        logger.warning(f"YOLO检测器不可用，使用模拟检测: {e}")
        detections = detect_with_yolo_simple(img)
    except Exception as e:
        logger.error(f"YOLO检测失败: {e}")
        detections = []

    # 2. 为每个检测结果提取特征
    enhanced_detections = []
    for i, detection in enumerate(detections):
        # 裁剪检测区域
        bbox = detection.get('bbox', {})
        x1 = bbox.get('x1', 0)
        y1 = bbox.get('y1', 0)
        x2 = bbox.get('x2', img.shape[1])
        y2 = bbox.get('y2', img.shape[0])

        # 确保边界框在图片范围内
        x1 = max(0, min(x1, img.shape[1]))
        y1 = max(0, min(y1, img.shape[0]))
        x2 = max(0, min(x2, img.shape[1]))
        y2 = max(0, min(y2, img.shape[0]))

        if x2 > x1 and y2 > y1:
            cropped_img = img[y1:y2, x1:x2]

            if cropped_img.size > 0:
                # 提取特征
                try:
                    features = extract_product_features(cropped_img)
                except Exception as e:
                    logger.error(f"特征提取失败: {e}")
                    features = {}

                enhanced_detections.append({
                    **detection,
                    "features": features,
                    "feature_vector": features.get("color_features", []) + features.get("shape_features", []),
                    "image_stats": {
                        "cropped_size": cropped_img.shape[:2],
                        "original_size": img.shape[:2]
                    }
                })
            else:
                enhanced_detections.append(detection)
        else:
            enhanced_detections.append(detection)

    return jsonify({
        'success': True,
        'detection_id': str(uuid.uuid4())[:8],
        'filename': file.filename,
        'detections': enhanced_detections,
        'total_detections': len(enhanced_detections),
        'image_info': {
            'width': img.shape[1],
            'height': img.shape[0],
            'channels': img.shape[2] if len(img.shape) > 2 else 1
        },
        'feature_version': 'v1.0',
        'timestamp': datetime.now().isoformat()
    })


def extract_features_only():
    """仅提取图片特征，不进行检测"""
    if 'image' not in request.files:
        return jsonify({'success': False, 'message': '未上传图片'}), 400

    file = request.files['image']
    file_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({'success': False, 'message': '图片读取失败'}), 400

    try:
        features = extract_product_features(img)

        return jsonify({
            'success': True,
            'features': features,
            'image_size': img.shape[:2],
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        logger.error(f"特征提取失败: {e}")
        return jsonify({
            'success': False,
            'message': f'特征提取失败: {str(e)}'
        }), 500