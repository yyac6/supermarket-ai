from flask import Blueprint, request, jsonify
import cv2
import numpy as np
import logging
from typing import List, Dict, Optional

from .yolo_detector import detect_with_yolo

logger = logging.getLogger(__name__)

barcode_bp = Blueprint("barcode", __name__)


def preprocess_barcode_roi(roi: np.ndarray) -> List[np.ndarray]:
    results = []

    if roi is None or roi.size == 0:
        return results

    results.append(roi)

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    results.append(gray)

    h, w = gray.shape[:2]
    scale = 2.0
    enlarged = cv2.resize(
        gray,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_CUBIC
    )
    results.append(enlarged)

    blurred = cv2.GaussianBlur(enlarged, (3, 3), 0)
    results.append(blurred)

    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        8
    )
    results.append(binary)

    _, otsu = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    results.append(otsu)

    return results


def decode_with_pyzbar(images: List[np.ndarray]) -> List[Dict]:
    decoded_results = []

    try:
        import pyzbar.pyzbar as pyzbar
    except ImportError:
        logger.warning("pyzbar 未安装，跳过 pyzbar 解码")
        return decoded_results

    for img in images:
        try:
            barcodes = pyzbar.decode(img)
            for barcode in barcodes:
                try:
                    data = barcode.data.decode("utf-8")
                except UnicodeDecodeError:
                    data = barcode.data.decode("gbk", errors="ignore")

                rect = barcode.rect
                decoded_results.append({
                    "data": data,
                    "type": barcode.type,
                    "decoder": "pyzbar",
                    "bbox_local": [
                        rect.left,
                        rect.top,
                        rect.left + rect.width,
                        rect.top + rect.height
                    ]
                })
        except Exception as e:
            logger.warning("pyzbar 解码失败: %s", e)

    return decoded_results


def decode_barcode_from_roi(roi: np.ndarray) -> Optional[Dict]:
    candidates = preprocess_barcode_roi(roi)
    pyzbar_results = decode_with_pyzbar(candidates)

    if pyzbar_results:
        return pyzbar_results[0]

    return None


def expand_bbox(x1, y1, x2, y2, img_w, img_h, pad=20):
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(img_w, x2 + pad)
    y2 = min(img_h, y2 + pad)
    return x1, y1, x2, y2


@barcode_bp.route('/api/barcode/detect', methods=['POST'])
def barcode_detect():
    if 'image' not in request.files:
        return jsonify({'success': False, 'message': '未上传图片'}), 400

    file = request.files['image']
    file_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({'success': False, 'message': '图片读取失败'}), 400

    img_h, img_w = img.shape[:2]

    try:
        detections = detect_with_yolo(img)
    except Exception as e:
        logger.exception("YOLO 检测失败")
        return jsonify({
            'success': False,
            'message': 'YOLO 检测失败: {}'.format(str(e))
        }), 500

    barcode_detections = []
    for det in detections:
        class_name = str(det.get("class_name", "")).lower()
        bbox = det.get("bbox", [])

        if not isinstance(bbox, list) or len(bbox) != 4:
            continue

        x1, y1, x2, y2 = map(int, bbox)

        if any(k in class_name for k in ["barcode", "ean", "code128", "qrcode", "qr", "upc"]):
            barcode_detections.append({
                "class_name": det.get("class_name", ""),
                "confidence": float(det.get("confidence", 0)),
                "bbox": [x1, y1, x2, y2]
            })

    if not barcode_detections:
        return jsonify({
            'success': True,
            'count': 0,
            'barcodes': [],
            'message': '未检测到条形码区域'
        })

    final_results = []
    for det in barcode_detections:
        x1, y1, x2, y2 = det["bbox"]
        x1, y1, x2, y2 = expand_bbox(x1, y1, x2, y2, img_w, img_h, pad=20)

        if x2 <= x1 or y2 <= y1:
            continue

        roi = img[y1:y2, x1:x2]
        decode_result = decode_barcode_from_roi(roi)

        item = {
            "bbox": [x1, y1, x2, y2],
            "confidence": det["confidence"],
            "class_name": det["class_name"],
            "decoded": False,
            "data": None,
            "type": None,
            "decoder": None
        }

        if decode_result:
            item.update({
                "decoded": True,
                "data": decode_result.get("data"),
                "type": decode_result.get("type"),
                "decoder": decode_result.get("decoder")
            })

        final_results.append(item)

    return jsonify({
        'success': True,
        'count': len(final_results),
        'barcodes': final_results,
        'image_size': {
            'width': img_w,
            'height': img_h
        }
    })