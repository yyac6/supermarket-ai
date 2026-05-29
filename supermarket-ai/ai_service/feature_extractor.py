# ai_service/feature_extractor.py
import cv2
import numpy as np
import logging
from typing import Dict, Any
import pyzbar.pyzbar as pyzbar  # 如果需要条形码检测

logger = logging.getLogger(__name__)


def extract_barcode_features(image_array) -> Dict[str, Any]:
    """
    条形码特征提取
    返回条形码相关信息
    """
    features = {
        "system": "supermarket_barcode",
        "detected_barcodes": [],
        "image_info": {},
        "features": []
    }

    if image_array is None or image_array.size == 0:
        return features

    # 记录图片信息
    features["image_info"] = {
        "height": image_array.shape[0],
        "width": image_array.shape[1],
        "channels": image_array.shape[2] if len(image_array.shape) > 2 else 1
    }

    try:
        # 尝试检测条形码
        gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)

        # 使用pyzbar检测条形码
        barcodes = pyzbar.decode(gray)

        detected = []
        for barcode in barcodes:
            barcode_data = barcode.data.decode("utf-8")
            barcode_type = barcode.type

            # 获取边界框
            (x, y, w, h) = barcode.rect

            detected.append({
                "data": barcode_data,
                "type": barcode_type,
                "bbox": [x, y, x + w, y + h],
                "confidence": 1.0
            })

        features["detected_barcodes"] = detected

        # 提取简单的图像特征（用于商品匹配）
        if len(detected) > 0:
            # 如果有条形码，提取周边区域颜色特征
            for barcode in detected:
                bbox = barcode["bbox"]
                x1, y1, x2, y2 = bbox

                # 扩展区域
                padding = 20
                x1 = max(0, x1 - padding)
                y1 = max(0, y1 - padding)
                x2 = min(image_array.shape[1], x2 + padding)
                y2 = min(image_array.shape[0], y2 + padding)

                if x2 > x1 and y2 > y1:
                    region = image_array[y1:y2, x1:x2]

                    # 计算区域颜色特征
                    if region.size > 0:
                        color_mean = np.mean(region, axis=(0, 1)).tolist()
                        color_std = np.std(region, axis=(0, 1)).tolist()

                        barcode["region_features"] = {
                            "color_mean": color_mean,
                            "color_std": color_std,
                            "size": region.shape[:2]
                        }

    except ImportError:
        logger.warning("pyzbar未安装，跳过条形码检测")
    except Exception as e:
        logger.error(f"条形码特征提取失败: {e}")

    return features


# 保持接口兼容
extract_product_features = extract_barcode_features