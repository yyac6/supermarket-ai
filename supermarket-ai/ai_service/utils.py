# utils.py
import json
import cv2
import numpy as np
from typing import List, Dict, Any
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


def save_uploaded_image(file, upload_dir: str = "uploads") -> str:
    """保存上传的图片到指定目录，返回相对路径"""
    try:
        import os
        os.makedirs(upload_dir, exist_ok=True)

        # 生成唯一文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"upload_{timestamp}.jpg"
        file_path = os.path.join(upload_dir, filename)

        # 保存图片
        file.save(file_path)
        logger.info(f"✅ 图片保存成功: {file_path}")
        return file_path
    except Exception as e:
        logger.error(f"❌ 图片保存失败: {e}")
        raise


def calculate_similarity(vec1: List[float], vec2: List[float]) -> float:
    """
    计算两个特征向量的余弦相似度
    :param vec1: 特征向量1（list）
    :param vec2: 特征向量2（list）
    :return: 相似度（0~1）
    """
    try:
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)

        # 检查维度是否一致
        if len(vec1) != len(vec2):
            logger.warning("⚠️ 特征向量维度不匹配，返回0相似度")
            return 0.0

        # 计算余弦相似度
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        similarity = dot_product / (norm1 * norm2)
        return float(similarity)
    except Exception as e:
        logger.error(f"❌ 相似度计算失败: {e}")
        return 0.0


def parse_detection_examples(examples_json: str) -> List[str]:
    """解析JSON格式的检测示例列表"""
    try:
        if not examples_json or not examples_json.strip():
            return []
        return json.loads(examples_json)
    except Exception as e:
        logger.error(f"❌ 解析示例列表失败: {e}")
        return []


def format_recognition_result(
        product_id: int,
        product_name: str,
        confidence: float,
        bbox: List[int] = None,
        feature_vector: dict = None
) -> Dict[str, Any]:
    """格式化识别结果为标准结构"""
    result = {
        "productId": product_id,
        "productName": product_name,
        "confidence": round(confidence, 4),
        "detectionTime": datetime.now().isoformat(),
        "status": "success"
    }
    if bbox:
        result["bbox"] = bbox  # [x1, y1, x2, y2]
    if feature_vector:
        result["featureVector"] = feature_vector
    return result


def log_recognition_event(product_id: int, confidence: float, success: bool):
    """记录识别事件（可用于统计）"""
    try:
        log_msg = f"[{datetime.now().isoformat()}] 商品ID:{product_id}, 置信度:{confidence:.4f}, 成功:{success}"
        logger.info(log_msg)
        # 这里可以扩展为写入数据库或文件
    except Exception as e:
        logger.error(f"❌ 记录识别事件失败: {e}")