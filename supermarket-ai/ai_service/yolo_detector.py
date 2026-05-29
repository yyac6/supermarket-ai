# yolo_detector.py
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Set
from dataclasses import dataclass

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)

# 条码相关类别白名单
BARCODE_CLASSES: Set[str] = {
    "barcode",
    "ean13",
    "ean8",
    "upc",
    "upca",
    "upce",
    "code128",
    "code39",
    "qrcode",
    "qr"
}


@dataclass
class DetectionResult:
    """检测结果"""
    class_id: int
    class_name: str
    confidence: float
    bbox: List[int]   # [x1, y1, x2, y2]

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)

    @property
    def center(self) -> Dict[str, int]:
        x1, y1, x2, y2 = self.bbox
        return {
            "x": (x1 + x2) // 2,
            "y": (y1 + y2) // 2
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bbox": self.bbox,
            "area": self.area,
            "center": self.center
        }


class YOLOBarcodeDetector:
    """专门用于条码检测的 YOLO 检测器"""

    def __init__(
        self,
        model_path: str = "models/best.pt",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        img_size: int = 640
    ):
        self.model_path = Path(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.img_size = img_size
        self.device = self._get_device()

        self.model = None
        self.class_names: Dict[int, str] = {}

    def _get_device(self) -> str:
        if torch.cuda.is_available():
            try:
                logger.info(f"使用 GPU: {torch.cuda.get_device_name(0)}")
            except Exception:
                logger.info("使用 GPU: cuda:0")
            return "cuda:0"
        logger.info("使用 CPU")
        return "cpu"

    def load_model(self) -> bool:
        """加载模型，并自动检查 best.pt"""
        try:
            from ultralytics import YOLO

            final_model_path = self.model_path

            if not final_model_path.exists():
                logger.error(f"❌ 模型文件不存在: {final_model_path}")
                logger.warning("⚠️ 回退到官方模型 yolov5s.pt")
                final_model_path = Path("yolov5s.pt")

            self.model = YOLO(str(final_model_path))
            self.model.to(self.device)

            names = getattr(self.model, "names", {})
            if isinstance(names, dict):
                self.class_names = {int(k): str(v) for k, v in names.items()}
            elif isinstance(names, list):
                self.class_names = {i: str(v) for i, v in enumerate(names)}
            else:
                self.class_names = {}

            logger.info(f"✅ 模型加载成功: {final_model_path}")
            logger.info(f"✅ 当前设备: {self.device}")
            logger.info(f"✅ 模型类别数: {len(self.class_names)}")
            logger.info(f"✅ 模型类别名: {list(self.class_names.values())}")

            found_barcode = any(
                str(name).lower() in BARCODE_CLASSES
                or any(k in str(name).lower() for k in ["barcode", "ean", "upc", "code128", "code39", "qr"])
                for name in self.class_names.values()
            )

            if not found_barcode:
                logger.warning("⚠️ 当前模型类别中未发现明显的条码类")
                logger.warning(f"⚠️ 期望类别示例: {sorted(BARCODE_CLASSES)}")

            return True

        except ImportError as e:
            logger.error(f"❌ 无法导入 ultralytics: {e}")
            return False
        except Exception as e:
            logger.error(f"❌ 模型加载失败: {e}")
            return False

    def _normalize_bbox(self, x1, y1, x2, y2, image_shape) -> List[int]:
        h, w = image_shape[:2]

        x1 = max(0, min(int(round(x1)), w - 1))
        y1 = max(0, min(int(round(y1)), h - 1))
        x2 = max(0, min(int(round(x2)), w - 1))
        y2 = max(0, min(int(round(y2)), h - 1))

        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1

        return [x1, y1, x2, y2]

    def _is_barcode_class(self, class_name: str) -> bool:
        """只保留条码相关类别"""
        if not class_name:
            return False

        class_name = class_name.lower().strip()

        if class_name in BARCODE_CLASSES:
            return True

        keywords = ["barcode", "ean", "upc", "code128", "code39", "qrcode", "qr"]
        return any(k in class_name for k in keywords)

    def detect(self, image: np.ndarray) -> List[DetectionResult]:
        """只返回条码相关检测结果"""
        if self.model is None:
            logger.error("❌ 模型未加载")
            return []

        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            logger.error("❌ 输入图像无效")
            return []

        try:
            results = self.model.predict(
                source=image,
                imgsz=self.img_size,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                device=self.device,
                verbose=False
            )

            detections: List[DetectionResult] = []

            for result in results:
                if result.boxes is None:
                    continue

                for box in result.boxes:
                    try:
                        xyxy = box.xyxy[0].detach().cpu().numpy().tolist()
                        conf = float(box.conf[0].detach().cpu().numpy())
                        cls_id = int(box.cls[0].detach().cpu().numpy())

                        class_name = self.class_names.get(cls_id, f"class_{cls_id}")

                        # 只输出条码相关类别
                        if not self._is_barcode_class(class_name):
                            continue

                        x1, y1, x2, y2 = xyxy
                        bbox = self._normalize_bbox(x1, y1, x2, y2, image.shape)

                        detections.append(
                            DetectionResult(
                                class_id=cls_id,
                                class_name=class_name,
                                confidence=round(conf, 4),
                                bbox=bbox
                            )
                        )
                    except Exception as e:
                        logger.warning(f"解析检测框失败: {e}")

            detections.sort(key=lambda x: x.confidence, reverse=True)
            logger.info(f"✅ 条码检测完成，共 {len(detections)} 个条码目标")
            return detections

        except Exception as e:
            logger.error(f"❌ 检测失败: {e}")
            return []

    def detect_from_bytes(self, image_bytes: bytes) -> List[DetectionResult]:
        """从图片字节流检测"""
        try:
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if image is None:
                logger.error("❌ 图片解码失败")
                return []
            return self.detect(image)
        except Exception as e:
            logger.error(f"❌ 字节检测失败: {e}")
            return []

    def get_model_info(self) -> Dict[str, Any]:
        """调试信息"""
        return {
            "model_path": str(self.model_path),
            "device": self.device,
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
            "img_size": self.img_size,
            "class_names": self.class_names,
            "barcode_classes": sorted(BARCODE_CLASSES),
            "model_loaded": self.model is not None
        }


# 全局实例
barcode_detector: Optional[YOLOBarcodeDetector] = None


def get_detector() -> YOLOBarcodeDetector:
    """获取全局检测器"""
    global barcode_detector

    if barcode_detector is None:
        barcode_detector = YOLOBarcodeDetector()
        ok = barcode_detector.load_model()
        if not ok:
            logger.error("❌ 条码检测器初始化失败")

    return barcode_detector


def detect_with_yolo(image_array: np.ndarray) -> List[Dict[str, Any]]:
    """
    对外主接口
    返回条码相关检测结果
    """
    detector = get_detector()
    detections = detector.detect(image_array)
    return [det.to_dict() for det in detections]


def detect_barcodes_with_yolo(image_array: np.ndarray) -> List[Dict[str, Any]]:
    """
    语义更明确的别名接口
    """
    return detect_with_yolo(image_array)