# test_model_recognition.py
import requests
import json
import cv2
import numpy as np
from datetime import datetime


def test_basic_detection():
    """测试基础识别接口"""
    print("🧪 测试基础识别接口...")

    url = "http://localhost:5000/api/detect"

    # 创建测试图片
    img = np.zeros((300, 400, 3), dtype=np.uint8) + 255
    cv2.putText(img, 'TEST BARCODE', (100, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)

    # 保存
    cv2.imwrite("test_api.jpg", img)

    # 发送请求
    with open("test_api.jpg", "rb") as f:
        files = {"image": f}
        response = requests.post(url, files=files)

    if response.status_code == 200:
        result = response.json()
        print(f"✅ 请求成功")
        print(f"   状态: {result.get('success')}")
        print(f"   检测数: {result.get('total_detections', 0)}")
        if 'detections' in result:
            for i, det in enumerate(result['detections'][:3]):  # 显示前3个
                print(f"   检测{i + 1}: {det.get('product_name', 'Unknown')} "
                      f"(置信度: {det.get('confidence', 0):.3f})")
    else:
        print(f"❌ 请求失败: {response.status_code}")
        print(f"   错误: {response.text}")


def test_enhanced_detection():
    """测试增强识别接口"""
    print("\n🧪 测试增强识别接口...")

    url = "http://localhost:5000/api/v2/recognition/detect"

    # 使用真实商品图片（如果有）
    test_images = ["test_barcode.jpg", "test_api.jpg"]

    for img_file in test_images:
        try:
            with open(img_file, "rb") as f:
                files = {"image": f}
                response = requests.post(url, files=files)

            if response.status_code == 200:
                result = response.json()
                print(f"✅ {img_file}: 检测到 {result.get('total_detections', 0)} 个对象")
                if 'detections' in result and result['detections']:
                    det = result['detections'][0]
                    print(f"   第一个检测: {det.get('class_name', 'Unknown')} "
                          f"(置信度: {det.get('confidence', 0):.3f})")
            else:
                print(f"⚠️  {img_file}: 接口返回 {response.status_code}")
        except Exception as e:
            print(f"❌ {img_file}: 测试失败 - {e}")


def test_model_info():
    """测试模型信息"""
    print("\n🔍 测试模型信息接口...")

    try:
        # 健康检查
        health = requests.get("http://localhost:5000/health").json()
        print(f"✅ 服务状态: {health.get('status', 'unknown')}")
        print(f"   增强功能: {health.get('enhanced_available', False)}")

        # 服务信息
        info = requests.get("http://localhost:5000/info").json()
        print(f"✅ 服务名称: {info.get('name', 'Unknown')}")
        print(f"   功能: {', '.join(info.get('features', []))}")

    except Exception as e:
        print(f"❌ 获取服务信息失败: {e}")


def main():
    print("=" * 60)
    print("🧪 商品识别模型测试")
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    test_model_info()
    test_basic_detection()
    test_enhanced_detection()

    print("\n" + "=" * 60)
    print("💡 下一步建议:")
    print("1. 使用真实商品图片测试")
    print("2. 检查模型是否正确识别条形码")
    print("3. 调整置信度阈值以获得最佳结果")
    print("=" * 60)


if __name__ == "__main__":
    main()