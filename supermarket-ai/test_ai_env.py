# test_all_services.py
import requests
import json
import time


def test_backend():
    """测试Spring Boot后端"""
    print("测试Spring Boot后端...")
    try:
        response = requests.get("http://localhost:8080/api/product/list", timeout=5)
        if response.status_code == 200:
            print(f"✅ 后端服务正常: {response.json().get('message', 'OK')}")
            return True
    except Exception as e:
        print(f"❌ 后端服务异常: {e}")
    return False


def test_ai_service():
    """测试Python AI服务"""
    print("测试Python AI服务...")
    try:
        response = requests.get("http://localhost:5000/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ AI服务正常: {data.get('status', 'OK')}")
            return True
    except Exception as e:
        print(f"❌ AI服务异常: {e}")
    return False


def test_database():
    """测试数据库连接"""
    print("测试数据库连接...")
    try:

        import mysql.connector
        conn = mysql.connector.connect(
            host="localhost",
            user="yy",
            password="RTYGCVB90",
            database="supermarket_db"
        )

        cursor = conn.cursor()

        cursor.execute("SHOW TABLES LIKE 'product'")
        if cursor.fetchone() is None:
            print("❌ product表不存在，请先创建表")
            return False
        cursor.execute("SELECT COUNT(*) FROM product")
        count = cursor.fetchone()[0]
        print(f"✅ 数据库连接正常，商品数量: {count}")
        return True
    except Exception as e:
        print(f"❌ 数据库连接异常: {e}")
    return False


if __name__ == "__main__":
    print("开始验证开发环境...")
    print("=" * 40)

    # 等待服务启动
    time.sleep(3)

    tests = [
        ("Spring Boot后端", test_backend),
        ("Python AI服务", test_ai_service),
        ("MySQL数据库", test_database)
    ]

    results = []
    for name, test_func in tests:
        print(f"\n{name}:")
        result = test_func()
        results.append((name, result))

    print("\n" + "=" * 40)
    print("环境验证结果:")
    for name, result in results:
        status = "✅ 正常" if result else "❌ 异常"
        print(f"{name}: {status}")

    if all(r for _, r in results):
        print("\n🎉 所有服务正常，可以开始开发！")
    else:
        print("\n⚠️  部分服务异常，请检查配置")