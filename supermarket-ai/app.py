import os
import logging
from flask import Flask, jsonify, request

app = Flask(__name__)

# ========================
# 基础配置
# ========================
app.config['JSON_AS_ASCII'] = False
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ========================
# 日志配置
# ========================
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)

# ========================
# CORS
# ========================
try:
    from flask_cors import CORS
    CORS(app)
    logger.info("✅ CORS 已开启")
except ImportError:
    logger.warning("⚠️ flask-cors 未安装")

# ========================
# 注册蓝图
# ========================
try:
    from ai_service.barcode_service import barcode_bp
    app.register_blueprint(barcode_bp)
    logger.info("✅ barcode_service 注册成功")
except Exception as e:
    logger.exception("❌ 注册 barcode_service 失败: %s", e)

# 如果你后面还有别的 AI 识别蓝图，也可以继续按这个方式加
# try:
#     from ai_service.product_service import product_bp
#     app.register_blueprint(product_bp)
#     logger.info("✅ product_service 注册成功")
# except Exception as e:
#     logger.exception("❌ 注册 product_service 失败: %s", e)

# ========================
# 基础接口
# ========================
@app.route('/', methods=['GET'])
def index():
    return jsonify({
        "success": True,
        "message": "Supermarket AI Running",
        "status": "ok"
    })


@app.route('/health', methods=['GET'])
def health():
    """
    给 Spring Boot 调用的健康检查接口
    """
    return jsonify({
        "success": True,
        "status": "healthy",
        "service": "supermarket-ai",
        "port": 5000
    })


@app.route('/api/routes', methods=['GET'])
def list_routes():
    """
    查看当前 Flask 已注册的全部路由，方便排查 404
    """
    routes = []
    for rule in app.url_map.iter_rules():
        routes.append({
            "endpoint": rule.endpoint,
            "methods": sorted([m for m in rule.methods if m not in ('HEAD', 'OPTIONS')]),
            "path": str(rule)
        })

    return jsonify({
        "success": True,
        "count": len(routes),
        "routes": routes
    })


@app.route('/api/ping', methods=['GET', 'POST'])
def ping():
    """
    测试接口，方便确认 Java 是否能正常请求到 Python
    """
    return jsonify({
        "success": True,
        "message": "pong",
        "method": request.method
    })


# ========================
# 错误处理
# ========================
@app.errorhandler(404)
def handle_404(e):
    return jsonify({
        "success": False,
        "message": f"404 Not Found: {request.path}",
        "method": request.method
    }), 404


@app.errorhandler(405)
def handle_405(e):
    return jsonify({
        "success": False,
        "message": f"405 Method Not Allowed: {request.path}",
        "method": request.method
    }), 405


@app.errorhandler(Exception)
def handle_exception(e):
    logger.exception("❌ 全局异常")
    return jsonify({
        "success": False,
        "message": str(e)
    }), 500


# ========================
# 启动
# ========================
if __name__ == '__main__':
    logger.info("🚀 启动服务中...")
    logger.info("📌 健康检查: http://127.0.0.1:5000/health")
    logger.info("📌 路由列表: http://127.0.0.1:5000/api/routes")
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True
    )