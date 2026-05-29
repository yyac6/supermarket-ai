@echo off
echo 启动商品识别系统开发环境...
echo.

echo 1. 启动MySQL服务...
net start MySQL80
timeout /t 3 /nobreak >nul

echo 2. 启动Spring Boot后端...
start cmd /k "cd /d C:\Users\mgpzd\Desktop\毕业设计\超市管理系统\supermarket-backend && mvn spring-boot:run"
timeout /t 10 /nobreak >nul

echo 3. 启动Python AI服务...
start cmd /k "cd /d C:\Users\mgpzd\Desktop\毕业设计\超市管理系统\supermarket-ai && supermarket-ai-venv\Scripts\activate && python app.py"
timeout /t 5 /nobreak >nul

echo 4. 启动Vue前端（可选）...
echo 如果需要前端，请在前端目录运行: npm run serve
echo.

echo ✅ 环境启动完成！
echo 访问地址:
echo Spring Boot后端: http://localhost:8080
echo Python AI服务: http://localhost:5000
echo.

pause