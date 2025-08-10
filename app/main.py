# app/main.py

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from app.core.config import settings
from app.common.database import engine, Base

# 导入所有模型以创建表
from app.modules.ml_training.api import router as ml_training_router
from app.modules.dataset_generator import dataset_generator_router


# 创建数据库表
Base.metadata.create_all(bind=engine)

# 创建FastAPI应用
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    openapi_url=f"{settings.api_prefix}/openapi.json",
    docs_url=f"{settings.api_prefix}/docs",
    redoc_url=f"{settings.api_prefix}/redoc"
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # 前端地址
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态文件
uploads_path = settings.base_dir / settings.upload_dir
if uploads_path.exists():
    app.mount(
        "/uploads",
        StaticFiles(directory=str(uploads_path)),
        name="uploads"
    )

# 导入路由
from app.modules.auth.api import router as auth_router
from app.modules.ai_analysis.api import router as ai_analysis_router
from app.modules.data_processing.api import router as data_processing_router

# 注册路由
app.include_router(auth_router, prefix=settings.api_prefix)
app.include_router(ai_analysis_router, prefix=settings.api_prefix)
app.include_router(data_processing_router, prefix=settings.api_prefix)
app.include_router(ml_training_router, prefix=settings.api_prefix)
app.include_router(dataset_generator_router, prefix=settings.api_prefix)

# 健康检查
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "app": settings.app_name,
        "version": settings.app_version
    }

# 根路径
@app.get("/")
async def root():
    return {
        "message": f"Welcome to {settings.app_name}",
        "docs": f"{settings.api_prefix}/docs"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",  # 修改为正确的模块路径
        host="0.0.0.0",
        port=8000,
        reload=settings.debug
    )