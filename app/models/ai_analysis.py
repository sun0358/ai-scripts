# app/models/ai_analysis.py

from sqlalchemy import Column, BigInteger, String, JSON, ForeignKey
from sqlalchemy.orm import relationship
from app.models.base import Base


class ImageComparisonTask(Base):
    """图像对比任务详情表（替代原rain_comparison表）"""
    __tablename__ = "image_comparison_tasks"

    id = Column(BigInteger, primary_key=True, index=True)
    task_id = Column(String(50), ForeignKey("analysis_tasks.task_id"), nullable=False)
    comparison_type = Column(String(50), default='rain')
    model_used = Column(String(50))
    images = Column(JSON)  # 包含所有图像URL
    scores = Column(JSON)  # 包含所有评分
    best_match = Column(String(100))

    # 关联到主任务表
    task = relationship("AnalysisTask", back_populates="image_comparison_details")

    # 解决 Pydantic 命名空间冲突警告
    model_config = {"protected_namespaces": ()}
