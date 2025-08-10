# backend/app/models/data_processing.py

from sqlalchemy import Column, BigInteger, String, JSON, ForeignKey
from sqlalchemy.orm import relationship

from app.common.database import Base


class DataAnalysisTask(Base):
    """数据分析任务表"""
    __tablename__ = "data_analysis_tasks"

    id = Column(BigInteger, primary_key=True, index=True)
    task_id = Column(String(50), ForeignKey("analysis_tasks.task_id"), nullable=False)
    analysis_type = Column(String(50))
    data_source = Column(JSON)
    analysis_config = Column(JSON)
    results = Column(JSON)