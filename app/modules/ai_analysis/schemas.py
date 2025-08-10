from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from datetime import datetime

class ImageComparisonRequest(BaseModel):
    """图像对比请求"""
    task_name: Optional[str] = Field(None, description="任务名称")
    model: Optional[str] = Field("rain_specific", description="使用的模型")
    actual_image: str = Field(..., description="实际图像base64")
    forecast_12h: str = Field(..., description="12小时预报图base64")
    forecast_24h: str = Field(..., description="24小时预报图base64")
    forecast_36h: str = Field(..., description="36小时预报图base64")
    forecast_48h: str = Field(..., description="48小时预报图base64")
    priority: Optional[int] = Field(5, ge=1, le=10, description="优先级(1-10)")

class TaskResponse(BaseModel):
    """任务创建响应"""
    task_id: str
    status: str
    message: str

class TaskStatusResponse(BaseModel):
    """任务状态响应"""
    task_id: str
    task_name: Optional[str] = None
    task_type: Optional[str] = None
    status: str
    progress: int = 0
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    # 添加模型信息字段
    model_used: Optional[str] = None
    model_name: Optional[str] = None
    model_description: Optional[str] = None

    model_config = {"protected_namespaces": ()}

class ModelInfo(BaseModel):
    """模型信息"""
    name: str
    model_id: str
    description: str
    type: str
    performance_metrics: Optional[Dict[str, Any]] = None

    model_config = {"protected_namespaces": ()}

class SimilarityScore(BaseModel):
    """相似度得分"""
    forecast_type: str
    ssim_score: Optional[float] = None
    histogram_score: Optional[float] = None
    feature_score: Optional[float] = None
    coverage_similarity: Optional[float] = None
    intensity_similarity: Optional[float] = None
    spatial_correlation: Optional[float] = None
    total_score: float

class ScoreExplanation(BaseModel):
    """得分说明"""
    ssim_score: str
    histogram_score: str
    feature_score: str
    coverage_similarity: str
    intensity_similarity: str
    spatial_correlation: str
    total_score: str

class DetailedTaskResult(BaseModel):
    """详细的任务结果"""
    best_match: str
    scores: List[SimilarityScore]
    score_explanation: ScoreExplanation
    image_urls: Dict[str, str]
    model_used: str
    model_description: str
    comparison_summary: Dict[str, Any]
    recommendations: List[str]

    model_config = {"protected_namespaces": ()}

class ImageComparisonResult(BaseModel):
    """图像对比结果"""
    best_match: str
    scores: List[SimilarityScore]
    image_urls: Dict[str, str]
    model_used: str
    model_description: Optional[str] = None

    model_config = {"protected_namespaces": ()}

class ImageComparisonResponse(BaseModel):
    """图像对比响应"""
    code: int = 200
    message: str = "success"
    data: Optional[ImageComparisonResult] = None