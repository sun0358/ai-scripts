# 文件路径: backend/app/modules/ml_training/schemas.py (增强版)

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

class YOLOTrainingConfig(BaseModel):
    """YOLO训练配置"""
    model_type: str = Field("yolov8n", description="模型类型")
    dataset_name: str = Field(..., description="数据集名称")
    epochs: int = Field(100, description="训练轮数", ge=1, le=1000)
    batch_size: int = Field(16, description="批次大小", ge=1, le=64)
    img_size: int = Field(640, description="图像尺寸", ge=320, le=1280)
    device: str = Field("0", description="GPU设备号")
    project_name: str = Field(..., description="项目名称")
    task_name: str = Field("train", description="任务名称")

    model_config = {"protected_namespaces": ()}

class TrainingTaskResponse(BaseModel):
    """训练任务响应"""
    task_id: str
    remote_task_id: str
    status: str
    message: str
    config: YOLOTrainingConfig
    created_at: str

class TrainingStatusResponse(BaseModel):
    """训练状态响应"""
    task_id: str
    remote_task_id: str
    status: str
    progress: float
    current_epoch: int
    total_epochs: int
    message: str
    created_at: str
    updated_at: str

class DatasetUploadResponse(BaseModel):
    """数据集上传响应"""
    success: bool
    message: str
    dataset_name: str
    uploaded_files: int
    classes: List[str]

class PredictionResult(BaseModel):
    """预测结果"""
    success: bool
    predictions: List[Dict[str, Any]]
    total_objects: int
    model_id: str

    model_config = {"protected_namespaces": ()}

class ModelListResponse(BaseModel):
    """模型列表响应"""
    success: bool
    models: List[Dict[str, Any]]
    total: int

# 新增的响应模型

class DatasetInfo(BaseModel):
    """数据集信息"""
    dataset_id: str
    name: str
    classes: List[str]
    num_classes: int
    total_images: int
    status: str
    created_at: Optional[str] = None

class DatasetListResponse(BaseModel):
    """数据集列表响应"""
    success: bool = True
    datasets: List[DatasetInfo]
    total: int

class TrainingTaskInfo(BaseModel):
    """训练任务信息"""
    task_id: str
    task_name: str
    status: str
    created_at: Optional[str] = None
    completed_at: Optional[str] = None

class TrainingTaskListResponse(BaseModel):
    """训练任务列表响应"""
    success: bool = True
    tasks: List[TrainingTaskInfo]
    total: int

class ModelInfo(BaseModel):
    """模型信息"""
    model_id: str
    name: str
    type: str
    created_at: Optional[str] = None

class ModelListResponseEnhanced(BaseModel):
    """增强的模型列表响应"""
    success: bool = True
    models: List[ModelInfo]
    total: int

class TrainingStatistics(BaseModel):
    """训练统计数据"""
    total: int
    completed: int
    success_rate: float

class DatasetStatistics(BaseModel):
    """数据集统计数据"""
    total: int

class ModelStatistics(BaseModel):
    """模型统计数据"""
    total: int

class PredictionStatistics(BaseModel):
    """预测统计数据"""
    total: int

class StatisticsResponse(BaseModel):
    """统计响应"""
    success: bool = True
    datasets: DatasetStatistics
    training_tasks: TrainingStatistics
    models: ModelStatistics
    predictions: PredictionStatistics

class HealthCheckResponse(BaseModel):
    """健康检查响应"""
    status: str
    message: str
    service_info: Dict[str, Any]

class APIResponse(BaseModel):
    """通用API响应基类"""
    success: bool = True
    message: str
    data: Optional[Dict[str, Any]] = None

class ErrorResponse(BaseModel):
    """错误响应"""
    success: bool = False
    error: str
    detail: Optional[str] = None