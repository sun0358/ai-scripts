# 文件路径: backend/app/modules/dataset_generator/schemas.py

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Literal
from enum import Enum


class DatasetType(str, Enum):
    """数据集类型枚举"""
    YOLO = "yolo"
    SSD = "ssd"
    COCO = "coco"
    PASCAL_VOC = "pascal_voc"
    LSTM = "lstm"
    TIME_SERIES = "time_series"


class ObjectClass(BaseModel):
    """目标类别定义"""
    id: int
    name: str
    color: Optional[List[int]] = Field(default=[255, 0, 0], description="RGB颜色")


class ImageGenerationConfig(BaseModel):
    """图像生成配置"""
    num_images: int = Field(100, ge=1, le=10000, description="生成图像数量")
    image_width: int = Field(640, ge=320, le=1920, description="图像宽度")
    image_height: int = Field(640, ge=320, le=1920, description="图像高度")
    min_objects_per_image: int = Field(1, ge=0, le=20, description="每张图最少目标数")
    max_objects_per_image: int = Field(5, ge=1, le=50, description="每张图最多目标数")
    background_type: Literal["noise", "gradient", "solid", "pattern"] = "noise"
    augmentation: bool = Field(True, description="是否应用数据增强")
    train_val_split: float = Field(0.8, ge=0.5, le=0.95, description="训练集比例")


class TimeSeriesConfig(BaseModel):
    """时序数据生成配置"""
    sequence_length: int = Field(100, ge=10, le=1000, description="序列长度")
    num_features: int = Field(10, ge=1, le=100, description="特征数量")
    num_samples: int = Field(1000, ge=100, le=100000, description="样本数量")
    noise_level: float = Field(0.1, ge=0, le=1, description="噪声水平")
    trend_type: Literal["linear", "exponential", "seasonal", "random"] = "seasonal"
    anomaly_ratio: float = Field(0.05, ge=0, le=0.3, description="异常数据比例")


class DatasetGenerationRequest(BaseModel):
    """数据集生成请求"""
    dataset_name: str = Field(..., description="数据集名称")
    dataset_type: DatasetType = Field(..., description="数据集类型")
    output_format: str = Field(..., description="输出格式")

    # 目标检测相关
    object_classes: Optional[List[ObjectClass]] = Field(None, description="目标类别列表")
    image_config: Optional[ImageGenerationConfig] = None

    # 时序数据相关
    timeseries_config: Optional[TimeSeriesConfig] = None
    column_definitions: Optional[List[Dict[str, str]]] = None

    # 通用配置
    random_seed: Optional[int] = Field(42, description="随机种子")
    include_visualization: bool = Field(True, description="是否生成可视化")


class ConversionRequest(BaseModel):
    """数据集格式转换请求"""
    source_format: str = Field(..., description="源格式")
    target_format: str = Field(..., description="目标格式")
    dataset_path: str = Field(..., description="数据集路径")
    output_path: Optional[str] = Field(None, description="输出路径")


class TemplateInfo(BaseModel):
    """数据集模板信息"""
    template_id: str
    name: str
    description: str
    dataset_type: DatasetType
    preview_image: Optional[str] = None
    default_config: Dict[str, Any]


class GenerationProgress(BaseModel):
    """生成进度"""
    task_id: str
    status: Literal["pending", "running", "completed", "failed"]
    progress: float = Field(0, ge=0, le=100)
    current_step: str = ""
    total_generated: int = 0
    message: str = ""


class DatasetInfo(BaseModel):
    """生成的数据集信息"""
    dataset_id: str
    name: str
    type: DatasetType
    format: str
    num_samples: int
    size_mb: float
    created_at: str
    download_url: Optional[str] = None
    preview_images: Optional[List[str]] = None
    statistics: Optional[Dict[str, Any]] = None