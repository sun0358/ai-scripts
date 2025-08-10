# app/modules/data_processing/schemas.py

from pydantic import BaseModel, Field, validator
from typing import Optional, Dict, Any, List
from datetime import datetime

class DataProcessingRequest(BaseModel):
    """数据处理请求基类"""
    task_name: Optional[str] = None
    priority: Optional[int] = 5


class RainMapRequest(BaseModel):
    """降雨图生成请求模型"""
    nccode: str = Field(..., description="站点代码", example="yq")
    start_time: str = Field(..., description="NC文件起始时间(YYYYMMDDHH)", example="2025072021")
    rain_time: str = Field(..., description="降雨累加起始时间(YYYYMMDDHH)", example="2025072109")
    accumulate_hours: int = Field(24, description="累加小时数", ge=1, le=168)
    save_to_db: bool = Field(True, description="是否保存到数据库")
    save_image_to_disk: bool = Field(False, description="是否保存图片到磁盘")

    @validator('start_time', 'rain_time')
    def validate_time_format(cls, v):
        """验证时间格式"""
        if len(v) != 10:
            raise ValueError("时间格式必须为YYYYMMDDHH（10位）")
        try:
            datetime.strptime(v, "%Y%m%d%H")
        except ValueError:
            raise ValueError("无效的时间格式")
        return v


class RainMapResponse(BaseModel):
    """降雨图响应模型"""
    success: bool
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    record_id: Optional[int] = None  # 数据库记录ID


class RainMapHistoryQuery(BaseModel):
    """历史记录查询参数"""
    limit: int = Field(10, ge=1, le=100)
    offset: int = Field(0, ge=0)
    station_code: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None