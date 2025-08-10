# app/models/rain_map.py
from sqlalchemy import Column, Integer, String, DateTime, Float, JSON, Text, Boolean
from sqlalchemy.sql import func
from app.models.base import Base


class RainMapRecord(Base):
    """降雨图生成记录"""
    __tablename__ = "rain_map_records"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, nullable=False, index=True)

    # 参数信息
    station_code = Column(String(20), nullable=False, index=True)
    start_time = Column(String(10), nullable=False)
    rain_time = Column(String(10), nullable=False)
    accumulate_hours = Column(Integer, nullable=False)

    # 统计信息
    max_rainfall = Column(Float)
    min_rainfall = Column(Float)
    mean_rainfall = Column(Float)
    total_points = Column(Integer)
    level_distribution = Column(JSON)  # 存储各等级分布

    # 图像信息
    image_path = Column(String(255))  # 如果保存到文件系统
    image_data = Column(Text)  # 如果保存base64数据（不推荐用于大图）
    data_shape = Column(JSON)  # 数据维度 [height, width]

    # 时间戳
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # 其他元数据
    extra_metadata = Column(JSON)  # 存储其他相关信息

    def to_dict(self):
        """转换为字典"""
        return {
            "id": self.id,
            "user_id": self.user_id,
            "station_code": self.station_code,
            "start_time": self.start_time,
            "rain_time": self.rain_time,
            "accumulate_hours": self.accumulate_hours,
            "statistics": {
                "max_rainfall": self.max_rainfall,
                "min_rainfall": self.min_rainfall,
                "mean_rainfall": self.mean_rainfall,
                "total_points": self.total_points,
                "level_distribution": self.level_distribution
            },
            "image_path": self.image_path,
            "data_shape": self.data_shape,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "extra_metadata": self.extra_metadata
        }


# 如果需要存储站点配置信息
class RainMapStation(Base):
    """降雨监测站点"""
    __tablename__ = "rain_map_stations"

    id = Column(Integer, primary_key=True, index=True)
    code = Column(String(20), unique=True, nullable=False, index=True)
    name = Column(String(100), nullable=False)
    description = Column(Text)

    # 位置信息
    longitude = Column(Float)
    latitude = Column(Float)
    altitude = Column(Float)

    # 数据范围
    data_start_date = Column(DateTime)
    data_end_date = Column(DateTime)

    # 配置信息
    nc_path_pattern = Column(String(500))  # 特定站点的路径模式
    is_active = Column(Boolean, default=True)

    # 时间戳
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    def to_dict(self):
        """转换为字典"""
        return {
            "code": self.code,
            "name": self.name,
            "description": self.description,
            "location": {
                "longitude": self.longitude,
                "latitude": self.latitude,
                "altitude": self.altitude
            },
            "is_active": self.is_active
        }


# 数据库迁移脚本
"""
创建迁移文件：
alembic revision --autogenerate -m "add rain map tables"

或手动创建表的SQL：

CREATE TABLE rain_map_records (
    id INTEGER PRIMARY KEY AUTO_INCREMENT,
    user_id INTEGER NOT NULL,
    station_code VARCHAR(20) NOT NULL,
    start_time VARCHAR(10) NOT NULL,
    rain_time VARCHAR(10) NOT NULL,
    accumulate_hours INTEGER NOT NULL,
    max_rainfall FLOAT,
    min_rainfall FLOAT,
    mean_rainfall FLOAT,
    total_points INTEGER,
    level_distribution JSON,
    image_path VARCHAR(255),
    image_data TEXT,
    data_shape JSON,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    extra_metadata JSON,
    INDEX idx_user_id (user_id),
    INDEX idx_station_code (station_code)
);

CREATE TABLE rain_map_stations (
    id INTEGER PRIMARY KEY AUTO_INCREMENT,
    code VARCHAR(20) UNIQUE NOT NULL,
    name VARCHAR(100) NOT NULL,
    description TEXT,
    longitude FLOAT,
    latitude FLOAT,
    altitude FLOAT,
    data_start_date DATETIME,
    data_end_date DATETIME,
    nc_path_pattern VARCHAR(500),
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_code (code)
);
"""