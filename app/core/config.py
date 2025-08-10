from typing import List, Optional
from pydantic_settings import BaseSettings
from pydantic import Field
from pathlib import Path
import json


class Settings(BaseSettings):
    # 应用配置
    app_name: str = "AI分析平台"
    app_version: str = "2.0.0"
    debug: bool = True

    # API配置
    api_prefix: str = "/api/v1"

    # 数据库配置
    database_url: str = Field(..., env='DATABASE_URL')
    redis_url: str = "redis://localhost:6379/0"

    # 安全配置
    secret_key: str = Field(..., env='SECRET_KEY')
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30

    # 文件配置
    upload_dir: str = "uploads"
    max_upload_size: int = 52428800  # 50MB
    allowed_image_extensions: set = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    allowed_data_extensions: set = {".xlsx", ".xls", ".csv", ".json"}

    # ML训练服务器配置
    ml_servers: List[str] = ["http://localhost:8001", "http://localhost:8002"]

    # 降雨地图相关配置
    rain_map_nc_base_path: str = "/home/awit/DataPart1/Cloud_Server_Path/{year}/{month}/{date}/src_nc_txt/{nccode}_{year}{month}{date}{hour}.nc"
    rain_map_station_codes: str = "gz,yq,gd,hwanan1,hwanan2"
    rain_map_image_width: int = 10
    rain_map_image_height: int = 8
    rain_map_image_dpi: int = 100
    rain_map_image_format: str = "png"
    rain_map_bounds: str = "0,1,9.9,24.9,49.9,99.9,250,10000"
    rain_map_colors: str = "transparent,#90EE90,#006400,#0000FF,#00008B,#800080,#FF0000"

    # 项目根目录
    base_dir: Path = Path(__file__).resolve().parent.parent.parent

    class Config:
        env_file = ".env"
        case_sensitive = False
        env_file_encoding = 'utf-8'

        @classmethod
        def parse_env_var(cls, field_name: str, raw_val: str):
            if field_name == 'ml_servers':
                return json.loads(raw_val)
            return cls.json_schema_extra['parse_env_var'](field_name, raw_val)


settings = Settings()

# 创建必要的目录
upload_path = settings.base_dir / settings.upload_dir
upload_path.mkdir(exist_ok=True)