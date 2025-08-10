# app/modules/data_processing/config/rain_map_config.py
import os
from typing import List, Dict, Tuple
from app.core.config import settings  # 假设有全局配置对象


class RainMapConfig:
    """降雨图配置类 - 支持环境变量配置"""

    # 从环境变量或使用默认值
    NC_BASE_PATH = os.getenv(
        'RAIN_MAP_NC_BASE_PATH',
        "/home/awit/DataPart1/Cloud_Server_Path/{year}/{month}/{date}/src_nc_txt/{nccode}_{year}{month}{date}{hour}.nc"
    )

    # 支持的站点代码
    STATION_CODES = os.getenv(
        'RAIN_MAP_STATION_CODES',
        "gz,yq,gd,hwanan1,hwanan2"
    ).split(',')

    # 降雨量分段边界（单位：mm）
    @classmethod
    def get_rain_bounds(cls) -> List[float]:
        bounds_str = os.getenv('RAIN_MAP_BOUNDS', "0,1,9.9,24.9,49.9,99.9,250,10000")
        return [float(x) for x in bounds_str.split(',')]

    # 对应的颜色方案
    @classmethod
    def get_rain_colors(cls) -> List:
        colors_str = os.getenv(
            'RAIN_MAP_COLORS',
            "transparent,#90EE90,#006400,#0000FF,#00008B,#800080,#FF0000"
        )
        colors = []
        for color in colors_str.split(','):
            if color.lower() == 'transparent':
                colors.append((0, 0, 0, 0))
            else:
                colors.append(color)
        return colors

    # 降雨等级说明
    RAIN_LEVELS = {
        "无降雨": (0, 1),
        "小雨": (1, 9.9),
        "中雨": (9.9, 24.9),
        "大雨": (24.9, 49.9),
        "暴雨": (49.9, 99.9),
        "大暴雨": (99.9, 250),
        "特大暴雨": (250, 100000)
    }

    # 站点名称映射（可从数据库或配置文件加载）
    STATION_NAMES = {
        'gz': '广州站',
        'yq': '阳江站',
        'gd': '广东站',
        'hwanan1': '华南1号站',
        'hwanan2': '华南2号站'
    }

    # 图像配置
    @classmethod
    def get_image_config(cls) -> Dict:
        return {
            "figsize": (
                int(os.getenv('RAIN_MAP_IMAGE_WIDTH', '10')),
                int(os.getenv('RAIN_MAP_IMAGE_HEIGHT', '8'))
            ),
            "dpi": int(os.getenv('RAIN_MAP_IMAGE_DPI', '100')),
            "format": os.getenv('RAIN_MAP_IMAGE_FORMAT', 'png'),
            "cmap_extend": "both",
            "colorbar_label": "降雨量 (mm)"
        }

    @classmethod
    def get_nc_path(cls, nccode: str, year: str, month: str, date: str, hour: str) -> str:
        """获取NC文件路径"""
        return cls.NC_BASE_PATH.format(
            year=year,
            month=month,
            date=date,
            hour=hour,
            nccode=nccode
        )

    @classmethod
    def validate_config(cls) -> bool:
        """验证配置是否有效"""
        try:
            bounds = cls.get_rain_bounds()
            colors = cls.get_rain_colors()

            # 检查边界和颜色数量是否匹配
            if len(colors) != len(bounds) - 1:
                raise ValueError("降雨等级边界数量与颜色数量不匹配")

            # 检查边界是否递增
            for i in range(1, len(bounds)):
                if bounds[i] <= bounds[i - 1]:
                    raise ValueError("降雨等级边界必须递增")

            return True
        except Exception as e:
            print(f"配置验证失败: {e}")
            return False

    @classmethod
    def get_config_summary(cls) -> Dict:
        """获取配置摘要信息"""
        return {
            "nc_base_path": cls.NC_BASE_PATH,
            "station_codes": cls.STATION_CODES,
            "station_names": cls.STATION_NAMES,
            "rain_bounds": cls.get_rain_bounds(),
            "rain_colors": cls.get_rain_colors(),
            "rain_levels": cls.RAIN_LEVELS,
            "image_config": cls.get_image_config(),
            "is_valid": cls.validate_config()
        }


# 可选：创建YAML配置文件支持
"""
# rain_map_config.yaml 示例
rain_map:
  nc_base_path: "/home/awit/DataPart1/Cloud_Server_Path/{year}/{month}/{date}/src_nc_txt/{nccode}_{year}{month}{date}{hour}.nc"
  stations:
    - code: gz
      name: 广州站
    - code: yq
      name: 阳江站
    - code: gd
      name: 广东站
    - code: hwanan1
      name: 华南1号站
    - code: hwanan2
      name: 华南2号站
  rain_levels:
    bounds: [0, 1, 9.9, 24.9, 49.9, 99.9, 250, 10000]
    colors: ["transparent", "#90EE90", "#006400", "#0000FF", "#00008B", "#800080", "#FF0000"]
    names:
      - name: 无降雨
        range: [0, 1]
      - name: 小雨
        range: [1, 9.9]
      - name: 中雨
        range: [9.9, 24.9]
      - name: 大雨
        range: [24.9, 49.9]
      - name: 暴雨
        range: [49.9, 99.9]
      - name: 大暴雨
        range: [99.9, 250]
      - name: 特大暴雨
        range: [250, 10000]
  image:
    width: 10
    height: 8
    dpi: 100
    format: png
"""