# app/modules/data_processing/services/rain_map_service.py
# 增强版 - 支持环境变量配置和数据库记录
import netCDF4 as nc
import numpy as np
from datetime import datetime
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import io
import base64
from typing import Optional, Dict, Any
import os
from sqlalchemy.orm import Session

from ..config.rain_map_config import RainMapConfig  # 可以切换为增强版配置
from app.common.database import get_db
from app.models.rain_map import RainMapRecord  # 如果使用数据库


class RainMapService:
    """降雨图生成服务 - 增强版"""

    def __init__(self, save_to_db: bool = False):
        """
        初始化服务

        Args:
            save_to_db: 是否保存记录到数据库
        """
        self.config = RainMapConfig()
        self.save_to_db = save_to_db

        # 如果使用增强版配置，验证配置
        if hasattr(self.config, 'validate_config'):
            if not self.config.validate_config():
                raise ValueError("降雨图配置验证失败")

    def generate_rain_map(
            self,
            nccode: str,
            start_time: str,
            rain_time: str,
            accumulate_hours: int = 24,
            user_id: Optional[int] = None,
            save_image_to_disk: bool = False
    ) -> Dict[str, Any]:
        """
        生成降雨分布图

        Args:
            nccode: 站点代码
            start_time: NC文件起始时间 (格式: YYYYMMDDHH)
            rain_time: 降雨累加起始时间 (格式: YYYYMMDDHH)
            accumulate_hours: 累加小时数，默认24小时
            user_id: 用户ID（用于数据库记录）
            save_image_to_disk: 是否保存图片到磁盘

        Returns:
            包含图像base64数据和统计信息的字典
        """
        try:
            # 参数验证
            if nccode not in self.config.STATION_CODES:
                raise ValueError(f"不支持的站点代码: {nccode}")

            # 解析时间参数
            year, month, date, hour = (
                start_time[0:4],
                start_time[4:6],
                start_time[6:8],
                start_time[8:]
            )

            # 获取NC文件路径
            nc_path = self.config.get_nc_path(nccode, year, month, date, hour)

            # 检查文件是否存在
            if not os.path.exists(nc_path):
                raise FileNotFoundError(f"NC文件不存在: {nc_path}")

            # 计算时间差
            time_diff = datetime.strptime(rain_time, "%Y%m%d%H") - datetime.strptime(start_time, "%Y%m%d%H")
            hours_diff = int(time_diff.total_seconds() // 3600)

            # 调试日志
            print(f"时间差计算: {rain_time} - {start_time} = {hours_diff}小时")

            if hours_diff < 0:
                raise ValueError("降雨累加时间不能早于NC文件起始时间")

            # 读取NC数据
            dataset = nc.Dataset(nc_path, 'r')

            # 获取降雨数据
            rain_var_name = self._find_rain_variable(dataset)
            rain_data = dataset.variables[rain_var_name][
                        hours_diff:(hours_diff + accumulate_hours), :, :
                        ]

            # 累加降雨数据
            accumulated_rain = np.sum(rain_data, axis=0)

            # Y轴翻转
            accumulated_rain = np.flipud(accumulated_rain)

            # 关闭NC文件
            dataset.close()

            # 生成图像
            image_base64, image_path = self._create_rain_plot(
                accumulated_rain,
                save_to_disk=save_image_to_disk,
                filename=f"rain_map_{nccode}_{rain_time}.png"
            )

            # 计算统计信息
            statistics = self._calculate_statistics(accumulated_rain)

            # 准备返回数据
            result_data = {
                "image": image_base64,
                "statistics": statistics,
                "metadata": {
                    "station_code": nccode,
                    "start_time": start_time,
                    "rain_time": rain_time,
                    "accumulate_hours": accumulate_hours,
                    "data_shape": list(accumulated_rain.shape)
                }
            }

            # 如果需要保存到数据库
            if self.save_to_db and user_id:
                self._save_to_database(
                    user_id=user_id,
                    nccode=nccode,
                    start_time=start_time,
                    rain_time=rain_time,
                    accumulate_hours=accumulate_hours,
                    statistics=statistics,
                    data_shape=list(accumulated_rain.shape),
                    image_path=image_path,
                    image_data=image_base64 if not save_image_to_disk else None
                )

            return {
                "success": True,
                "data": result_data
            }

        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }

    def _find_rain_variable(self, dataset) -> str:
        """查找降雨数据变量名"""
        possible_names = ['precphour', 'precipitation', 'rain', 'prcp', 'pr']

        for name in possible_names:
            if name in dataset.variables:
                return name

        # 如果没找到，列出所有变量供调试
        available_vars = list(dataset.variables.keys())
        raise ValueError(
            f"未找到降雨数据变量。可用变量: {available_vars}"
        )

    def _create_rain_plot(
            self,
            rain_data: np.ndarray,
            save_to_disk: bool = False,
            filename: str = "rain_map.png"
    ) -> tuple[str, Optional[str]]:
        """
        创建降雨分布图

        Returns:
            (base64编码的图像, 文件路径或None)
        """
        # 获取配置
        if hasattr(self.config, 'get_rain_bounds'):
            # 增强版配置
            bounds = self.config.get_rain_bounds()
            colors = self.config.get_rain_colors()
            image_config = self.config.get_image_config()
        else:
            # 基础版配置
            bounds = self.config.RAIN_BOUNDS
            colors = self.config.RAIN_COLORS
            image_config = self.config.IMAGE_CONFIG

        # 创建自定义colormap
        cmap = ListedColormap(colors)
        norm = BoundaryNorm(bounds, cmap.N)

        # 创建图形
        plt.figure(figsize=image_config["figsize"], dpi=image_config["dpi"])

        # 绘制图像
        im = plt.imshow(rain_data, cmap=cmap, norm=norm, aspect='auto')

        # 添加颜色条
        cbar = plt.colorbar(
            im,
            ticks=bounds[1:-1],
            extend=image_config["cmap_extend"]
        )
        cbar.set_label(image_config["colorbar_label"])

        # 设置标题和标签
        plt.title(f'{accumulate_hours}小时累计降雨分布图')
        plt.xlabel('经度格点')
        plt.ylabel('纬度格点')

        # 保存到内存
        buffer = io.BytesIO()
        plt.savefig(buffer, format=image_config["format"], bbox_inches='tight')

        # 如果需要保存到磁盘
        image_path = None
        if save_to_disk:
            # 确保目录存在
            save_dir = "uploads/rain_maps"
            os.makedirs(save_dir, exist_ok=True)
            image_path = os.path.join(save_dir, filename)
            plt.savefig(image_path, format=image_config["format"], bbox_inches='tight')

        plt.close()

        # 转换为base64
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

        return f"data:image/{image_config['format']};base64,{image_base64}", image_path

    def _calculate_statistics(self, rain_data: np.ndarray) -> Dict[str, Any]:
        """计算降雨统计信息"""
        # 计算各降雨等级的格点数
        level_counts = {}
        total_points = rain_data.size

        for level_name, (min_val, max_val) in self.config.RAIN_LEVELS.items():
            if max_val == float('inf'):
                count = np.sum(rain_data >= min_val)
            else:
                count = np.sum((rain_data >= min_val) & (rain_data < max_val))

            level_counts[level_name] = {
                "count": int(count),
                "percentage": round(count / total_points * 100, 2)
            }

        return {
            "max_rainfall": float(np.max(rain_data)),
            "min_rainfall": float(np.min(rain_data)),
            "mean_rainfall": float(np.mean(rain_data)),
            "total_points": total_points,
            "level_distribution": level_counts
        }

    def _save_to_database(
            self,
            user_id: int,
            nccode: str,
            start_time: str,
            rain_time: str,
            accumulate_hours: int,
            statistics: Dict[str, Any],
            data_shape: list,
            image_path: Optional[str] = None,
            image_data: Optional[str] = None
    ):
        """保存记录到数据库"""
        try:
            db = next(get_db())

            record = RainMapRecord(
                user_id=user_id,
                station_code=nccode,
                start_time=start_time,
                rain_time=rain_time,
                accumulate_hours=accumulate_hours,
                max_rainfall=statistics["max_rainfall"],
                min_rainfall=statistics["min_rainfall"],
                mean_rainfall=statistics["mean_rainfall"],
                total_points=statistics["total_points"],
                level_distribution=statistics["level_distribution"],
                image_path=image_path,
                image_data=image_data,
                data_shape=data_shape
            )

            db.add(record)
            db.commit()

        except Exception as e:
            print(f"保存到数据库失败: {e}")
            db.rollback()
        finally:
            db.close()

    def get_user_history(self, user_id: int, limit: int = 10) -> list:
        """获取用户的历史记录"""
        if not self.save_to_db:
            return []

        try:
            db = next(get_db())
            records = db.query(RainMapRecord) \
                .filter(RainMapRecord.user_id == user_id) \
                .order_by(RainMapRecord.created_at.desc()) \
                .limit(limit) \
                .all()

            return [record.to_dict() for record in records]
        except Exception as e:
            print(f"查询历史记录失败: {e}")
            return []
        finally:
            db.close()

    def get_available_stations(self) -> list:
        """获取可用的站点列表"""
        return self.config.STATION_CODES

    def get_rain_levels(self) -> Dict[str, tuple]:
        """获取降雨等级定义"""
        return self.config.RAIN_LEVELS