import uuid
import asyncio
from typing import Dict, Any, Optional, List
from datetime import datetime
import cv2
import numpy as np
import base64

from app.common.tasks import BaseTaskService
from app.common.storage import StorageService
from app.models.ai_analysis import ImageComparisonTask
from ..models import TraditionalModel, RainSpecificModel


class ImageComparisonService(BaseTaskService):
    """图像对比服务"""

    def __init__(self):
        super().__init__(task_type="image_comparison")
        self.storage = StorageService()

        # 注册可用的模型
        self.models = {
            "traditional": TraditionalModel(),
            "rain_specific": RainSpecificModel(),
        }

    async def execute(self, task_id: str) -> Dict[str, Any]:
        """执行图像对比任务"""
        from app.common.database import SessionLocal
        from app.models.base import AnalysisTask

        db = SessionLocal()

        try:
            # 获取任务信息
            task = db.query(AnalysisTask).filter(
                AnalysisTask.task_id == task_id
            ).first()

            if not task:
                raise ValueError(f"任务不存在: {task_id}")

            # 更新进度
            task.task_metadata = {"progress": 10}
            db.commit()

            input_data = task.input_data
            model_name = input_data.get("model", "rain_specific")

            # 获取模型
            model = self.models.get(model_name)
            if not model:
                raise ValueError(f"不支持的模型: {model_name}")

            # 解码并保存图像
            task.task_metadata = {"progress": 20}
            db.commit()

            actual_img = self._decode_base64_image(input_data["actual_image"])
            image_urls = {
                "actual": await self.storage.save_image(
                    actual_img,
                    f"tasks/{task_id}/actual.jpg"
                )
            }

            # 处理预报图
            scores = []
            forecast_types = ["12h", "24h", "36h", "48h"]
            total_forecasts = len(forecast_types)

            for idx, forecast_type in enumerate(forecast_types):
                # 更新进度
                progress = 20 + (idx + 1) * 60 / total_forecasts
                task.task_metadata = {"progress": int(progress)}
                db.commit()

                base64_str = input_data[f"forecast_{forecast_type}"]

                # 解码和保存
                forecast_img = self._decode_base64_image(base64_str)
                image_urls[f"forecast_{forecast_type}"] = await self.storage.save_image(
                    forecast_img,
                    f"tasks/{task_id}/forecast_{forecast_type}.jpg"
                )

                # 执行对比
                result = model.compare(actual_img, forecast_img)
                scores.append({
                    "forecast_type": forecast_type,
                    **result
                })

            # 找出最佳匹配
            best_match = max(scores, key=lambda x: x.get("total_score", 0))

            # 保存详细结果
            task.task_metadata = {"progress": 90}
            db.commit()

            comparison_task = ImageComparisonTask(
                task_id=task_id,
                comparison_type=input_data.get("comparison_type", "rain"),
                model_used=model_name,
                images=image_urls,
                scores=scores,
                best_match=best_match["forecast_type"]
            )
            db.add(comparison_task)

            # 更新任务完成状态
            task.task_metadata = {"progress": 100}
            db.commit()

            return {
                "best_match": best_match["forecast_type"],
                "scores": scores,
                "image_urls": image_urls,
                "model_used": model_name,
                "model_description": model.description
            }

        finally:
            db.close()

    def _decode_base64_image(self, base64_str: str) -> np.ndarray:
        """解码base64图像"""
        if ',' in base64_str:
            base64_str = base64_str.split(',')[1]

        img_data = base64.b64decode(base64_str)
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise ValueError("无法解码图像")

        return img

    def get_available_models(self) -> List[Dict[str, str]]:
        """获取可用的模型列表"""
        return [
            {
                "name": name,
                "model_id": model.model_id,
                "description": model.description,
                "type": "image_comparison"
            }
            for name, model in self.models.items()
        ]