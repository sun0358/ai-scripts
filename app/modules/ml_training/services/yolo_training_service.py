# 文件路径: backend/app/modules/ml_training/services/yolo_training_service.py

import httpx
import asyncio
from typing import List, Dict, Any, Optional
from fastapi import UploadFile, HTTPException
import json
import logging

from ..schemas import YOLOTrainingConfig

logger = logging.getLogger(__name__)


class YOLOTrainingService:
    """YOLO训练服务类，负责与Ubuntu YOLO API通信"""

    def __init__(self, base_url: str = "http://192.168.5.15:8001"):
        self.base_url = base_url.rstrip('/')
        self.timeout = 300.0  # 5分钟超时

    async def _make_request(
            self,
            method: str,
            endpoint: str,
            **kwargs
    ) -> Dict[str, Any]:
        """发送HTTP请求到Ubuntu YOLO服务"""
        url = f"{self.base_url}{endpoint}"

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.request(method, url, **kwargs)
                response.raise_for_status()
                return response.json()

        except httpx.ConnectError:
            logger.error(f"无法连接到Ubuntu YOLO服务: {url}")
            raise HTTPException(
                status_code=503,
                detail="Ubuntu YOLO服务连接失败，请检查服务是否正常运行"
            )
        except httpx.TimeoutException:
            logger.error(f"请求Ubuntu YOLO服务超时: {url}")
            raise HTTPException(
                status_code=504,
                detail="Ubuntu YOLO服务响应超时"
            )
        except httpx.HTTPStatusError as e:
            # 获取详细的错误信息
            error_detail = ""
            try:
                error_response = e.response.json()
                error_detail = f"详细错误: {error_response}"
            except:
                error_detail = f"错误内容: {e.response.text}"

            logger.error(f"Ubuntu YOLO服务返回错误: {e.response.status_code}, URL: {url}, {error_detail}")

            # 如果是422错误，提供更具体的错误信息
            if e.response.status_code == 422:
                raise HTTPException(
                    status_code=422,
                    detail=f"Ubuntu YOLO服务参数验证失败，可能是数据库未配置或参数格式错误。{error_detail}"
                )
            else:
                raise HTTPException(
                    status_code=e.response.status_code,
                    detail=f"Ubuntu YOLO服务错误: {error_detail}"
                )
        except Exception as e:
            logger.error(f"调用Ubuntu YOLO服务时发生未知错误: {str(e)}")
            raise HTTPException(
                status_code=500,
                detail=f"服务调用失败: {str(e)}"
            )

    async def check_health(self) -> Dict[str, Any]:
        """检查Ubuntu YOLO服务健康状态"""
        try:
            return await self._make_request("GET", "/")
        except Exception as e:
            logger.error(f"Ubuntu YOLO服务健康检查失败: {str(e)}")
            # 尝试检查根路径
            try:
                return await self._make_request("GET", "/health")
            except:
                # 如果都失败了，返回基本的连接测试结果
                raise HTTPException(
                    status_code=503,
                    detail="Ubuntu YOLO服务不可用，请检查服务是否运行以及数据库配置"
                )

    async def upload_dataset(
            self,
            dataset_name: str,
            files: List[UploadFile]
    ) -> Dict[str, Any]:
        """上传训练数据集到Ubuntu服务器"""
        try:
            # 准备文件数据
            files_data = []
            for file in files:
                content = await file.read()
                files_data.append(
                    ("files", (file.filename, content, file.content_type or "application/octet-stream"))
                )
                await file.seek(0)  # 重置文件指针

            # 根据错误信息，dataset_name应该作为查询参数传递
            return await self._make_request(
                "POST",
                "/api/v1/upload-dataset",
                params={"dataset_name": dataset_name},  # 作为查询参数
                files=files_data
            )
        except Exception as e:
            logger.error(f"上传数据集失败: {dataset_name}, 错误: {str(e)}")
            raise

    async def create_dataset_config(
            self,
            dataset_name: str,
            classes: List[str]
    ) -> Dict[str, Any]:
        """创建数据集配置文件"""
        try:
            # 根据错误信息，dataset_name应该作为查询参数，classes作为请求体
            return await self._make_request(
                "POST",
                "/api/v1/create-dataset-config",
                params={"dataset_name": dataset_name},  # 作为查询参数
                json=classes  # 直接传递classes列表作为JSON请求体
            )
        except Exception as e:
            logger.error(f"创建数据集配置失败: {dataset_name}, 错误: {str(e)}")
            raise

    async def start_training(self, config: YOLOTrainingConfig) -> Dict[str, Any]:
        """开始训练任务"""
        return await self._make_request(
            "POST",
            "/api/v1/start-training",
            json=config.dict()
        )

    async def get_training_status(self, task_id: str) -> Dict[str, Any]:
        """获取训练任务状态"""
        return await self._make_request(
            "GET",
            f"/api/v1/training-status/{task_id}"
        )

    async def list_training_tasks(self) -> Dict[str, Any]:
        """列出所有训练任务"""
        return await self._make_request("GET", "/api/v1/training-tasks")

    async def predict_image(
            self,
            model_id: str,
            image_file: UploadFile
    ) -> Dict[str, Any]:
        """使用训练好的模型进行图像预测"""
        content = await image_file.read()
        files = {"file": (image_file.filename, content, image_file.content_type)}
        params = {"model_id": model_id}

        return await self._make_request(
            "POST",
            "/api/v1/predict",
            files=files,
            params=params
        )

    async def list_models(self) -> Dict[str, Any]:
        """列出所有可用模型"""
        return await self._make_request("GET", "/api/v1/models")


# 创建全局服务实例
yolo_service = YOLOTrainingService()