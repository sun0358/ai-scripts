# backend/app/common/storage.py

import os
import aiofiles
from pathlib import Path
from typing import Union
import uuid
from datetime import datetime

from app.core.config import settings


class StorageService:
    """文件存储服务"""

    def __init__(self):
        self.base_path = settings.base_dir / settings.upload_dir
        self.base_path.mkdir(exist_ok=True)

    async def save_file(self, file_data: bytes, filename: str, subdir: str = "") -> str:
        """保存文件"""
        # 创建子目录
        if subdir:
            dir_path = self.base_path / subdir
            dir_path.mkdir(parents=True, exist_ok=True)
        else:
            dir_path = self.base_path

        # 生成唯一文件名
        file_ext = Path(filename).suffix
        unique_name = f"{uuid.uuid4()}{file_ext}"
        file_path = dir_path / unique_name

        # 异步写入文件
        async with aiofiles.open(file_path, 'wb') as f:
            await f.write(file_data)

        # 返回相对路径
        relative_path = file_path.relative_to(self.base_path)
        return str(relative_path).replace('\\', '/')

    async def save_image(self, image_data, filename: str) -> str:
        """保存图像（numpy数组）"""
        import cv2
        import tempfile

        # 保存到临时文件
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            cv2.imwrite(tmp.name, image_data)
            tmp_path = tmp.name

        # 读取并保存
        async with aiofiles.open(tmp_path, 'rb') as f:
            file_data = await f.read()

        # 删除临时文件
        os.unlink(tmp_path)

        # 保存到存储
        return await self.save_file(file_data, filename)

    def get_full_path(self, relative_path: str) -> Path:
        """获取完整路径"""
        return self.base_path / relative_path

    def get_url(self, relative_path: str) -> str:
        """获取访问URL"""
        return f"/uploads/{relative_path}"