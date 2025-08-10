# 文件路径: backend/app/modules/dataset_generator/services/generator_service.py

import os
import cv2
import numpy as np
import pandas as pd
import json
import yaml
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import random
from datetime import datetime, timedelta
import shutil
import zipfile
import asyncio
from concurrent.futures import ThreadPoolExecutor

from ..schemas import (
    DatasetType, ObjectClass, ImageGenerationConfig,
    TimeSeriesConfig, DatasetGenerationRequest
)


class DatasetGeneratorService:
    """通用数据集生成服务"""

    def __init__(self, workspace_dir: str = "/tmp/dataset_generator"):
        self.workspace = Path(workspace_dir)
        self.workspace.mkdir(exist_ok=True)
        self.executor = ThreadPoolExecutor(max_workers=4)

    async def generate_dataset(
            self,
            request: DatasetGenerationRequest,
            task_id: str
    ) -> Dict[str, Any]:
        """生成数据集的主入口"""

        # 创建工作目录
        dataset_dir = self.workspace / task_id / request.dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)

        # 设置随机种子
        if request.random_seed:
            random.seed(request.random_seed)
            np.random.seed(request.random_seed)

        # 根据数据集类型调用相应的生成方法
        if request.dataset_type in [DatasetType.YOLO, DatasetType.SSD,
                                    DatasetType.COCO, DatasetType.PASCAL_VOC]:
            result = await self._generate_object_detection_dataset(
                request, dataset_dir, task_id
            )
        elif request.dataset_type in [DatasetType.LSTM, DatasetType.TIME_SERIES]:
            result = await self._generate_timeseries_dataset(
                request, dataset_dir, task_id
            )
        else:
            raise ValueError(f"不支持的数据集类型: {request.dataset_type}")

        # 打包数据集
        zip_path = await self._package_dataset(dataset_dir, task_id)

        return {
            "dataset_path": str(dataset_dir),
            "zip_path": str(zip_path),
            "statistics": result.get("statistics", {}),
            "preview_images": result.get("preview_images", [])
        }

    async def _generate_object_detection_dataset(
            self,
            request: DatasetGenerationRequest,
            dataset_dir: Path,
            task_id: str
    ) -> Dict[str, Any]:
        """生成目标检测数据集"""

        config = request.image_config or ImageGenerationConfig()
        classes = request.object_classes or self._get_default_classes()

        # 创建目录结构
        if request.dataset_type == DatasetType.YOLO:
            self._create_yolo_structure(dataset_dir)
        elif request.dataset_type == DatasetType.COCO:
            self._create_coco_structure(dataset_dir)
        elif request.dataset_type == DatasetType.PASCAL_VOC:
            self._create_voc_structure(dataset_dir)

        # 生成图像和标注
        statistics = {
            "total_images": 0,
            "total_objects": 0,
            "class_distribution": {cls.name: 0 for cls in classes}
        }

        preview_images = []
        train_count = int(config.num_images * config.train_val_split)

        for i in range(config.num_images):
            is_train = i < train_count

            # 生成合成图像和标注
            image, annotations = self._generate_synthetic_image_with_objects(
                config, classes, i
            )

            # 保存图像和标注
            if request.dataset_type == DatasetType.YOLO:
                self._save_yolo_data(dataset_dir, image, annotations, i, is_train)
            elif request.dataset_type == DatasetType.COCO:
                self._save_coco_data(dataset_dir, image, annotations, i, is_train)
            elif request.dataset_type == DatasetType.PASCAL_VOC:
                self._save_voc_data(dataset_dir, image, annotations, i, is_train, config)

            # 更新统计信息
            statistics["total_images"] += 1
            statistics["total_objects"] += len(annotations)
            for ann in annotations:
                statistics["class_distribution"][classes[ann["class_id"]].name] += 1

            # 保存预览图
            if i < 5:
                preview_path = dataset_dir / "previews" / f"preview_{i}.jpg"
                preview_path.parent.mkdir(exist_ok=True)
                cv2.imwrite(str(preview_path), image)
                preview_images.append(str(preview_path))

            # 更新进度
            await self._update_progress(task_id, (i + 1) / config.num_images * 100)

        # 创建数据集配置文件
        self._create_dataset_config(dataset_dir, request, classes, statistics)

        return {
            "statistics": statistics,
            "preview_images": preview_images
        }

    def _generate_synthetic_image_with_objects(
            self,
            config: ImageGenerationConfig,
            classes: List[ObjectClass],
            image_id: int
    ) -> Tuple[np.ndarray, List[Dict]]:
        """生成带有目标的合成图像"""

        # 创建背景
        image = self._create_background(
            config.image_width,
            config.image_height,
            config.background_type
        )

        # 随机确定目标数量
        num_objects = random.randint(
            config.min_objects_per_image,
            config.max_objects_per_image
        )

        annotations = []

        for _ in range(num_objects):
            # 随机选择类别
            obj_class = random.choice(classes)

            # 随机生成位置和大小
            x = random.randint(50, config.image_width - 150)
            y = random.randint(50, config.image_height - 150)
            w = random.randint(50, min(200, config.image_width - x))
            h = random.randint(50, min(200, config.image_height - y))

            # 绘制目标（简单的彩色矩形和圆形组合）
            if random.choice([True, False]):
                # 矩形
                cv2.rectangle(image, (x, y), (x + w, y + h), obj_class.color, -1)
                cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 0), 2)
            else:
                # 圆形
                center = (x + w // 2, y + h // 2)
                radius = min(w, h) // 2
                cv2.circle(image, center, radius, obj_class.color, -1)
                cv2.circle(image, center, radius, (0, 0, 0), 2)

            # 添加类别标签
            cv2.putText(
                image, obj_class.name,
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 2
            )

            # 记录标注
            annotations.append({
                "class_id": obj_class.id,
                "class_name": obj_class.name,
                "bbox": [x, y, w, h],  # [x, y, width, height]
                "bbox_normalized": [
                    (x + w / 2) / config.image_width,  # center_x
                    (y + h / 2) / config.image_height,  # center_y
                    w / config.image_width,  # width
                    h / config.image_height  # height
                ]
            })

        # 应用数据增强
        if config.augmentation:
            image = self._apply_augmentation(image)

        return image, annotations

    def _create_background(self, width: int, height: int, bg_type: str) -> np.ndarray:
        """创建背景图像"""
        if bg_type == "noise":
            # 噪声背景
            bg = np.random.randint(180, 255, (height, width, 3), dtype=np.uint8)
        elif bg_type == "gradient":
            # 渐变背景
            bg = np.zeros((height, width, 3), dtype=np.uint8)
            for i in range(height):
                bg[i, :] = [
                    int(255 * (i / height)),
                    int(255 * (1 - i / height)),
                    128
                ]
        elif bg_type == "pattern":
            # 图案背景
            bg = np.ones((height, width, 3), dtype=np.uint8) * 200
            # 添加网格
            for i in range(0, height, 50):
                cv2.line(bg, (0, i), (width, i), (180, 180, 180), 1)
            for i in range(0, width, 50):
                cv2.line(bg, (i, 0), (i, height), (180, 180, 180), 1)
        else:
            # 纯色背景
            bg = np.ones((height, width, 3), dtype=np.uint8) * 230

        return bg

    def _apply_augmentation(self, image: np.ndarray) -> np.ndarray:
        """应用数据增强"""
        # 随机选择增强方式
        aug_type = random.choice(["brightness", "blur", "noise", "none"])

        if aug_type == "brightness":
            # 亮度调整
            factor = random.uniform(0.8, 1.2)
            image = cv2.convertScaleAbs(image, alpha=factor, beta=0)
        elif aug_type == "blur":
            # 模糊
            kernel_size = random.choice([3, 5])
            image = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        elif aug_type == "noise":
            # 添加噪声
            noise = np.random.randint(-20, 20, image.shape, dtype=np.int16)
            image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        return image

    def _save_yolo_data(
            self,
            dataset_dir: Path,
            image: np.ndarray,
            annotations: List[Dict],
            image_id: int,
            is_train: bool
    ):
        """保存YOLO格式数据"""
        split = "train" if is_train else "val"

        # 保存图像
        img_path = dataset_dir / "images" / split / f"image_{image_id:06d}.jpg"
        cv2.imwrite(str(img_path), image)

        # 保存标注
        label_path = dataset_dir / "labels" / split / f"image_{image_id:06d}.txt"
        with open(label_path, 'w') as f:
            for ann in annotations:
                # YOLO格式: class_id center_x center_y width height (归一化)
                bbox = ann["bbox_normalized"]
                f.write(f"{ann['class_id']} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")

    def _create_yolo_structure(self, dataset_dir: Path):
        """创建YOLO数据集目录结构"""
        dirs = [
            dataset_dir / "images" / "train",
            dataset_dir / "images" / "val",
            dataset_dir / "labels" / "train",
            dataset_dir / "labels" / "val"
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)

    def _create_dataset_config(
            self,
            dataset_dir: Path,
            request: DatasetGenerationRequest,
            classes: List[ObjectClass],
            statistics: Dict
    ):
        """创建数据集配置文件"""

        if request.dataset_type == DatasetType.YOLO:
            # YOLO data.yaml
            config = {
                "path": str(dataset_dir),
                "train": "images/train",
                "val": "images/val",
                "names": {cls.id: cls.name for cls in classes},
                "nc": len(classes)
            }
            with open(dataset_dir / "data.yaml", 'w') as f:
                yaml.dump(config, f, default_flow_style=False)

        # 通用信息文件
        info = {
            "dataset_name": request.dataset_name,
            "dataset_type": request.dataset_type.value,
            "created_at": datetime.now().isoformat(),
            "num_classes": len(classes),
            "classes": [{"id": cls.id, "name": cls.name} for cls in classes],
            "statistics": statistics,
            "generation_config": request.dict()
        }

        with open(dataset_dir / "dataset_info.json", 'w') as f:
            json.dump(info, f, indent=2)

    async def _generate_timeseries_dataset(
            self,
            request: DatasetGenerationRequest,
            dataset_dir: Path,
            task_id: str
    ) -> Dict[str, Any]:
        """生成时序数据集"""

        config = request.timeseries_config or TimeSeriesConfig()

        # 生成时序数据
        data = self._generate_timeseries_data(config)

        # 保存数据
        data_path = dataset_dir / "data.csv"
        data.to_csv(data_path, index=False)

        # 生成训练/验证集划分
        train_size = int(len(data) * 0.8)
        train_data = data[:train_size]
        val_data = data[train_size:]

        train_data.to_csv(dataset_dir / "train.csv", index=False)
        val_data.to_csv(dataset_dir / "val.csv", index=False)

        # 生成可视化
        if request.include_visualization:
            self._create_timeseries_visualization(data, dataset_dir)

        # 创建配置文件
        config_data = {
            "dataset_name": request.dataset_name,
            "dataset_type": "timeseries",
            "sequence_length": config.sequence_length,
            "num_features": config.num_features,
            "num_samples": config.num_samples,
            "train_samples": len(train_data),
            "val_samples": len(val_data),
            "columns": list(data.columns),
            "statistics": {
                "mean": data.mean().to_dict(),
                "std": data.std().to_dict(),
                "min": data.min().to_dict(),
                "max": data.max().to_dict()
            }
        }

        with open(dataset_dir / "config.json", 'w') as f:
            json.dump(config_data, f, indent=2)

        return {
            "statistics": config_data["statistics"],
            "preview_images": []
        }

    def _generate_timeseries_data(self, config: TimeSeriesConfig) -> pd.DataFrame:
        """生成时序数据"""

        # 创建时间索引
        dates = pd.date_range(
            start='2024-01-01',
            periods=config.num_samples,
            freq='H'
        )

        data = {'timestamp': dates}

        # 生成特征
        for i in range(config.num_features):
            if config.trend_type == "linear":
                # 线性趋势
                trend = np.linspace(0, 100, config.num_samples)
            elif config.trend_type == "exponential":
                # 指数趋势
                trend = np.exp(np.linspace(0, 2, config.num_samples))
            elif config.trend_type == "seasonal":
                # 季节性
                t = np.arange(config.num_samples)
                trend = 50 + 20 * np.sin(2 * np.pi * t / 24) + \
                        10 * np.sin(2 * np.pi * t / (24 * 7))
            else:
                # 随机
                trend = np.cumsum(np.random.randn(config.num_samples))

            # 添加噪声
            noise = np.random.normal(0, config.noise_level * np.std(trend), config.num_samples)
            feature_data = trend + noise

            # 添加异常
            if config.anomaly_ratio > 0:
                anomaly_indices = np.random.choice(
                    config.num_samples,
                    int(config.num_samples * config.anomaly_ratio),
                    replace=False
                )
                feature_data[anomaly_indices] *= np.random.uniform(2, 5, len(anomaly_indices))

            data[f'feature_{i}'] = feature_data

        return pd.DataFrame(data)

    def _get_default_classes(self) -> List[ObjectClass]:
        """获取默认类别"""
        return [
            ObjectClass(id=0, name="person", color=[255, 0, 0]),
            ObjectClass(id=1, name="car", color=[0, 255, 0]),
            ObjectClass(id=2, name="bicycle", color=[0, 0, 255]),
            ObjectClass(id=3, name="dog", color=[255, 255, 0]),
            ObjectClass(id=4, name="cat", color=[255, 0, 255])
        ]

    async def _update_progress(self, task_id: str, progress: float):
        """更新任务进度"""
        # 这里应该更新到数据库或缓存
        # 暂时只打印日志
        print(f"Task {task_id}: {progress:.1f}%")

    async def _package_dataset(self, dataset_dir: Path, task_id: str) -> Path:
        """打包数据集为zip文件"""
        zip_path = self.workspace / task_id / f"{dataset_dir.name}.zip"

        def create_zip():
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                for root, dirs, files in os.walk(dataset_dir):
                    for file in files:
                        file_path = Path(root) / file
                        arcname = file_path.relative_to(dataset_dir.parent)
                        zipf.write(file_path, arcname)

        # 在线程池中执行压缩操作
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(self.executor, create_zip)

        return zip_path

    def _create_coco_structure(self, dataset_dir: Path):
        """创建COCO数据集结构"""
        dirs = [
            dataset_dir / "images" / "train",
            dataset_dir / "images" / "val",
            dataset_dir / "annotations"
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)

    def _create_voc_structure(self, dataset_dir: Path):
        """创建Pascal VOC数据集结构"""
        dirs = [
            dataset_dir / "JPEGImages",
            dataset_dir / "Annotations",
            dataset_dir / "ImageSets" / "Main"
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)

    def _save_coco_data(
            self,
            dataset_dir: Path,
            image: np.ndarray,
            annotations: List[Dict],
            image_id: int,
            is_train: bool
    ):
        """保存COCO格式数据"""
        # TODO: 实现COCO格式保存
        pass

    def _save_voc_data(
            self,
            dataset_dir: Path,
            image: np.ndarray,
            annotations: List[Dict],
            image_id: int,
            is_train: bool,
            config: ImageGenerationConfig
    ):
        """保存Pascal VOC格式数据"""
        # TODO: 实现VOC格式保存
        pass

    def _create_timeseries_visualization(self, data: pd.DataFrame, dataset_dir: Path):
        """创建时序数据可视化"""
        # TODO: 实现时序数据可视化
        pass