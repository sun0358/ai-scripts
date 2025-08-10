# 文件路径: backend/app/modules/dataset_generator/services/converter_service.py

import os
import json
import yaml
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Any, List
import cv2
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
import asyncio

from ..schemas import ConversionRequest


class DatasetConverterService:
    """数据集格式转换服务"""

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=4)

    async def convert_dataset(
            self,
            request: ConversionRequest,
            task_id: str
    ) -> Dict[str, Any]:
        """转换数据集格式"""

        source_path = Path(request.dataset_path)
        if not source_path.exists():
            raise ValueError(f"源数据集路径不存在: {source_path}")

        # 确定输出路径
        if request.output_path:
            output_path = Path(request.output_path)
        else:
            output_path = source_path.parent / f"{source_path.name}_{request.target_format}"

        output_path.mkdir(parents=True, exist_ok=True)

        # 根据格式组合选择转换方法
        converter_key = f"{request.source_format}_to_{request.target_format}"

        converters = {
            "yolo_to_coco": self._yolo_to_coco,
            "yolo_to_voc": self._yolo_to_voc,
            "coco_to_yolo": self._coco_to_yolo,
            "voc_to_yolo": self._voc_to_yolo,
            "voc_to_coco": self._voc_to_coco,
            "coco_to_voc": self._coco_to_voc,
        }

        if converter_key not in converters:
            raise ValueError(f"不支持的格式转换: {request.source_format} -> {request.target_format}")

        # 执行转换
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            self.executor,
            converters[converter_key],
            source_path,
            output_path
        )

        return {
            "output_path": str(output_path),
            "files_converted": result.get("files_converted", 0),
            "format": request.target_format
        }

    def _yolo_to_coco(self, source_path: Path, output_path: Path) -> Dict[str, Any]:
        """YOLO格式转COCO格式"""

        # COCO格式基础结构
        coco_format = {
            "images": [],
            "annotations": [],
            "categories": []
        }

        # 读取YOLO配置
        yaml_path = source_path / "data.yaml"
        if not yaml_path.exists():
            yaml_path = source_path / "dataset.yaml"

        if yaml_path.exists():
            with open(yaml_path, 'r') as f:
                yolo_config = yaml.safe_load(f)

            # 创建类别
            if 'names' in yolo_config:
                for idx, name in yolo_config['names'].items():
                    coco_format['categories'].append({
                        "id": idx,
                        "name": name,
                        "supercategory": "object"
                    })

        # 处理图像和标注
        annotation_id = 1
        image_id = 1
        files_converted = 0

        for split in ['train', 'val']:
            images_dir = source_path / 'images' / split
            labels_dir = source_path / 'labels' / split

            if not images_dir.exists():
                continue

            # 创建输出目录
            output_images_dir = output_path / 'images' / split
            output_images_dir.mkdir(parents=True, exist_ok=True)

            split_annotations = {
                "images": [],
                "annotations": [],
                "categories": coco_format['categories']
            }

            for image_file in images_dir.glob('*.jpg'):
                # 复制图像
                output_image_path = output_images_dir / image_file.name
                import shutil
                shutil.copy2(image_file, output_image_path)

                # 读取图像信息
                img = cv2.imread(str(image_file))
                height, width = img.shape[:2]

                # 添加图像信息
                image_info = {
                    "id": image_id,
                    "file_name": image_file.name,
                    "width": width,
                    "height": height
                }
                split_annotations['images'].append(image_info)

                # 读取对应的标注文件
                label_file = labels_dir / f"{image_file.stem}.txt"
                if label_file.exists():
                    with open(label_file, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) == 5:
                                class_id, cx, cy, w, h = map(float, parts)

                                # 转换为COCO格式（左上角坐标和宽高）
                                x = (cx - w / 2) * width
                                y = (cy - h / 2) * height
                                bbox_width = w * width
                                bbox_height = h * height

                                annotation = {
                                    "id": annotation_id,
                                    "image_id": image_id,
                                    "category_id": int(class_id),
                                    "bbox": [x, y, bbox_width, bbox_height],
                                    "area": bbox_width * bbox_height,
                                    "iscrowd": 0
                                }
                                split_annotations['annotations'].append(annotation)
                                annotation_id += 1

                image_id += 1
                files_converted += 1

            # 保存标注文件
            annotations_file = output_path / 'annotations' / f'instances_{split}.json'
            annotations_file.parent.mkdir(exist_ok=True)
            with open(annotations_file, 'w') as f:
                json.dump(split_annotations, f, indent=2)

        return {"files_converted": files_converted}

    def _coco_to_yolo(self, source_path: Path, output_path: Path) -> Dict[str, Any]:
        """COCO格式转YOLO格式"""

        # 创建YOLO目录结构
        for split in ['train', 'val']:
            (output_path / 'images' / split).mkdir(parents=True, exist_ok=True)
            (output_path / 'labels' / split).mkdir(parents=True, exist_ok=True)

        files_converted = 0
        category_names = {}

        # 处理每个split
        for split in ['train', 'val']:
            annotation_file = source_path / 'annotations' / f'instances_{split}.json'
            if not annotation_file.exists():
                continue

            with open(annotation_file, 'r') as f:
                coco_data = json.load(f)

            # 提取类别信息
            for cat in coco_data['categories']:
                category_names[cat['id']] = cat['name']

            # 创建图像ID到信息的映射
            image_info = {img['id']: img for img in coco_data['images']}

            # 创建图像ID到标注的映射
            image_annotations = {}
            for ann in coco_data['annotations']:
                img_id = ann['image_id']
                if img_id not in image_annotations:
                    image_annotations[img_id] = []
                image_annotations[img_id].append(ann)

            # 处理每张图像
            for img_id, img_data in image_info.items():
                # 复制图像
                src_image = source_path / 'images' / split / img_data['file_name']
                if src_image.exists():
                    dst_image = output_path / 'images' / split / img_data['file_name']
                    import shutil
                    shutil.copy2(src_image, dst_image)

                    # 创建YOLO标注文件
                    label_file = output_path / 'labels' / split / f"{Path(img_data['file_name']).stem}.txt"

                    with open(label_file, 'w') as f:
                        if img_id in image_annotations:
                            for ann in image_annotations[img_id]:
                                # COCO bbox: [x, y, width, height]
                                x, y, w, h = ann['bbox']

                                # 转换为YOLO格式（归一化的中心坐标和宽高）
                                cx = (x + w / 2) / img_data['width']
                                cy = (y + h / 2) / img_data['height']
                                nw = w / img_data['width']
                                nh = h / img_data['height']

                                f.write(f"{ann['category_id']} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")

                    files_converted += 1

        # 创建YOLO配置文件
        yolo_config = {
            'path': str(output_path),
            'train': 'images/train',
            'val': 'images/val',
            'names': category_names,
            'nc': len(category_names)
        }

        with open(output_path / 'data.yaml', 'w') as f:
            yaml.dump(yolo_config, f, default_flow_style=False)

        return {"files_converted": files_converted}

    def _yolo_to_voc(self, source_path: Path, output_path: Path) -> Dict[str, Any]:
        """YOLO格式转Pascal VOC格式"""

        # 创建VOC目录结构
        (output_path / 'JPEGImages').mkdir(parents=True, exist_ok=True)
        (output_path / 'Annotations').mkdir(parents=True, exist_ok=True)
        (output_path / 'ImageSets' / 'Main').mkdir(parents=True, exist_ok=True)

        # 读取YOLO配置获取类别名称
        class_names = {}
        yaml_path = source_path / "data.yaml"
        if yaml_path.exists():
            with open(yaml_path, 'r') as f:
                yolo_config = yaml.safe_load(f)
                if 'names' in yolo_config:
                    class_names = yolo_config['names']

        files_converted = 0
        train_files = []
        val_files = []

        # 处理每个split
        for split in ['train', 'val']:
            images_dir = source_path / 'images' / split
            labels_dir = source_path / 'labels' / split

            if not images_dir.exists():
                continue

            for image_file in images_dir.glob('*.jpg'):
                # 复制图像到JPEGImages
                dst_image = output_path / 'JPEGImages' / image_file.name
                import shutil
                shutil.copy2(image_file, dst_image)

                # 读取图像信息
                img = cv2.imread(str(image_file))
                height, width, channels = img.shape

                # 创建XML标注
                annotation = self._create_voc_xml(
                    image_file.name,
                    width,
                    height,
                    channels
                )

                # 读取YOLO标注
                label_file = labels_dir / f"{image_file.stem}.txt"
                if label_file.exists():
                    with open(label_file, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) == 5:
                                class_id, cx, cy, w, h = map(float, parts)

                                # 转换为VOC格式（像素坐标）
                                xmin = int((cx - w / 2) * width)
                                ymin = int((cy - h / 2) * height)
                                xmax = int((cx + w / 2) * width)
                                ymax = int((cy + h / 2) * height)

                                # 确保坐标在图像范围内
                                xmin = max(0, xmin)
                                ymin = max(0, ymin)
                                xmax = min(width - 1, xmax)
                                ymax = min(height - 1, ymax)

                                # 添加对象
                                object_elem = ET.SubElement(annotation, 'object')
                                ET.SubElement(object_elem, 'name').text = class_names.get(int(class_id),
                                                                                          f'class_{int(class_id)}')
                                ET.SubElement(object_elem, 'pose').text = 'Unspecified'
                                ET.SubElement(object_elem, 'truncated').text = '0'
                                ET.SubElement(object_elem, 'difficult').text = '0'

                                bbox_elem = ET.SubElement(object_elem, 'bndbox')
                                ET.SubElement(bbox_elem, 'xmin').text = str(xmin)
                                ET.SubElement(bbox_elem, 'ymin').text = str(ymin)
                                ET.SubElement(bbox_elem, 'xmax').text = str(xmax)
                                ET.SubElement(bbox_elem, 'ymax').text = str(ymax)

                # 保存XML文件
                xml_path = output_path / 'Annotations' / f"{image_file.stem}.xml"
                tree = ET.ElementTree(annotation)
                tree.write(xml_path, encoding='utf-8', xml_declaration=True)

                # 记录文件名
                if split == 'train':
                    train_files.append(image_file.stem)
                else:
                    val_files.append(image_file.stem)

                files_converted += 1

        # 创建ImageSets文件
        with open(output_path / 'ImageSets' / 'Main' / 'train.txt', 'w') as f:
            f.write('\n'.join(train_files))

        with open(output_path / 'ImageSets' / 'Main' / 'val.txt', 'w') as f:
            f.write('\n'.join(val_files))

        return {"files_converted": files_converted}

    def _create_voc_xml(self, filename: str, width: int, height: int, channels: int) -> ET.Element:
        """创建VOC XML基础结构"""
        annotation = ET.Element('annotation')

        ET.SubElement(annotation, 'folder').text = 'JPEGImages'
        ET.SubElement(annotation, 'filename').text = filename

        source = ET.SubElement(annotation, 'source')
        ET.SubElement(source, 'database').text = 'Generated Dataset'
        ET.SubElement(source, 'annotation').text = 'PASCAL VOC'
        ET.SubElement(source, 'image').text = 'generated'

        size = ET.SubElement(annotation, 'size')
        ET.SubElement(size, 'width').text = str(width)
        ET.SubElement(size, 'height').text = str(height)
        ET.SubElement(size, 'depth').text = str(channels)

        ET.SubElement(annotation, 'segmented').text = '0'

        return annotation

    def _voc_to_yolo(self, source_path: Path, output_path: Path) -> Dict[str, Any]:
        """Pascal VOC格式转YOLO格式"""
        # TODO: 实现VOC到YOLO的转换
        return {"files_converted": 0}

    def _voc_to_coco(self, source_path: Path, output_path: Path) -> Dict[str, Any]:
        """Pascal VOC格式转COCO格式"""
        # TODO: 实现VOC到COCO的转换
        return {"files_converted": 0}

    def _coco_to_voc(self, source_path: Path, output_path: Path) -> Dict[str, Any]:
        """COCO格式转Pascal VOC格式"""
        # TODO: 实现COCO到VOC的转换
        return {"files_converted": 0}