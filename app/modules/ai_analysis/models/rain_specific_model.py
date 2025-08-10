import cv2
import numpy as np
from typing import Dict, Tuple, List
from scipy import ndimage
from skimage.measure import label, regionprops
import logging

from .base_model import BaseComparisonModel

logger = logging.getLogger(__name__)


class RainSpecificModel(BaseComparisonModel):
    """专门用于降雨图对比的模型"""

    def __init__(self):
        super().__init__(
            model_id="rain_specific",
            name="降雨图专用模型",
            description="针对降雨图特点优化的对比模型，分析降雨强度、覆盖率和空间分布"
        )

        # 定义降雨强度等级（可根据实际情况调整）
        self.intensity_levels = {
            'no_rain': (0, 0.1),  # 无雨
            'light': (0.1, 10),  # 小雨
            'moderate': (10, 25),  # 中雨
            'heavy': (25, 50),  # 大雨
            'extreme': (50, 255)  # 暴雨
        }

        # 颜色映射（假设降雨图使用特定的颜色编码）
        self.rain_colors = {
            'light': (0, 255, 0),  # 绿色 - 小雨
            'moderate': (255, 255, 0),  # 黄色 - 中雨
            'heavy': (255, 128, 0),  # 橙色 - 大雨
            'extreme': (255, 0, 0)  # 红色 - 暴雨
        }

    def preprocess(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """预处理降雨图"""
        # 统一图像大小
        target_size = (800, 600)
        img1_resized = cv2.resize(img1, target_size, interpolation=cv2.INTER_NEAREST)
        img2_resized = cv2.resize(img2, target_size, interpolation=cv2.INTER_NEAREST)

        # 增强对比度
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # 转换为灰度图并增强
        if len(img1_resized.shape) == 3:
            img1_gray = cv2.cvtColor(img1_resized, cv2.COLOR_BGR2GRAY)
            img2_gray = cv2.cvtColor(img2_resized, cv2.COLOR_BGR2GRAY)
        else:
            img1_gray = img1_resized
            img2_gray = img2_resized

        img1_enhanced = clahe.apply(img1_gray)
        img2_enhanced = clahe.apply(img2_gray)

        return img1_enhanced, img2_enhanced

    def extract_rain_mask(self, img: np.ndarray) -> np.ndarray:
        """提取降雨区域掩码"""
        # 使用阈值分割提取降雨区域
        # 假设降雨区域的像素值大于某个阈值
        _, rain_mask = cv2.threshold(img, 10, 255, cv2.THRESH_BINARY)

        # 形态学操作去除噪声
        kernel = np.ones((3, 3), np.uint8)
        rain_mask = cv2.morphologyEx(rain_mask, cv2.MORPH_OPEN, kernel)
        rain_mask = cv2.morphologyEx(rain_mask, cv2.MORPH_CLOSE, kernel)

        return rain_mask

    def analyze_rain_regions(self, img: np.ndarray) -> Dict[str, any]:
        """分析降雨区域特征"""
        # 提取降雨掩码
        rain_mask = self.extract_rain_mask(img)

        # 标记连通区域
        labeled_img = label(rain_mask)
        regions = regionprops(labeled_img, intensity_image=img)

        # 统计降雨特征
        total_area = 0
        intensity_distribution = {level: 0 for level in self.intensity_levels.keys()}
        region_features = []

        for region in regions:
            # 区域面积
            area = region.area
            total_area += area

            # 区域平均强度
            mean_intensity = region.mean_intensity

            # 区域质心
            centroid = region.centroid

            # 区域边界框
            bbox = region.bbox

            # 分类降雨强度
            for level, (min_val, max_val) in self.intensity_levels.items():
                if min_val <= mean_intensity < max_val:
                    intensity_distribution[level] += area
                    break

            region_features.append({
                'area': area,
                'intensity': mean_intensity,
                'centroid': centroid,
                'bbox': bbox
            })

        # 计算总体特征
        image_area = img.shape[0] * img.shape[1]
        coverage_rate = total_area / image_area if image_area > 0 else 0

        # 计算强度分布比例
        if total_area > 0:
            for level in intensity_distribution:
                intensity_distribution[level] /= total_area

        return {
            'coverage_rate': coverage_rate,
            'intensity_distribution': intensity_distribution,
            'num_regions': len(regions),
            'regions': region_features,
            'total_rain_area': total_area
        }

    def calculate_coverage_similarity(self, coverage1: float, coverage2: float) -> float:
        """计算降雨覆盖率相似度"""
        # 使用1减去覆盖率差异的绝对值
        diff = abs(coverage1 - coverage2)
        similarity = 1 - min(diff, 1.0)  # 限制最大差异为1
        return similarity

    def calculate_intensity_distribution_similarity(
            self,
            dist1: Dict[str, float],
            dist2: Dict[str, float]
    ) -> float:
        """计算降雨强度分布相似度"""
        # 不同降雨强度的权重（暴雨权重更高）
        weights = {
            'no_rain': 0.5,
            'light': 1.0,
            'moderate': 2.0,
            'heavy': 3.0,
            'extreme': 4.0
        }

        total_weight = 0
        weighted_similarity = 0

        for level in self.intensity_levels.keys():
            weight = weights.get(level, 1.0)
            val1 = dist1.get(level, 0)
            val2 = dist2.get(level, 0)

            # 计算该强度级别的相似度
            if val1 + val2 > 0:
                level_similarity = 1 - abs(val1 - val2) / (val1 + val2)
            else:
                level_similarity = 1.0  # 两者都为0，认为完全相似

            weighted_similarity += level_similarity * weight
            total_weight += weight

        return weighted_similarity / total_weight if total_weight > 0 else 0

    def calculate_spatial_correlation(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """计算空间相关性"""
        try:
            # 标准化图像
            img1_norm = cv2.normalize(img1.astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)
            img2_norm = cv2.normalize(img2.astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)

            # 计算互相关
            correlation = cv2.matchTemplate(img1_norm, img2_norm, cv2.TM_CCORR_NORMED)

            # 取最大相关值
            return float(np.max(correlation))
        except Exception as e:
            logger.error(f"空间相关性计算错误: {str(e)}")
            return 0.0

    def calculate_center_of_mass_distance(self, regions1: List, regions2: List) -> float:
        """计算降雨中心的距离相似度"""
        if not regions1 or not regions2:
            return 0.0

        # 计算加权质心（以面积为权重）
        def weighted_centroid(regions):
            total_area = sum(r['area'] for r in regions)
            if total_area == 0:
                return None

            cx = sum(r['centroid'][1] * r['area'] for r in regions) / total_area
            cy = sum(r['centroid'][0] * r['area'] for r in regions) / total_area
            return (cx, cy)

        centroid1 = weighted_centroid(regions1)
        centroid2 = weighted_centroid(regions2)

        if centroid1 is None or centroid2 is None:
            return 0.0

        # 计算距离
        distance = np.sqrt((centroid1[0] - centroid2[0]) ** 2 + (centroid1[1] - centroid2[1]) ** 2)

        # 归一化距离（相对于图像对角线）
        img_diagonal = np.sqrt(800 ** 2 + 600 ** 2)  # 基于预设的图像大小
        normalized_distance = distance / img_diagonal

        # 转换为相似度（距离越小，相似度越高）
        similarity = 1 / (1 + normalized_distance)

        return similarity

    def compare(self, img1: np.ndarray, img2: np.ndarray) -> Dict[str, float]:
        """对比降雨图"""
        # 预处理
        img1_processed, img2_processed = self.preprocess(img1, img2)

        # 分析降雨区域
        rain1 = self.analyze_rain_regions(img1_processed)
        rain2 = self.analyze_rain_regions(img2_processed)

        # 计算各项相似度指标
        coverage_similarity = self.calculate_coverage_similarity(
            rain1['coverage_rate'],
            rain2['coverage_rate']
        )

        intensity_similarity = self.calculate_intensity_distribution_similarity(
            rain1['intensity_distribution'],
            rain2['intensity_distribution']
        )

        spatial_correlation = self.calculate_spatial_correlation(
            img1_processed,
            img2_processed
        )

        center_similarity = self.calculate_center_of_mass_distance(
            rain1['regions'][:10],  # 只考虑最大的10个区域
            rain2['regions'][:10]
        )

        # 综合得分（可调整权重）
        weights = {
            'coverage': 0.25,
            'intensity': 0.35,
            'spatial': 0.25,
            'center': 0.15
        }

        total_score = (
                coverage_similarity * weights['coverage'] +
                intensity_similarity * weights['intensity'] +
                spatial_correlation * weights['spatial'] +
                center_similarity * weights['center']
        )

        return {
            'coverage_similarity': round(coverage_similarity, 4),
            'intensity_similarity': round(intensity_similarity, 4),
            'spatial_correlation': round(spatial_correlation, 4),
            'center_similarity': round(center_similarity, 4),
            'total_score': round(total_score, 4),
            # 额外信息
            'coverage_rate_1': round(rain1['coverage_rate'], 4),
            'coverage_rate_2': round(rain2['coverage_rate'], 4),
            'num_regions_1': rain1['num_regions'],
            'num_regions_2': rain2['num_regions']
        }

    def get_score_explanation(self) -> Dict[str, str]:
        """获取各项得分的说明"""
        return {
            'coverage_similarity': '降雨覆盖率相似度，评估降雨范围的一致性',
            'intensity_similarity': '降雨强度分布相似度，评估不同强度降雨的比例是否相似',
            'spatial_correlation': '空间相关性，评估降雨区域的空间位置匹配程度',
            'center_similarity': '降雨中心相似度，评估主要降雨区域的位置是否一致',
            'total_score': '综合得分（覆盖率×25% + 强度×35% + 空间×25% + 中心×15%）'
        }

    def get_scoring_weights(self) -> Dict[str, float]:
        """获取评分权重配置"""
        return {
            'coverage_similarity': 0.25,
            'intensity_similarity': 0.35,
            'spatial_correlation': 0.25,
            'center_similarity': 0.15
        }
