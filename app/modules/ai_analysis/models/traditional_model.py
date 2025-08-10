import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from typing import Dict, Tuple
import logging

from .base_model import BaseComparisonModel

logger = logging.getLogger(__name__)


class TraditionalModel(BaseComparisonModel):
    """传统图像对比模型，基于SSIM、直方图和特征匹配"""

    def __init__(self):
        super().__init__(
            model_id="traditional",
            name="传统对比模型",
            description="基于SSIM、直方图和SIFT特征匹配的综合对比方法"
        )

        # 初始化SIFT特征检测器
        self.sift = cv2.SIFT_create()

        # FLANN匹配器参数
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        self.flann = cv2.FlannBasedMatcher(index_params, search_params)

    def preprocess(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """预处理图像"""
        # 确保图像大小相同
        target_size = (800, 600)
        img1_resized = cv2.resize(img1, target_size, interpolation=cv2.INTER_AREA)
        img2_resized = cv2.resize(img2, target_size, interpolation=cv2.INTER_AREA)

        return img1_resized, img2_resized

    def preprocess_single(self, image: np.ndarray, target_size: Tuple[int, int] = (800, 600)) -> Tuple[
        np.ndarray, np.ndarray]:
        """预处理单张图像，返回彩色图和灰度图"""
        # 调整大小
        resized = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)

        # 转换为灰度图
        if len(resized.shape) == 3:
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        else:
            gray = resized
            resized = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        # 高斯滤波去噪
        gray_denoised = cv2.GaussianBlur(gray, (5, 5), 0)

        return resized, gray_denoised

    def calculate_ssim(self, img1_gray: np.ndarray, img2_gray: np.ndarray) -> float:
        """计算结构相似性指数(SSIM)"""
        try:
            # 确保图像大小相同
            if img1_gray.shape != img2_gray.shape:
                img2_gray = cv2.resize(img2_gray, (img1_gray.shape[1], img1_gray.shape[0]))

            # 计算SSIM
            score, _ = ssim(img1_gray, img2_gray, full=True)
            return float(score)
        except Exception as e:
            logger.error(f"SSIM计算错误: {str(e)}")
            return 0.0

    def calculate_histogram_similarity(self, img1_color: np.ndarray, img2_color: np.ndarray) -> float:
        """计算直方图相似度"""
        try:
            # 转换到HSV颜色空间
            hsv1 = cv2.cvtColor(img1_color, cv2.COLOR_BGR2HSV)
            hsv2 = cv2.cvtColor(img2_color, cv2.COLOR_BGR2HSV)

            # 计算直方图
            # H通道：50个bin，S和V通道：60个bin
            hist1 = cv2.calcHist([hsv1], [0, 1, 2], None, [50, 60, 60], [0, 180, 0, 256, 0, 256])
            hist1 = cv2.normalize(hist1, hist1).flatten()

            hist2 = cv2.calcHist([hsv2], [0, 1, 2], None, [50, 60, 60], [0, 180, 0, 256, 0, 256])
            hist2 = cv2.normalize(hist2, hist2).flatten()

            # 使用相关性方法比较直方图
            score = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)

            # 确保得分在0-1之间
            return float(max(0, min(1, score)))
        except Exception as e:
            logger.error(f"直方图计算错误: {str(e)}")
            return 0.0

    def calculate_feature_similarity(self, img1_color: np.ndarray, img2_color: np.ndarray) -> float:
        """计算基于SIFT特征的相似度"""
        try:
            # 转为灰度图
            gray1 = cv2.cvtColor(img1_color, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(img2_color, cv2.COLOR_BGR2GRAY)

            # 检测特征点和描述符
            kp1, des1 = self.sift.detectAndCompute(gray1, None)
            kp2, des2 = self.sift.detectAndCompute(gray2, None)

            # 如果特征点太少，返回低分
            if des1 is None or des2 is None:
                return 0.0

            if len(des1) < 10 or len(des2) < 10:
                return 0.0

            # 使用FLANN进行特征匹配
            matches = self.flann.knnMatch(des1, des2, k=2)

            # 使用Lowe's ratio test筛选好的匹配
            good_matches = []
            for match_pair in matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < 0.7 * n.distance:
                        good_matches.append(m)

            # 计算相似度分数
            # 基于好的匹配数量占总特征点的比例
            max_matches = min(len(kp1), len(kp2))
            if max_matches > 0:
                score = len(good_matches) / max_matches
            else:
                score = 0.0

            # 限制最大值为1
            return float(min(1.0, score))

        except Exception as e:
            logger.error(f"特征匹配错误: {str(e)}")
            return 0.0

    def compare(self, img1: np.ndarray, img2: np.ndarray) -> Dict[str, float]:
        """综合对比两张图像"""
        # 预处理图像
        img1_resized, img2_resized = self.preprocess(img1, img2)

        # 分别处理得到彩色图和灰度图
        img1_color, img1_gray = self.preprocess_single(img1_resized)
        img2_color, img2_gray = self.preprocess_single(img2_resized)

        # 计算各项相似度指标
        ssim_score = self.calculate_ssim(img1_gray, img2_gray)
        histogram_score = self.calculate_histogram_similarity(img1_color, img2_color)
        feature_score = self.calculate_feature_similarity(img1_color, img2_color)

        # 计算加权综合得分
        weights = {
            'ssim': 0.4,
            'histogram': 0.3,
            'feature': 0.3
        }

        total_score = (
                ssim_score * weights['ssim'] +
                histogram_score * weights['histogram'] +
                feature_score * weights['feature']
        )

        return {
            'ssim_score': round(ssim_score, 4),
            'histogram_score': round(histogram_score, 4),
            'feature_score': round(feature_score, 4),
            'total_score': round(total_score, 4)
        }

    def get_score_explanation(self) -> Dict[str, str]:
        """获取各项得分的说明"""
        return {
            'ssim_score': '结构相似性指数，评估图像的亮度、对比度和结构相似性',
            'histogram_score': '颜色直方图相似度，评估图像颜色分布的相似程度',
            'feature_score': '特征点匹配度，评估图像关键特征的相似程度',
            'total_score': '综合得分（SSIM×40% + 直方图×30% + 特征×30%）'
        }

    def get_scoring_weights(self) -> Dict[str, float]:
        """获取评分权重配置"""
        return {
            'ssim_score': 0.4,
            'histogram_score': 0.3,
            'feature_score': 0.3
        }
