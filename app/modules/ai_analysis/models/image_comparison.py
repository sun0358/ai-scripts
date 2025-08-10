import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)

class ImageComparisonService:
    """图像对比服务"""
    
    def __init__(self):
        # SIFT特征检测器
        self.sift = cv2.SIFT_create()
        # FLANN匹配器参数
        self.flann_index_kdtree = 1
        index_params = dict(algorithm=self.flann_index_kdtree, trees=5)
        search_params = dict(checks=50)
        self.flann = cv2.FlannBasedMatcher(index_params, search_params)
    
    def preprocess_image(self, image: np.ndarray, target_size: Tuple[int, int] = (800, 600)) -> np.ndarray:
        """预处理图像：调整大小、去噪等"""
        # 调整图像大小
        resized = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
        
        # 转换为灰度图（用于某些算法）
        if len(resized.shape) == 3:
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        else:
            gray = resized
            
        # 高斯滤波去噪
        denoised = cv2.GaussianBlur(gray, (5, 5), 0)
        
        return resized, denoised
    
    def calculate_ssim(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """计算结构相似性指数(SSIM)"""
        # 确保图像大小相同
        if img1.shape != img2.shape:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
        
        # 转为灰度图
        if len(img1.shape) == 3:
            gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        else:
            gray1, gray2 = img1, img2
        
        # 计算SSIM
        score, _ = ssim(gray1, gray2, full=True)
        return float(score)
    
    def calculate_histogram_similarity(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """计算直方图相似度"""
        # 计算HSV直方图
        hsv1 = cv2.cvtColor(img1, cv2.COLOR_BGR2HSV)
        hsv2 = cv2.cvtColor(img2, cv2.COLOR_BGR2HSV)
        
        # 计算直方图
        hist1 = cv2.calcHist([hsv1], [0, 1, 2], None, [50, 60, 60], [0, 180, 0, 256, 0, 256])
        hist1 = cv2.normalize(hist1, hist1).flatten()
        
        hist2 = cv2.calcHist([hsv2], [0, 1, 2], None, [50, 60, 60], [0, 180, 0, 256, 0, 256])
        hist2 = cv2.normalize(hist2, hist2).flatten()
        
        # 计算相关性
        score = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
        return float(max(0, score))  # 确保非负
    
    def calculate_feature_similarity(self, img1: np.ndarray, img2: np.ndarray) -> float:
        """计算特征点相似度"""
        try:
            # 转为灰度图
            gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
            
            # 检测特征点
            kp1, des1 = self.sift.detectAndCompute(gray1, None)
            kp2, des2 = self.sift.detectAndCompute(gray2, None)
            
            if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
                return 0.0
            
            # 特征匹配
            matches = self.flann.knnMatch(des1, des2, k=2)
            
            # 筛选好的匹配点
            good_matches = []
            for match_pair in matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < 0.7 * n.distance:
                        good_matches.append(m)
            
            # 计算相似度分数
            if len(matches) > 0:
                score = len(good_matches) / len(matches)
            else:
                score = 0.0
                
            return float(min(1.0, score))
            
        except Exception as e:
            logger.error(f"特征匹配错误: {str(e)}")
            return 0.0
    
    def compare_images(self, actual_img: np.ndarray, forecast_img: np.ndarray) -> Dict[str, float]:
        """综合对比两张图像"""
        # 预处理图像
        actual_color, actual_gray = self.preprocess_image(actual_img)
        forecast_color, forecast_gray = self.preprocess_image(forecast_img)
        
        # 计算各项相似度
        ssim_score = self.calculate_ssim(actual_gray, forecast_gray)
        hist_score = self.calculate_histogram_similarity(actual_color, forecast_color)
        feature_score = self.calculate_feature_similarity(actual_color, forecast_color)
        
        # 计算综合得分（加权平均）
        weights = {
            'ssim': 0.4,
            'histogram': 0.3,
            'feature': 0.3
        }
        
        total_score = (
            ssim_score * weights['ssim'] +
            hist_score * weights['histogram'] +
            feature_score * weights['feature']
        )
        
        return {
            'ssim_score': round(ssim_score, 4),
            'histogram_score': round(hist_score, 4),
            'feature_score': round(feature_score, 4),
            'total_score': round(total_score, 4)
        }
