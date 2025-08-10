# app/modules/ai_analysis/models/base_model.py

from abc import ABC, abstractmethod
from typing import Dict, Tuple
import numpy as np


class BaseComparisonModel(ABC):
    """图像对比模型基类"""

    def __init__(self, model_id: str, name: str, description: str):
        self.model_id = model_id
        self.name = name
        self.description = description

    @abstractmethod
    def preprocess(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """预处理图像"""
        pass

    @abstractmethod
    def compare(self, img1: np.ndarray, img2: np.ndarray) -> Dict[str, float]:
        """比较图像并返回得分"""
        pass

    def get_score_explanation(self) -> Dict[str, str]:
        """获取得分说明"""
        return {}