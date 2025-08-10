import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
from io import BytesIO
import base64
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


class ExcelComparisonService:
    """Excel数据对比服务"""

    def __init__(self):
        self.supported_formats = ['.xlsx', '.xls', '.csv']

    def read_excel_from_base64(self, base64_str: str) -> pd.DataFrame:
        """从base64字符串读取Excel"""
        # 解码base64
        if ',' in base64_str:
            base64_str = base64_str.split(',')[1]

        file_data = base64.b64decode(base64_str)

        # 读取Excel
        return pd.read_excel(BytesIO(file_data))

    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """预处理数据"""
        # 去除空值
        df = df.dropna()

        # 转换数值列
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        df[numeric_columns] = df[numeric_columns].apply(pd.to_numeric, errors='coerce')

        return df

    def calculate_statistics(self, actual: pd.Series, forecast: pd.Series) -> Dict[str, float]:
        """计算统计指标"""
        # 确保长度一致
        min_len = min(len(actual), len(forecast))
        actual = actual[:min_len]
        forecast = forecast[:min_len]

        # 计算各种误差指标
        mae = mean_absolute_error(actual, forecast)
        mse = mean_squared_error(actual, forecast)
        rmse = np.sqrt(mse)

        # 计算相关系数
        correlation, p_value = stats.pearsonr(actual, forecast)

        # 计算R²
        r2 = r2_score(actual, forecast)

        # 计算平均绝对百分比误差 (MAPE)
        mape = np.mean(np.abs((actual - forecast) / actual)) * 100

        # 计算准确率（基于阈值）
        threshold = 0.1  # 10%的误差范围
        accurate_predictions = np.abs(actual - forecast) / actual <= threshold
        accuracy = np.mean(accurate_predictions) * 100

        return {
            "mae": round(float(mae), 4),
            "mse": round(float(mse), 4),
            "rmse": round(float(rmse), 4),
            "correlation": round(float(correlation), 4),
            "p_value": round(float(p_value), 6),
            "r2": round(float(r2), 4),
            "mape": round(float(mape), 2),
            "accuracy": round(float(accuracy), 2)
        }

    def analyze_rainfall_data(
            self,
            actual_df: pd.DataFrame,
            forecast_df: pd.DataFrame,
            actual_col: str,
            forecast_col: str,
            time_col: str = None
    ) -> Dict[str, Any]:
        """分析降雨数据"""
        # 预处理数据
        actual_df = self.preprocess_data(actual_df)
        forecast_df = self.preprocess_data(forecast_df)

        # 如果有时间列，进行时间对齐
        if time_col:
            if time_col in actual_df.columns and time_col in forecast_df.columns:
                # 合并数据
                merged_df = pd.merge(
                    actual_df[[time_col, actual_col]],
                    forecast_df[[time_col, forecast_col]],
                    on=time_col,
                    how='inner'
                )
                actual_series = merged_df[actual_col]
                forecast_series = merged_df[forecast_col]
            else:
                raise ValueError(f"时间列 '{time_col}' 不存在")
        else:
            # 直接使用数据列
            actual_series = actual_df[actual_col]
            forecast_series = forecast_df[forecast_col]

        # 计算统计指标
        statistics = self.calculate_statistics(actual_series, forecast_series)

        # 分析降雨等级准确性
        rain_levels = self.analyze_rain_levels(actual_series, forecast_series)

        # 时间序列分析
        time_analysis = self.analyze_time_series(actual_series, forecast_series)

        return {
            "statistics": statistics,
            "rain_levels": rain_levels,
            "time_analysis": time_analysis,
            "data_points": len(actual_series)
        }

    def analyze_rain_levels(self, actual: pd.Series, forecast: pd.Series) -> Dict[str, Any]:
        """分析降雨等级准确性"""
        # 定义降雨等级
        levels = {
            '无雨': (0, 0.1),
            '小雨': (0.1, 10),
            '中雨': (10, 25),
            '大雨': (25, 50),
            '暴雨': (50, float('inf'))
        }

        # 分类
        def classify_rain(value):
            for level, (min_val, max_val) in levels.items():
                if min_val <= value < max_val:
                    return level
            return '暴雨'

        actual_levels = actual.apply(classify_rain)
        forecast_levels = forecast.apply(classify_rain)

        # 计算混淆矩阵
        from sklearn.metrics import confusion_matrix, classification_report

        cm = confusion_matrix(actual_levels, forecast_levels, labels=list(levels.keys()))
        report = classification_report(
            actual_levels,
            forecast_levels,
            labels=list(levels.keys()),
            output_dict=True
        )

        # 计算各等级准确率
        level_accuracy = {}
        for level in levels.keys():
            if level in report:
                level_accuracy[level] = round(report[level]['precision'] * 100, 2)

        return {
            "confusion_matrix": cm.tolist(),
            "level_accuracy": level_accuracy,
            "overall_accuracy": round(report['accuracy'] * 100, 2)
        }

    def analyze_time_series(self, actual: pd.Series, forecast: pd.Series) -> Dict[str, Any]:
        """时间序列分析"""
        # 计算滞后相关性
        lag_correlations = []
        for lag in range(-5, 6):  # -5到+5小时的滞后
            if lag < 0:
                corr = actual[:-lag].corr(forecast[-lag:])
            elif lag > 0:
                corr = actual[lag:].corr(forecast[:-lag])
            else:
                corr = actual.corr(forecast)

            lag_correlations.append({
                "lag": lag,
                "correlation": round(float(corr), 4) if not np.isnan(corr) else 0
            })

        # 找出最佳滞后
        best_lag = max(lag_correlations, key=lambda x: x['correlation'])

        return {
            "lag_correlations": lag_correlations,
            "best_lag": best_lag,
            "trend_similarity": self.calculate_trend_similarity(actual, forecast)
        }

    def calculate_trend_similarity(self, actual: pd.Series, forecast: pd.Series) -> float:
        """计算趋势相似度"""
        # 计算一阶差分
        actual_diff = actual.diff().dropna()
        forecast_diff = forecast.diff().dropna()

        # 计算趋势方向的一致性
        same_direction = (actual_diff * forecast_diff > 0).mean()

        return round(float(same_direction) * 100, 2)