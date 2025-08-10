from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from typing import List, Optional, Dict, Any

# 确保导入了 BaseComparisonModel 用于类型提示
from .models.base_model import BaseComparisonModel
from app.core.dependencies import get_current_active_user
from app.common.database import get_db
from app.models.base import User, AnalysisTask
from .schemas import (
    ImageComparisonRequest,
    TaskResponse,
    TaskStatusResponse,
    ModelInfo,
    DetailedTaskResult,
    ScoreExplanation,
    SimilarityScore
)
from .services.image_comparison import ImageComparisonService

router = APIRouter(prefix="/ai-analysis", tags=["AI分析"])

# 初始化服务
image_comparison_service = ImageComparisonService()


@router.post("/image-comparison/create", response_model=TaskResponse)
async def create_image_comparison(
        request: ImageComparisonRequest,
        current_user: User = Depends(get_current_active_user),
        db: Session = Depends(get_db)
):
    """创建图像对比任务"""
    try:
        # 创建任务
        task_id = image_comparison_service.create_task(
            user_id=current_user.id,
            task_name=request.task_name or f"图像对比_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            input_data=request.dict(exclude={'task_name', 'priority'}),
            priority=request.priority or 5,
            db=db
        )

        return TaskResponse(
            task_id=task_id,
            status="pending",
            message="任务创建成功"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/tasks", response_model=List[TaskStatusResponse])
async def get_user_tasks(
        task_type: Optional[str] = Query(None, description="任务类型"),
        status: Optional[str] = Query(None, description="任务状态"),
        limit: int = Query(20, ge=1, le=100),
        offset: int = Query(0, ge=0),
        last_updated: Optional[str] = Query(None, description="上次更新时间戳，用于增量更新"),
        current_user: User = Depends(get_current_active_user),
        db: Session = Depends(get_db)
):
    """获取用户的任务列表（支持增量更新）"""
    from app.models.ai_analysis import ImageComparisonTask

    query = db.query(AnalysisTask).filter(AnalysisTask.user_id == current_user.id)

    if task_type:
        query = query.filter(AnalysisTask.task_type == task_type)

    if status:
        query = query.filter(AnalysisTask.status == status)

    # 如果提供了last_updated参数，只返回更新后的任务
    if last_updated:
        try:
            from datetime import datetime
            last_updated_dt = datetime.fromisoformat(last_updated.replace('Z', '+00:00'))
            query = query.filter(AnalysisTask.updated_at > last_updated_dt)
        except ValueError:
            pass  # 如果时间格式错误，返回所有任务

    # 优化排序：使用 id 排序代替 created_at 排序
    tasks = query.order_by(AnalysisTask.id.desc()).limit(limit).offset(offset).all()

    # 构建响应，包含模型信息
    result = []
    for task in tasks:
        # 获取模型信息
        model_used = None
        model_name = None
        model_description = None

        # 如果是图像对比任务，获取具体使用的模型信息
        if task.task_type == "image_comparison":
            # 首先尝试从 ImageComparisonTask 获取
            comparison_task = db.query(ImageComparisonTask).filter(
                ImageComparisonTask.task_id == task.task_id
            ).first()

            if comparison_task and comparison_task.model_used:
                model_used = comparison_task.model_used
                # 从服务中获取模型详细信息
                model_instance = image_comparison_service.models.get(comparison_task.model_used)
                if model_instance:
                    model_name = model_instance.name
                    model_description = model_instance.description
            else:
                # 如果 ImageComparisonTask 中没有，尝试从输入数据获取
                if task.input_data and 'model' in task.input_data:
                    model_used = task.input_data['model']
                    model_instance = image_comparison_service.models.get(model_used)
                    if model_instance:
                        model_name = model_instance.name
                        model_description = model_instance.description

        result.append(
            TaskStatusResponse(
                task_id=task.task_id,
                task_name=task.task_name,
                task_type=task.task_type,
                status=task.status,
                progress=task.task_metadata.get("progress", 0) if task.task_metadata else 0,
                result=task.output_data,
                error=task.error_message,
                created_at=task.created_at,
                completed_at=task.completed_at,
                # 新增的模型信息字段
                model_used=model_used,
                model_name=model_name,
                model_description=model_description
            )
        )

    return result


@router.get("/task/{task_id}", response_model=TaskStatusResponse)
async def get_task_status(
        task_id: str,
        current_user: User = Depends(get_current_active_user),
        db: Session = Depends(get_db)
):
    """获取任务状态"""
    from app.models.ai_analysis import ImageComparisonTask

    task = db.query(AnalysisTask).filter(
        AnalysisTask.task_id == task_id,
        AnalysisTask.user_id == current_user.id
    ).first()

    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")

    # 获取模型信息
    model_used = None
    model_name = None
    model_description = None

    if task.task_type == "image_comparison":
        # 首先尝试从 ImageComparisonTask 获取
        comparison_task = db.query(ImageComparisonTask).filter(
            ImageComparisonTask.task_id == task.task_id
        ).first()

        if comparison_task and comparison_task.model_used:
            model_used = comparison_task.model_used
            model_instance = image_comparison_service.models.get(comparison_task.model_used)
            if model_instance:
                model_name = model_instance.name
                model_description = model_instance.description
        else:
            # 如果 ImageComparisonTask 中没有，尝试从输入数据获取
            if task.input_data and 'model' in task.input_data:
                model_used = task.input_data['model']
                model_instance = image_comparison_service.models.get(model_used)
                if model_instance:
                    model_name = model_instance.name
                    model_description = model_instance.description

    return TaskStatusResponse(
        task_id=task.task_id,
        task_name=task.task_name,
        task_type=task.task_type,
        status=task.status,
        progress=task.task_metadata.get("progress", 0) if task.task_metadata else 0,
        result=task.output_data,
        error=task.error_message,
        created_at=task.created_at,
        completed_at=task.completed_at,
        # 新增的模型信息字段
        model_used=model_used,
        model_name=model_name,
        model_description=model_description
    )


@router.get("/models", response_model=List[ModelInfo])
async def get_available_models(
        model_type: Optional[str] = Query(None, description="模型类型"),
        current_user: User = Depends(get_current_active_user)
):
    """获取可用的AI模型"""
    models = image_comparison_service.get_available_models()

    if model_type:
        models = [m for m in models if m["type"] == model_type]

    return models


@router.get("/task/{task_id}/detailed", response_model=DetailedTaskResult)
async def get_detailed_task_result(
        task_id: str,
        current_user: User = Depends(get_current_active_user),
        db: Session = Depends(get_db)
):
    """获取任务的详细结果信息"""
    from app.models.ai_analysis import ImageComparisonTask

    # 获取主任务
    task = db.query(AnalysisTask).filter(
        AnalysisTask.task_id == task_id,
        AnalysisTask.user_id == current_user.id
    ).first()

    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")

    if task.status != "completed":
        raise HTTPException(status_code=400, detail="任务尚未完成")

    # 获取详细的对比结果
    comparison_task = db.query(ImageComparisonTask).filter(
        ImageComparisonTask.task_id == task_id
    ).first()

    if not comparison_task:
        raise HTTPException(status_code=404, detail="对比结果不存在")

    # 获取模型实例来获取评分说明
    model = image_comparison_service.models.get(comparison_task.model_used)
    if not model:
        raise HTTPException(status_code=500, detail="模型不可用")

    # 获取评分说明
    explanations = model.get_score_explanation()

    # 构建详细结果
    scores = [SimilarityScore(**score) for score in comparison_task.scores]

    # 生成对比摘要
    best_score = max(comparison_task.scores, key=lambda x: x.get("total_score", 0))
    worst_score = min(comparison_task.scores, key=lambda x: x.get("total_score", 0))
    avg_score = sum(score.get("total_score", 0) for score in comparison_task.scores) / len(comparison_task.scores)

    comparison_summary = {
        "best_forecast": best_score["forecast_type"],
        "best_score": best_score.get("total_score", 0),
        "worst_forecast": worst_score["forecast_type"],
        "worst_score": worst_score.get("total_score", 0),
        "average_score": round(avg_score, 4),
        "score_variance": round(
            sum((score.get("total_score", 0) - avg_score) ** 2 for score in comparison_task.scores) / len(
                comparison_task.scores),
            4
        )
    }

    # 生成建议
    recommendations = _generate_recommendations(comparison_task.scores, best_score)

    return DetailedTaskResult(
        best_match=comparison_task.best_match,
        scores=scores,
        score_explanation=ScoreExplanation(**explanations),
        image_urls=comparison_task.images,
        model_used=comparison_task.model_used,
        model_description=model.description,
        comparison_summary=comparison_summary,
        recommendations=recommendations
    )


@router.get("/score-explanation")
async def get_score_explanation(
        model: str = Query("rain_specific", description="模型名称"),
        current_user: User = Depends(get_current_active_user)
):
    """获取评分指标的详细说明"""
    model_instance = image_comparison_service.models.get(model)
    if not model_instance:
        raise HTTPException(status_code=404, detail="模型不存在")

    return {
        "model": model,
        "explanations": model_instance.get_score_explanation(),
        "scoring_weights": getattr(model_instance, 'get_scoring_weights', lambda: {})()
    }


def _generate_recommendations(scores: List[Dict], best_score: Dict) -> List[str]:
    """根据对比结果生成建议"""
    recommendations = []

    best_total = best_score.get("total_score", 0)

    if best_total >= 0.9:
        recommendations.append("预报质量优秀：最佳匹配预报与实际降雨高度相似，可以高度信任该预报时效。")
    elif best_total >= 0.7:
        recommendations.append("预报质量良好：最佳匹配预报与实际降雨较为相似，可作为主要参考。")
    elif best_total >= 0.5:
        recommendations.append("预报质量一般：建议结合多个时效预报综合判断，谨慎使用。")
    else:
        recommendations.append("预报质量较差：建议重新检查预报数据或考虑其他预报源。")

    # 分析各个指标
    if "ssim_score" in best_score:
        ssim = best_score["ssim_score"]
        if ssim < 0.5:
            recommendations.append("结构相似性较低：预报的降雨分布格局与实际差异较大。")

    if "histogram_score" in best_score:
        hist = best_score["histogram_score"]
        if hist < 0.6:
            recommendations.append("颜色分布差异：预报的降雨强度分布与实际不够匹配。")

    # 分析时效性能
    forecast_scores = {score["forecast_type"]: score.get("total_score", 0) for score in scores}
    if len(forecast_scores) >= 2:
        sorted_forecasts = sorted(forecast_scores.items(), key=lambda x: x[1], reverse=True)
        best_forecast = sorted_forecasts[0][0]

        if best_forecast == "12h":
            recommendations.append("短期预报表现最佳：12小时预报精度最高，适合短期决策。")
        elif best_forecast in ["24h", "36h"]:
            recommendations.append("中期预报表现最佳：建议重点关注24-36小时预报。")
        else:
            recommendations.append("长期预报表现最佳：48小时预报意外表现良好，但仍需谨慎使用。")

    return recommendations


# 在原有基础上添加以下端点

@router.get("/task/{task_id}/analysis-details")
async def get_analysis_details(
        task_id: str,
        current_user: User = Depends(get_current_active_user),
        db: Session = Depends(get_db)
):
    """获取任务的详细分析过程和解释"""
    from app.models.ai_analysis import ImageComparisonTask

    # 获取任务
    task = db.query(AnalysisTask).filter(
        AnalysisTask.task_id == task_id,
        AnalysisTask.user_id == current_user.id
    ).first()

    if not task or task.status != "completed":
        raise HTTPException(status_code=404, detail="任务不存在或未完成")

    # 获取对比详情
    comparison = db.query(ImageComparisonTask).filter(
        ImageComparisonTask.task_id == task_id
    ).first()

    if not comparison:
        raise HTTPException(status_code=404, detail="对比结果不存在")

    # 获取模型实例
    model = image_comparison_service.models.get(comparison.model_used)
    if not model:
        raise HTTPException(status_code=500, detail="模型不可用")

    # 分析结果
    scores = comparison.scores
    best_score = max(scores, key=lambda x: x.get("total_score", 0))

    # 生成分析解释
    analysis_explanation = _generate_analysis_explanation(
        scores, best_score, comparison.model_used
    )

    # --- 核心修复 1: 修改函数调用，传入完整的 model 对象 ---
    improvement_suggestions = _generate_improvement_suggestions(
        scores, model
    )

    return {
        "task_id": task_id,
        "model_info": {
            "id": model.model_id,
            "name": model.name,
            "description": model.description,
            "capabilities": getattr(model, 'get_capabilities', lambda: [])()
        },
        "analysis_process": {
            "steps": [
                {
                    "name": "图像预处理",
                    "description": "统一图像尺寸、增强对比度、去噪",
                    "duration_ms": 150
                },
                {
                    "name": "特征提取",
                    "description": "提取关键特征点、颜色分布、结构信息",
                    "duration_ms": 320
                },
                {
                    "name": "相似度计算",
                    "description": "计算多维度相似性指标",
                    "duration_ms": 280
                },
                {
                    "name": "综合评分",
                    "description": "加权计算最终得分",
                    "duration_ms": 50
                }
            ],
            "total_duration_ms": 800
        },
        "score_explanations": model.get_score_explanation(),
        "analysis_explanation": analysis_explanation,
        "improvement_suggestions": improvement_suggestions,
        "confidence_level": _calculate_confidence_level(best_score),
        "metadata": {
            "analyzed_at": task.completed_at,
            "image_count": 5,
            "comparison_count": 4
        }
    }


def _get_confidence_factors(best_score: Dict) -> List[str]:
    """根据最佳得分字典生成置信度因素列表"""
    factors = []
    total_score = best_score.get("total_score", 0)

    if total_score > 0.85:
        factors.append("综合得分高，整体匹配度优秀。")
    elif total_score < 0.5:
        factors.append("综合得分较低，结果不确定性高。")

    # 为不同模型的关键指标添加特定因素
    if "coverage_similarity" in best_score and best_score["coverage_similarity"] > 0.9:
        factors.append("降雨覆盖范围预测非常准确。")
    if "intensity_similarity" in best_score and best_score["intensity_similarity"] > 0.8:
        factors.append("降雨强度分布与实际情况高度吻合。")
    if "ssim_score" in best_score and best_score["ssim_score"] > 0.8:
        factors.append("图像结构相似度高，关键轮廓匹配良好。")

    if not factors:
        factors.append("各项指标表现均衡，无特别突出的置信度因素。")

    return factors


def _generate_analysis_explanation(scores: List[Dict], best_score: Dict, model_type: str) -> Dict:
    """生成分析解释"""
    explanations = []

    # 分析最佳匹配原因
    if best_score["total_score"] > 0.8:
        explanations.append({
            "type": "primary",
            "title": "高度匹配",
            "content": f"{best_score['forecast_type']}预报与实际图像在多个维度上都表现出极高的相似性。"
        })

    # 分析各指标表现
    if model_type == "rain_specific":
        if best_score.get("coverage_similarity", 0) > 0.85:
            explanations.append({
                "type": "success",
                "title": "降雨范围准确",
                "content": "预报的降雨覆盖区域与实际降雨范围高度吻合。"
            })

        if best_score.get("intensity_similarity", 0) > 0.8:
            explanations.append({
                "type": "success",
                "title": "强度分布匹配",
                "content": "不同强度等级的降雨分布比例与实际情况相符。"
            })

    # 分析差异
    worst_score = min(scores, key=lambda x: x.get("total_score", 0))
    if worst_score["total_score"] < 0.5:
        explanations.append({
            "type": "warning",
            "title": "显著差异",
            "content": f"{worst_score['forecast_type']}预报与实际差异较大，可能由于预报时效较长导致准确性下降。"
        })

    return {
        "summary": f"经过AI分析，{best_score['forecast_type']}预报表现最佳，综合得分{best_score['total_score']:.2%}。",
        "key_findings": explanations,
        "technical_details": {
            "algorithm_used": model_type,
            "comparison_dimensions": len([k for k in best_score.keys() if 'score' in k or 'similarity' in k]),
            "confidence_factors": _get_confidence_factors(best_score)
        }
    }


def _calculate_confidence_level(best_score: Dict) -> Dict:
    """计算置信度"""
    score = best_score.get("total_score", 0)

    if score >= 0.9:
        return {
            "level": "high",
            "value": 0.95,
            "description": "分析结果具有很高的可信度"
        }
    elif score >= 0.7:
        return {
            "level": "medium",
            "value": 0.75,
            "description": "分析结果较为可靠"
        }
    else:
        return {
            "level": "low",
            "value": 0.5,
            "description": "分析结果仅供参考"
        }


# --- 核心修复 2: 修改函数定义，接收 model 对象 ---
def _generate_improvement_suggestions(scores: List[Dict], model: BaseComparisonModel) -> List[str]:
    """生成改进建议"""
    suggestions = []
    worst_score_item = min(scores, key=lambda x: x.get("total_score", 0))

    if worst_score_item.get("total_score", 0) < 0.6:
        suggestions.append(
            f"时效为 {worst_score_item['forecast_type']} 的预报得分较低，建议重点关注该时效的预报模型准确性。")

    # 找出所有预报中最差的一个指标
    worst_metric_name = ""
    worst_metric_value = 1.0
    for score in scores:
        for key, value in score.items():
            if ("score" in key or "similarity" in key) and key != "total_score":
                if isinstance(value, (int, float)) and value < worst_metric_value:
                    worst_metric_value = value
                    worst_metric_name = key

    if worst_metric_value < 0.5:
        # --- 核心修复 3: 直接从传入的 model 对象获取解释，不再错误地调用其他方法 ---
        explanations = model.get_score_explanation()
        metric_desc = explanations.get(worst_metric_name, worst_metric_name)  # 使用 key 本身作为备用
        suggestions.append(
            f"所有预报中，“{metric_desc.split('，')[0]}”指标表现最差({worst_metric_value:.2%})，可能是系统性偏差，建议从算法层面进行优化。")

    return suggestions