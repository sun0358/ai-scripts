# 文件路径: backend/app/modules/ml_training/api.py (增强版)

from fastapi import APIRouter, HTTPException, UploadFile, File, Form, BackgroundTasks, Depends
from sqlalchemy.orm import Session
from typing import List
import json
import logging
import uuid
from datetime import datetime

from .schemas import (
    YOLOTrainingConfig,
    TrainingTaskResponse,
    TrainingStatusResponse,
    DatasetUploadResponse,
    PredictionResult,
    ModelListResponse,
    # 新增的schemas
    DatasetListResponse,
    DatasetInfo,
    TrainingTaskListResponse,
    TrainingTaskInfo,
    ModelListResponseEnhanced,
    ModelInfo,
    StatisticsResponse,
    DatasetStatistics,
    TrainingStatistics,
    ModelStatistics,
    PredictionStatistics,
    HealthCheckResponse,
    APIResponse,
    ErrorResponse
)
from .services.yolo_training_service import yolo_service
from ...common.database import get_db

# 修复导入路径 - 从base模块导入所有需要的模型
from ...models.base import (
    Dataset,
    TrainingLog,
    PredictionRecord,
    AnalysisTask,
    MLTrainingTask,
    AIModel,
    SystemMonitoring
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/ml-training", tags=["机器学习训练"])


@router.get("/yolo/health", response_model=HealthCheckResponse)
async def check_yolo_service_health():
    """检查Ubuntu YOLO服务健康状态"""
    try:
        health_status = await yolo_service.check_health()
        return HealthCheckResponse(
            status="success",
            message="YOLO服务连接正常",
            service_info=health_status
        )
    except Exception as e:
        logger.error(f"YOLO服务连接失败: {e}")
        raise HTTPException(
            status_code=503,
            detail=f"YOLO服务连接失败: {str(e)}"
        )


@router.post("/yolo/upload-dataset", response_model=DatasetUploadResponse)
async def upload_training_dataset(
        dataset_name: str = Form(...),
        classes: str = Form(...),
        files: List[UploadFile] = File(...),
        db: Session = Depends(get_db)
):
    """上传训练数据集到Ubuntu服务器并记录到数据库"""
    try:
        # 解析类别列表
        try:
            class_list = json.loads(classes)
            if not isinstance(class_list, list):
                raise ValueError("classes必须是数组格式")
        except (json.JSONDecodeError, ValueError) as e:
            raise HTTPException(status_code=400, detail=f"类别列表格式错误: {str(e)}")

        # 检查数据集是否已存在
        existing_dataset = db.query(Dataset).filter(Dataset.name == dataset_name).first()
        if existing_dataset:
            raise HTTPException(status_code=400, detail="数据集名称已存在")

        # 上传数据集文件到Ubuntu服务器
        upload_result = await yolo_service.upload_dataset(dataset_name, files)

        # 创建数据集配置
        config_result = await yolo_service.create_dataset_config(dataset_name, class_list)

        # 在数据库中创建数据集记录
        dataset = Dataset(
            dataset_id=str(uuid.uuid4()),
            user_id=1,  # TODO: 从当前用户获取
            name=dataset_name,
            classes=class_list,
            num_classes=len(class_list),
            total_images=upload_result.get("uploaded_files", 0),
            remote_path=f"/datasets/{dataset_name}",
            status="ready",
            upload_progress=100.0,
            validation_status="valid"
        )

        db.add(dataset)
        db.commit()
        db.refresh(dataset)

        logger.info(f"数据集 {dataset_name} 上传成功并记录到数据库")

        return DatasetUploadResponse(
            success=True,
            message="数据集上传成功",
            dataset_name=dataset_name,
            uploaded_files=upload_result.get("uploaded_files", 0),
            classes=class_list
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"数据集上传失败: {e}")
        raise HTTPException(status_code=500, detail=f"数据集上传失败: {str(e)}")


@router.post("/yolo/start-training", response_model=TrainingTaskResponse)
async def start_yolo_training(
        config: YOLOTrainingConfig,
        db: Session = Depends(get_db)
):
    """开始YOLO模型训练并记录到数据库"""
    try:
        # 检查数据集是否存在
        dataset = db.query(Dataset).filter(Dataset.name == config.dataset_name).first()
        if not dataset:
            raise HTTPException(status_code=404, detail="数据集不存在")

        # 调用Ubuntu服务开始训练
        training_task = await yolo_service.start_training(config)

        # 在数据库中创建分析任务记录
        analysis_task = AnalysisTask(
            task_id=training_task["task_id"],
            user_id=1,  # TODO: 从当前用户获取
            task_type="ml_training",
            task_name=config.project_name,
            status="pending",
            input_data=config.dict()
        )

        db.add(analysis_task)
        db.flush()  # 获取task_id

        # 创建ML训练任务记录
        ml_task = MLTrainingTask(
            task_id=analysis_task.task_id,
            remote_task_id=training_task["task_id"],
            model_type=config.model_type,
            dataset_id=dataset.dataset_id,
            epochs=config.epochs,
            batch_size=config.batch_size,
            img_size=config.img_size,
            device=config.device,
            training_config=config.dict(),
            training_server="http://192.168.5.15:8001"
        )

        db.add(ml_task)
        db.commit()

        logger.info(f"训练任务 {analysis_task.task_id} 创建成功")

        return TrainingTaskResponse(
            task_id=analysis_task.task_id,
            remote_task_id=training_task["task_id"],
            status=training_task["status"],
            message="训练任务已创建",
            config=config,
            created_at=training_task["created_at"]
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"启动训练失败: {e}")
        db.rollback()
        raise HTTPException(status_code=500, detail=f"启动训练失败: {str(e)}")


@router.get("/yolo/training-status/{task_id}", response_model=TrainingStatusResponse)
async def get_training_status(
        task_id: str,
        db: Session = Depends(get_db)
):
    """获取训练任务状态并更新数据库"""
    try:
        # 从数据库获取任务信息
        ml_task = db.query(MLTrainingTask).filter(MLTrainingTask.task_id == task_id).first()
        if not ml_task:
            raise HTTPException(status_code=404, detail="训练任务不存在")

        # 从Ubuntu服务获取最新状态
        remote_status = await yolo_service.get_training_status(ml_task.remote_task_id)

        # 更新数据库中的任务状态
        analysis_task = db.query(AnalysisTask).filter(AnalysisTask.task_id == task_id).first()
        if analysis_task:
            analysis_task.status = remote_status["status"]
            analysis_task.updated_at = datetime.now()

        ml_task.progress = remote_status["progress"]
        ml_task.current_epoch = remote_status["current_epoch"]

        # 如果训练完成，创建模型记录
        if remote_status["status"] == "completed" and not ml_task.model_path:
            model = AIModel(
                model_id=str(uuid.uuid4()),
                name=f"{ml_task.model_type}_{task_id}",
                type="YOLO",
                training_task_id=task_id,
                remote_model_path=f"/models/{ml_task.remote_task_id}_best.pt",
                dataset_classes=ml_task.dataset.classes if ml_task.dataset else [],
                created_by=1  # TODO: 从当前用户获取
            )
            db.add(model)
            ml_task.model_path = f"/models/{ml_task.remote_task_id}_best.pt"

        db.commit()

        return TrainingStatusResponse(
            task_id=task_id,
            remote_task_id=ml_task.remote_task_id,
            status=remote_status["status"],
            progress=remote_status["progress"],
            current_epoch=remote_status["current_epoch"],
            total_epochs=remote_status["total_epochs"],
            message=remote_status["message"],
            created_at=remote_status["created_at"],
            updated_at=remote_status["updated_at"]
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"获取训练状态失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取训练状态失败: {str(e)}")


@router.get("/datasets", response_model=DatasetListResponse)
async def list_datasets(db: Session = Depends(get_db)):
    """列出所有数据集"""
    try:
        datasets = db.query(Dataset).all()
        dataset_list = [
            DatasetInfo(
                dataset_id=d.dataset_id,
                name=d.name,
                classes=d.classes,
                num_classes=d.num_classes,
                total_images=d.total_images,
                status=d.status,
                created_at=d.created_at.isoformat() if d.created_at else None
            )
            for d in datasets
        ]

        return DatasetListResponse(
            datasets=dataset_list,
            total=len(datasets)
        )
    except Exception as e:
        logger.error(f"获取数据集列表失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取数据集列表失败: {str(e)}")


@router.get("/training-tasks", response_model=TrainingTaskListResponse)
async def list_training_tasks(db: Session = Depends(get_db)):
    """列出所有训练任务"""
    try:
        tasks = db.query(AnalysisTask).filter(
            AnalysisTask.task_type == "ml_training"
        ).order_by(AnalysisTask.created_at.desc()).all()

        task_list = [
            TrainingTaskInfo(
                task_id=t.task_id,
                task_name=t.task_name,
                status=t.status,
                created_at=t.created_at.isoformat() if t.created_at else None,
                completed_at=t.completed_at.isoformat() if t.completed_at else None
            )
            for t in tasks
        ]

        return TrainingTaskListResponse(
            tasks=task_list,
            total=len(tasks)
        )
    except Exception as e:
        logger.error(f"获取训练任务列表失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取训练任务列表失败: {str(e)}")


@router.get("/models", response_model=ModelListResponseEnhanced)
async def list_models(db: Session = Depends(get_db)):
    """列出所有模型"""
    try:
        models = db.query(AIModel).filter(AIModel.type == "YOLO").all()
        model_list = [
            ModelInfo(
                model_id=m.model_id,
                name=m.name,
                type=m.type,
                created_at=m.created_at.isoformat() if m.created_at else None
            )
            for m in models
        ]

        return ModelListResponseEnhanced(
            models=model_list,
            total=len(models)
        )
    except Exception as e:
        logger.error(f"获取模型列表失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取模型列表失败: {str(e)}")


@router.get("/statistics", response_model=StatisticsResponse)
async def get_training_statistics(db: Session = Depends(get_db)):
    """获取训练统计信息"""
    try:
        # 数据集统计
        total_datasets = db.query(Dataset).count()

        # 训练任务统计
        total_tasks = db.query(AnalysisTask).filter(
            AnalysisTask.task_type == "ml_training"
        ).count()

        completed_tasks = db.query(AnalysisTask).filter(
            AnalysisTask.task_type == "ml_training",
            AnalysisTask.status == "completed"
        ).count()

        # 模型统计
        total_models = db.query(AIModel).filter(AIModel.type == "YOLO").count()

        # 预测统计
        total_predictions = db.query(PredictionRecord).count()

        return StatisticsResponse(
            datasets=DatasetStatistics(total=total_datasets),
            training_tasks=TrainingStatistics(
                total=total_tasks,
                completed=completed_tasks,
                success_rate=(completed_tasks / total_tasks * 100) if total_tasks > 0 else 0
            ),
            models=ModelStatistics(total=total_models),
            predictions=PredictionStatistics(total=total_predictions)
        )
    except Exception as e:
        logger.error(f"获取统计信息失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取统计信息失败: {str(e)}")


@router.post("/yolo/predict", response_model=PredictionResult)
async def predict_with_yolo_model(
        model_id: str = Form(...),
        file: UploadFile = File(...),
        confidence_threshold: float = Form(0.5),
        db: Session = Depends(get_db)
):
    """使用训练好的YOLO模型进行预测并记录结果"""
    try:
        # 验证模型是否存在
        model = db.query(AIModel).filter(AIModel.model_id == model_id).first()
        if not model:
            raise HTTPException(status_code=404, detail="模型不存在")

        # 调用Ubuntu服务进行预测
        prediction_result = await yolo_service.predict_image(model_id, file)

        # 记录预测结果到数据库
        prediction_record = PredictionRecord(
            prediction_id=str(uuid.uuid4()),
            user_id=1,  # TODO: 从当前用户获取
            model_id=model_id,
            image_name=file.filename,
            confidence_threshold=confidence_threshold,
            predictions=prediction_result["predictions"],
            num_detections=prediction_result["total_objects"],
            device_type="ubuntu"
        )

        db.add(prediction_record)

        # 更新模型使用统计
        model.prediction_count = (model.prediction_count or 0) + 1
        model.last_used_at = datetime.now()

        db.commit()

        logger.info(f"预测完成，记录ID: {prediction_record.prediction_id}")

        return PredictionResult(
            success=True,
            predictions=prediction_result["predictions"],
            total_objects=prediction_result["total_objects"],
            model_id=model_id
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"预测失败: {e}")
        db.rollback()
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")


@router.get("/yolo/training-tasks", response_model=TrainingTaskListResponse)
async def list_yolo_training_tasks():
    """获取Ubuntu服务器上的训练任务"""
    try:
        remote_tasks = await yolo_service.list_training_tasks()

        task_list = [
            TrainingTaskInfo(
                task_id=task["task_id"],
                task_name=task.get("config", {}).get("project_name", "未知项目"),
                status=task["status"],
                created_at=task["created_at"],
                completed_at=task.get("updated_at") if task["status"] == "completed" else None
            )
            for task in remote_tasks.get("tasks", [])
        ]

        return TrainingTaskListResponse(
            tasks=task_list,
            total=remote_tasks.get("total", 0)
        )
    except Exception as e:
        logger.error(f"获取远程训练任务失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取远程训练任务失败: {str(e)}")


@router.get("/yolo/models", response_model=ModelListResponseEnhanced)
async def list_yolo_models():
    """获取Ubuntu服务器上的模型"""
    try:
        models_data = await yolo_service.list_models()

        model_list = [
            ModelInfo(
                model_id=model["model_id"],
                name=model["model_name"],
                type="YOLO",
                created_at=model["created_at"]
            )
            for model in models_data.get("models", [])
        ]

        return ModelListResponseEnhanced(
            models=model_list,
            total=models_data.get("total", 0)
        )
    except Exception as e:
        logger.error(f"获取远程模型列表失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取远程模型列表失败: {str(e)}")