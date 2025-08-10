# 文件路径: backend/app/modules/dataset_generator/api.py

from fastapi import APIRouter, HTTPException, BackgroundTasks, Depends, UploadFile, File
from sqlalchemy.orm import Session
from typing import List, Optional
import uuid
import logging
from pathlib import Path

from .schemas import (
    DatasetGenerationRequest,
    ConversionRequest,
    TemplateInfo,
    GenerationProgress,
    DatasetInfo,
    DatasetType,
    ObjectClass,
    ImageGenerationConfig,
    TimeSeriesConfig
)
from .services.generator_service import DatasetGeneratorService
from .services.converter_service import DatasetConverterService
from ...common.database import get_db
from ...models.base import User, AnalysisTask

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/dataset-generator", tags=["数据集生成器"])

# 服务实例
generator_service = DatasetGeneratorService()
converter_service = DatasetConverterService()

# 任务状态存储（实际应使用Redis或数据库）
generation_tasks = {}


@router.get("/templates", response_model=List[TemplateInfo])
async def get_dataset_templates():
    """获取可用的数据集模板"""
    templates = [
        TemplateInfo(
            template_id="yolo_basic",
            name="YOLO基础数据集",
            description="包含5个基础类别的YOLO格式数据集",
            dataset_type=DatasetType.YOLO,
            default_config={
                "num_images": 100,
                "object_classes": [
                    {"id": 0, "name": "person", "color": [255, 0, 0]},
                    {"id": 1, "name": "car", "color": [0, 255, 0]},
                    {"id": 2, "name": "bicycle", "color": [0, 0, 255]},
                    {"id": 3, "name": "dog", "color": [255, 255, 0]},
                    {"id": 4, "name": "cat", "color": [255, 0, 255]}
                ]
            }
        ),
        TemplateInfo(
            template_id="coco_detection",
            name="COCO目标检测",
            description="COCO格式的目标检测数据集",
            dataset_type=DatasetType.COCO,
            default_config={
                "num_images": 200,
                "min_objects_per_image": 2,
                "max_objects_per_image": 8
            }
        ),
        TemplateInfo(
            template_id="lstm_timeseries",
            name="LSTM时序数据",
            description="适用于LSTM训练的时序数据集",
            dataset_type=DatasetType.LSTM,
            default_config={
                "sequence_length": 100,
                "num_features": 10,
                "num_samples": 1000,
                "trend_type": "seasonal"
            }
        ),
        TemplateInfo(
            template_id="anomaly_detection",
            name="异常检测数据集",
            description="包含异常点的时序数据集",
            dataset_type=DatasetType.TIME_SERIES,
            default_config={
                "num_samples": 5000,
                "anomaly_ratio": 0.1,
                "noise_level": 0.15
            }
        )
    ]
    return templates


@router.post("/generate", response_model=GenerationProgress)
async def generate_dataset(
        request: DatasetGenerationRequest,
        background_tasks: BackgroundTasks,
        db: Session = Depends(get_db)
):
    """生成数据集"""
    try:
        # 创建任务ID
        task_id = str(uuid.uuid4())

        # 在数据库中创建任务记录
        task = AnalysisTask(
            task_id=task_id,
            user_id=1,  # TODO: 从认证中获取
            task_type="dataset_generation",
            task_name=f"生成{request.dataset_name}数据集",
            status="pending",
            input_data=request.dict()
        )
        db.add(task)
        db.commit()

        # 初始化任务状态
        generation_tasks[task_id] = {
            "status": "pending",
            "progress": 0,
            "message": "任务已创建，等待开始..."
        }

        # 后台执行生成任务
        background_tasks.add_task(
            _run_generation_task,
            task_id,
            request,
            db
        )

        return GenerationProgress(
            task_id=task_id,
            status="pending",
            progress=0,
            message="数据集生成任务已创建"
        )

    except Exception as e:
        logger.error(f"创建生成任务失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


async def _run_generation_task(
        task_id: str,
        request: DatasetGenerationRequest,
        db: Session
):
    """执行数据集生成任务"""
    try:
        # 更新状态为运行中
        generation_tasks[task_id]["status"] = "running"
        generation_tasks[task_id]["message"] = "开始生成数据集..."

        # 更新数据库
        task = db.query(AnalysisTask).filter(AnalysisTask.task_id == task_id).first()
        if task:
            task.status = "running"
            db.commit()

        # 执行生成
        result = await generator_service.generate_dataset(request, task_id)

        # 更新完成状态
        generation_tasks[task_id] = {
            "status": "completed",
            "progress": 100,
            "message": "数据集生成完成",
            "result": result
        }

        # 更新数据库
        if task:
            task.status = "completed"
            task.output_data = result
            db.commit()

    except Exception as e:
        logger.error(f"生成数据集失败: {e}")
        generation_tasks[task_id] = {
            "status": "failed",
            "progress": 0,
            "message": f"生成失败: {str(e)}"
        }

        if task:
            task.status = "failed"
            task.error_message = str(e)
            db.commit()


@router.get("/status/{task_id}", response_model=GenerationProgress)
async def get_generation_status(task_id: str):
    """获取生成任务状态"""
    if task_id not in generation_tasks:
        raise HTTPException(status_code=404, detail="任务不存在")

    task_info = generation_tasks[task_id]

    return GenerationProgress(
        task_id=task_id,
        status=task_info["status"],
        progress=task_info.get("progress", 0),
        message=task_info.get("message", ""),
        current_step=task_info.get("current_step", ""),
        total_generated=task_info.get("total_generated", 0)
    )


@router.post("/convert")
async def convert_dataset_format(
        request: ConversionRequest,
        background_tasks: BackgroundTasks
):
    """转换数据集格式"""
    try:
        task_id = str(uuid.uuid4())

        # 后台执行转换
        background_tasks.add_task(
            converter_service.convert_dataset,
            request,
            task_id
        )

        return {
            "task_id": task_id,
            "message": "格式转换任务已启动"
        }

    except Exception as e:
        logger.error(f"启动格式转换失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/upload-and-convert")
async def upload_and_convert_dataset(
        dataset_name: str,
        source_format: str,
        target_format: str,
        files: List[UploadFile] = File(...)
):
    """上传数据集并转换格式"""
    try:
        # 创建临时目录保存上传的文件
        task_id = str(uuid.uuid4())
        upload_dir = Path(f"/tmp/dataset_upload/{task_id}")
        upload_dir.mkdir(parents=True, exist_ok=True)

        # 保存上传的文件
        for file in files:
            file_path = upload_dir / file.filename
            with open(file_path, "wb") as f:
                content = await file.read()
                f.write(content)

        # 执行转换
        result = await converter_service.convert_dataset(
            ConversionRequest(
                source_format=source_format,
                target_format=target_format,
                dataset_path=str(upload_dir)
            ),
            task_id
        )

        return {
            "success": True,
            "message": "数据集转换完成",
            "output_path": result["output_path"]
        }

    except Exception as e:
        logger.error(f"上传转换失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/datasets", response_model=List[DatasetInfo])
async def list_generated_datasets(db: Session = Depends(get_db)):
    """列出已生成的数据集"""
    # 查询数据集生成任务
    tasks = db.query(AnalysisTask).filter(
        AnalysisTask.task_type == "dataset_generation",
        AnalysisTask.status == "completed"
    ).all()

    datasets = []
    for task in tasks:
        if task.output_data:
            datasets.append(DatasetInfo(
                dataset_id=task.task_id,
                name=task.input_data.get("dataset_name", "未命名"),
                type=task.input_data.get("dataset_type", "unknown"),
                format=task.input_data.get("output_format", "unknown"),
                num_samples=task.output_data.get("statistics", {}).get("total_images", 0),
                size_mb=0,  # TODO: 计算实际大小
                created_at=task.created_at.isoformat(),
                download_url=f"/dataset-generator/download/{task.task_id}"
            ))

    return datasets


@router.get("/download/{dataset_id}")
async def download_dataset(dataset_id: str, db: Session = Depends(get_db)):
    """下载生成的数据集"""
    # 查询任务
    task = db.query(AnalysisTask).filter(
        AnalysisTask.task_id == dataset_id,
        AnalysisTask.task_type == "dataset_generation",
        AnalysisTask.status == "completed"
    ).first()

    if not task:
        raise HTTPException(status_code=404, detail="数据集不存在")

    zip_path = task.output_data.get("zip_path")
    if not zip_path or not Path(zip_path).exists():
        raise HTTPException(status_code=404, detail="数据集文件不存在")

    from fastapi.responses import FileResponse
    return FileResponse(
        zip_path,
        filename=f"{task.input_data.get('dataset_name', 'dataset')}.zip",
        media_type="application/zip"
    )


@router.post("/generate-from-csv")
async def generate_dataset_from_csv(
        dataset_name: str,
        dataset_type: str,
        file: UploadFile = File(...),
        sequence_length: int = 100,
        target_column: Optional[str] = None,
        feature_columns: Optional[List[str]] = None
):
    """从CSV文件生成数据集"""
    try:
        # 保存上传的CSV文件
        task_id = str(uuid.uuid4())
        csv_path = Path(f"/tmp/{task_id}_{file.filename}")

        with open(csv_path, "wb") as f:
            content = await file.read()
            f.write(content)

        # 读取CSV并分析
        import pandas as pd
        df = pd.read_csv(csv_path)

        # 自动检测列
        if not feature_columns:
            feature_columns = df.select_dtypes(include=[np.number]).columns.tolist()

        # 生成时序数据集配置
        if dataset_type in ["lstm", "time_series"]:
            request = DatasetGenerationRequest(
                dataset_name=dataset_name,
                dataset_type=DatasetType.LSTM,
                output_format="lstm",
                timeseries_config=TimeSeriesConfig(
                    sequence_length=sequence_length,
                    num_features=len(feature_columns),
                    num_samples=len(df)
                ),
                column_definitions=[
                    {"name": col, "type": "feature"} for col in feature_columns
                ]
            )

            # TODO: 实现CSV到LSTM数据集的转换

        return {
            "success": True,
            "message": "从CSV生成数据集功能开发中",
            "columns_detected": feature_columns,
            "num_samples": len(df)
        }

    except Exception as e:
        logger.error(f"从CSV生成数据集失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))