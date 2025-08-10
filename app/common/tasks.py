# backend/app/common/tasks.py

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from datetime import datetime
from sqlalchemy.orm import Session
import uuid
import json
import asyncio

from app.common.database import SessionLocal
from app.models.base import AnalysisTask


class BaseTaskService(ABC):
    """任务服务基类"""

    def __init__(self, task_type: str):
        self.task_type = task_type

    def create_task(
            self,
            user_id: int,
            task_name: str,
            input_data: Dict[str, Any],
            priority: int = 5,
            db: Session = None
    ) -> str:
        """创建任务"""
        if db is None:
            db = SessionLocal()
            should_close = True
        else:
            should_close = False

        try:
            task_id = str(uuid.uuid4())

            task = AnalysisTask(
                task_id=task_id,
                user_id=user_id,
                task_type=self.task_type,
                task_name=task_name,
                status="pending",
                priority=priority,
                input_data=input_data
            )

            db.add(task)
            db.commit()

            # 异步执行任务
            self.execute_async(task_id)

            return task_id

        finally:
            if should_close:
                db.close()

    @abstractmethod
    async def execute(self, task_id: str) -> Dict[str, Any]:
        """执行任务的具体逻辑"""
        pass

    def execute_async(self, task_id: str):
        """异步执行任务"""
        # 创建新的事件循环或使用现有的
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        # 创建任务
        loop.create_task(self._run_task(task_id))

    async def _run_task(self, task_id: str):
        """运行任务"""
        db = SessionLocal()
        try:
            # 更新任务状态
            task = db.query(AnalysisTask).filter(
                AnalysisTask.task_id == task_id
            ).first()

            if not task:
                return

            task.status = "running"
            task.started_at = datetime.utcnow()
            db.commit()

            try:
                # 执行任务
                result = await self.execute(task_id)

                # 更新结果
                task.status = "completed"
                task.output_data = result
                task.completed_at = datetime.utcnow()

            except Exception as e:
                task.status = "failed"
                task.error_message = str(e)
                task.completed_at = datetime.utcnow()

            db.commit()

        finally:
            db.close()

    def get_task_status(self, task_id: str, db: Session) -> Optional[Dict[str, Any]]:
        """获取任务状态"""
        task = db.query(AnalysisTask).filter(
            AnalysisTask.task_id == task_id
        ).first()

        if not task:
            return None

        return {
            "task_id": task.task_id,
            "status": task.status,
            "progress": task.task_metadata.get("progress", 0) if task.metadata else 0,
            "result": task.output_data,
            "error": task.error_message,
            "created_at": task.created_at,
            "completed_at": task.completed_at
        }