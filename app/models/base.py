# backend/app/models/base.py (修复版本)

from sqlalchemy import Column, BigInteger, Integer, String, DateTime, JSON, Boolean, ForeignKey, Index, Text, Float
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship

from app.common.database import Base


class User(Base):
    """用户表"""
    __tablename__ = "users"

    id = Column(BigInteger, primary_key=True, index=True)
    username = Column(String(50), unique=True, nullable=False, index=True)
    email = Column(String(100), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    full_name = Column(String(100))
    is_active = Column(Boolean, default=True)
    is_superuser = Column(Boolean, default=False)
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())

    # 关系映射
    tasks = relationship("AnalysisTask", back_populates="user")
    datasets = relationship("Dataset", back_populates="user")
    prediction_records = relationship("PredictionRecord", back_populates="user")


class AnalysisTask(Base):
    """分析任务表"""
    __tablename__ = "analysis_tasks"

    id = Column(BigInteger, primary_key=True, index=True)
    task_id = Column(String(50), unique=True, nullable=False, index=True)
    user_id = Column(BigInteger, ForeignKey("users.id"))
    task_type = Column(String(50), nullable=False, index=True)
    task_name = Column(String(200))
    status = Column(String(20), default='pending', index=True)
    priority = Column(Integer, default=5)
    input_data = Column(JSON)
    output_data = Column(JSON)
    task_metadata = Column(JSON)
    error_message = Column(Text)
    started_at = Column(DateTime)
    completed_at = Column(DateTime)
    created_at = Column(DateTime, server_default=func.now(), index=True)
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())

    # 关系映射
    user = relationship("User", back_populates="tasks")
    image_comparison_details = relationship("ImageComparisonTask", back_populates="task", uselist=False)
    training_logs = relationship("TrainingLog", back_populates="task")

    # 索引
    __table_args__ = (
        Index('idx_user_task_type_created', 'user_id', 'task_type', 'created_at'),
        Index('idx_user_status_created', 'user_id', 'status', 'created_at'),
    )

    model_config = {"protected_namespaces": ()}


class AIModel(Base):
    """AI模型表"""
    __tablename__ = "ai_models"

    id = Column(BigInteger, primary_key=True, index=True)
    model_id = Column(String(50), unique=True, nullable=False)
    name = Column(String(100), nullable=False)
    type = Column(String(50), nullable=False, index=True)
    version = Column(String(20))
    description = Column(Text)
    config = Column(JSON)
    performance_metrics = Column(JSON)
    file_path = Column(String(500))

    # YOLO相关新字段
    model_format = Column(String(20), default="pytorch", comment="模型格式")
    dataset_classes = Column(JSON, comment="训练数据集类别")
    training_task_id = Column(String(50), comment="关联的训练任务ID")
    model_size_mb = Column(Float, comment="模型文件大小(MB)")
    inference_speed_fps = Column(Float, comment="推理速度(FPS)")
    jetson_optimized = Column(Boolean, default=False, comment="是否为Jetson优化")
    download_count = Column(Integer, default=0, comment="下载次数")
    prediction_count = Column(Integer, default=0, comment="预测使用次数")
    last_used_at = Column(DateTime, comment="最后使用时间")
    remote_model_path = Column(String(500), comment="Ubuntu服务器模型路径")

    is_active = Column(Boolean, default=True, index=True)
    created_by = Column(BigInteger, ForeignKey("users.id"))
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())

    # 关系映射
    prediction_records = relationship("PredictionRecord", back_populates="model")

    # 解决 Pydantic 命名空间冲突警告
    model_config = {"protected_namespaces": ()}


class MLTrainingTask(Base):
    """机器学习训练任务表"""
    __tablename__ = "ml_training_tasks"

    id = Column(BigInteger, primary_key=True, index=True)
    task_id = Column(String(50), ForeignKey("analysis_tasks.task_id"), nullable=False)
    model_type = Column(String(50))
    dataset_info = Column(JSON)
    training_config = Column(JSON)
    training_server = Column(String(100))
    metrics = Column(JSON)
    model_path = Column(String(500))

    # YOLO相关新字段
    remote_task_id = Column(String(50), comment="Ubuntu服务器任务ID")
    dataset_id = Column(String(50), ForeignKey("datasets.dataset_id"), comment="关联数据集ID")
    epochs = Column(Integer, default=100, comment="训练轮数")
    batch_size = Column(Integer, default=16, comment="批次大小")
    img_size = Column(Integer, default=640, comment="图像尺寸")
    device = Column(String(10), default="0", comment="GPU设备号")
    current_epoch = Column(Integer, default=0, comment="当前训练轮数")
    progress = Column(Float, default=0.0, comment="训练进度")
    best_accuracy = Column(Float, comment="最佳准确率")
    best_loss = Column(Float, comment="最佳损失值")
    training_start_time = Column(DateTime, comment="训练开始时间")
    training_end_time = Column(DateTime, comment="训练结束时间")
    estimated_time_remaining = Column(Integer, comment="预计剩余时间(秒)")
    gpu_memory_used = Column(Float, comment="GPU内存使用量(MB)")
    log_file_path = Column(String(500), comment="日志文件路径")
    error_message = Column(Text, comment="详细错误信息")

    # 关系映射
    task = relationship("AnalysisTask")
    dataset = relationship("Dataset", back_populates="training_tasks")

    model_config = {"protected_namespaces": ()}


# 新增的模型类

class Dataset(Base):
    """数据集模型"""
    __tablename__ = "datasets"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    dataset_id = Column(String(50), unique=True, nullable=False, comment="数据集ID")
    user_id = Column(BigInteger, ForeignKey("users.id"), nullable=False, comment="用户ID")

    # 基本信息
    name = Column(String(100), nullable=False, comment="数据集名称")
    description = Column(Text, comment="数据集描述")
    version = Column(String(20), default="1.0", comment="数据集版本")

    # 数据集配置
    classes = Column(JSON, nullable=False, comment="类别列表")
    num_classes = Column(Integer, nullable=False, comment="类别数量")
    dataset_type = Column(String(20), default="YOLO", comment="数据集格式")

    # 数据统计
    total_images = Column(Integer, default=0, comment="图像总数")
    train_images = Column(Integer, default=0, comment="训练图像数")
    val_images = Column(Integer, default=0, comment="验证图像数")
    test_images = Column(Integer, default=0, comment="测试图像数")

    # 存储信息
    storage_path = Column(String(500), comment="存储路径")
    remote_path = Column(String(500), comment="Ubuntu服务器路径")
    file_size = Column(BigInteger, comment="数据集大小(字节)")

    # 状态信息
    status = Column(String(20), default="uploading", comment="状态")
    upload_progress = Column(Float, default=0.0, comment="上传进度")
    validation_status = Column(String(20), default="pending", comment="验证状态")

    # 审计字段
    created_at = Column(DateTime, default=func.now(), comment="创建时间")
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now(), comment="更新时间")

    # 关系
    user = relationship("User", back_populates="datasets")
    training_tasks = relationship("MLTrainingTask", back_populates="dataset")

    model_config = {"protected_namespaces": ()}


class TrainingLog(Base):
    """训练日志模型"""
    __tablename__ = "training_logs"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    task_id = Column(String(50), ForeignKey("analysis_tasks.task_id"), nullable=False, comment="关联任务ID")
    remote_task_id = Column(String(50), comment="Ubuntu服务器任务ID")

    # 训练基本信息
    epoch = Column(Integer, nullable=False, comment="训练轮数")
    step = Column(Integer, comment="训练步数")

    # 训练指标
    train_loss = Column(Float, comment="训练损失")
    val_loss = Column(Float, comment="验证损失")
    train_accuracy = Column(Float, comment="训练准确率")
    val_accuracy = Column(Float, comment="验证准确率")
    learning_rate = Column(Float, comment="学习率")

    # YOLO特定指标
    precision_val = Column(Float, comment="精确率")
    recall_val = Column(Float, comment="召回率")
    f1_score = Column(Float, comment="F1分数")
    map_50 = Column(Float, comment="mAP@0.5")
    map_95 = Column(Float, comment="mAP@0.5:0.95")

    # 时间和资源信息
    epoch_time = Column(Float, comment="本轮训练时间(秒)")
    gpu_memory = Column(Float, comment="GPU内存使用(MB)")
    cpu_usage = Column(Float, comment="CPU使用率")

    # 额外信息
    log_data = Column(JSON, comment="额外的日志数据")

    # 时间戳
    timestamp = Column(DateTime, default=func.now(), comment="记录时间")

    # 关系
    task = relationship("AnalysisTask", back_populates="training_logs")

    model_config = {"protected_namespaces": ()}


class PredictionRecord(Base):
    """预测记录模型"""
    __tablename__ = "prediction_records"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    prediction_id = Column(String(50), unique=True, nullable=False, comment="预测记录ID")
    user_id = Column(BigInteger, ForeignKey("users.id"), nullable=False, comment="用户ID")
    model_id = Column(String(50), ForeignKey("ai_models.model_id"), nullable=False, comment="使用的模型ID")

    # 输入信息
    image_name = Column(String(200), comment="图像文件名")
    image_path = Column(String(500), comment="图像文件路径")
    image_size = Column(JSON, comment="图像尺寸")

    # 预测参数
    confidence_threshold = Column(Float, default=0.5, comment="置信度阈值")
    iou_threshold = Column(Float, default=0.45, comment="IoU阈值")

    # 预测结果
    predictions = Column(JSON, comment="预测结果详情")
    num_detections = Column(Integer, default=0, comment="检测到的对象数量")

    # 性能信息
    inference_time_ms = Column(Float, comment="推理时间(毫秒)")
    preprocessing_time_ms = Column(Float, comment="预处理时间(毫秒)")
    postprocessing_time_ms = Column(Float, comment="后处理时间(毫秒)")

    # 结果文件
    result_image_path = Column(String(500), comment="结果图像路径")
    result_json_path = Column(String(500), comment="结果JSON路径")

    # 设备信息
    device_type = Column(String(20), comment="设备类型")
    device_info = Column(JSON, comment="设备详细信息")

    # 审计字段
    created_at = Column(DateTime, default=func.now(), comment="创建时间")

    # 关系
    user = relationship("User", back_populates="prediction_records")
    model = relationship("AIModel", back_populates="prediction_records")

    model_config = {"protected_namespaces": ()}


class SystemMonitoring(Base):
    """系统监控模型"""
    __tablename__ = "system_monitoring"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    server_type = Column(String(20), nullable=False, comment="服务器类型")
    server_address = Column(String(100), nullable=False, comment="服务器地址")

    # 系统资源信息
    cpu_usage = Column(Float, comment="CPU使用率")
    memory_usage = Column(Float, comment="内存使用率")
    disk_usage = Column(Float, comment="磁盘使用率")

    # GPU信息
    gpu_available = Column(Boolean, default=False, comment="GPU是否可用")
    gpu_usage = Column(Float, comment="GPU使用率")
    gpu_memory_usage = Column(Float, comment="GPU内存使用率")
    gpu_temperature = Column(Float, comment="GPU温度")

    # 服务状态
    service_status = Column(String(20), default="unknown", comment="服务状态")
    running_tasks = Column(Integer, default=0, comment="正在运行的任务数")
    pending_tasks = Column(Integer, default=0, comment="等待中的任务数")

    # 网络信息
    response_time_ms = Column(Float, comment="响应时间(毫秒)")
    last_ping_at = Column(DateTime, comment="最后ping时间")

    # 其他信息
    extra_data = Column(JSON, comment="额外的监控数据")

    # 时间戳
    recorded_at = Column(DateTime, default=func.now(), comment="记录时间")