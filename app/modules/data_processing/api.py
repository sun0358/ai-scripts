# app/modules/data_processing/api.py

from fastapi import APIRouter, Depends, HTTPException, Query
from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session
from .schemas import RainMapRequest, RainMapResponse, RainMapHistoryQuery
from .services.rain_map_service import RainMapService
from app.core.dependencies import get_current_user, get_db
from app.models.rain_map import RainMapRecord, RainMapStation

router = APIRouter(prefix="/data-processing", tags=["数据处理"])

# 初始化服务（启用数据库功能）
rain_map_service = RainMapService(save_to_db=True)


@router.post("/rain-map/generate", response_model=RainMapResponse)
async def generate_rain_map(
        request: RainMapRequest,
        current_user=Depends(get_current_user),
        db: Session = Depends(get_db)
):
    """
    生成降雨分布图（增强版）

    - 支持保存到数据库
    - 支持保存图片到磁盘
    - 记录用户操作历史
    """
    result = rain_map_service.generate_rain_map(
        nccode=request.nccode,
        start_time=request.start_time,
        rain_time=request.rain_time,
        accumulate_hours=request.accumulate_hours,
        user_id=current_user.id if request.save_to_db else None,
        save_image_to_disk=request.save_image_to_disk
    )

    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["error"])

    # 如果保存到数据库，返回记录ID
    response = RainMapResponse(**result)
    if request.save_to_db:
        # 查询最新的记录ID
        latest_record = db.query(RainMapRecord) \
            .filter(RainMapRecord.user_id == current_user.id) \
            .order_by(RainMapRecord.id.desc()) \
            .first()
        if latest_record:
            response.record_id = latest_record.id

    return response


@router.get("/rain-map/history")
async def get_rain_map_history(
        query: RainMapHistoryQuery = Depends(),
        current_user=Depends(get_current_user),
        db: Session = Depends(get_db)
):
    """获取用户的降雨图生成历史"""
    query_obj = db.query(RainMapRecord).filter(RainMapRecord.user_id == current_user.id)

    # 应用过滤条件
    if query.station_code:
        query_obj = query_obj.filter(RainMapRecord.station_code == query.station_code)

    if query.start_date:
        query_obj = query_obj.filter(RainMapRecord.created_at >= query.start_date)

    if query.end_date:
        query_obj = query_obj.filter(RainMapRecord.created_at <= query.end_date)

    # 获取总数
    total = query_obj.count()

    # 分页查询
    records = query_obj.order_by(RainMapRecord.created_at.desc()) \
        .offset(query.offset) \
        .limit(query.limit) \
        .all()

    return {
        "total": total,
        "data": [record.to_dict() for record in records],
        "limit": query.limit,
        "offset": query.offset
    }


@router.get("/rain-map/record/{record_id}")
async def get_rain_map_record(
        record_id: int,
        current_user=Depends(get_current_user),
        db: Session = Depends(get_db)
):
    """获取特定的降雨图记录"""
    record = db.query(RainMapRecord) \
        .filter(
        RainMapRecord.id == record_id,
        RainMapRecord.user_id == current_user.id
    ) \
        .first()

    if not record:
        raise HTTPException(status_code=404, detail="记录不存在")

    return record.to_dict()


@router.get("/rain-map/stations", response_model=List[Dict[str, Any]])
async def get_available_stations(
        include_inactive: bool = Query(False, description="是否包含停用的站点"),
        current_user=Depends(get_current_user),
        db: Session = Depends(get_db)
):
    """获取可用的站点列表（从数据库）"""
    # 首先尝试从数据库获取
    query = db.query(RainMapStation)
    if not include_inactive:
        query = query.filter(RainMapStation.is_active == True)

    stations = query.all()

    if stations:
        return [station.to_dict() for station in stations]
    else:
        # 如果数据库为空，返回配置中的站点
        from .config.rain_map_config import RainMapConfig
        return [
            {
                "code": code,
                "name": RainMapConfig.STATION_NAMES.get(code, code),
                "is_active": True
            }
            for code in rain_map_service.get_available_stations()
        ]


@router.get("/rain-map/levels")
async def get_rain_levels(
        current_user=Depends(get_current_user)
):
    """获取降雨等级定义"""
    return rain_map_service.get_rain_levels()


@router.get("/rain-map/config")
async def get_rain_map_config(
        current_user=Depends(get_current_user)
):
    """获取降雨图配置信息"""
    from .config.rain_map_config import RainMapConfig

    # 如果是增强版配置
    if hasattr(RainMapConfig, 'get_config_summary'):
        return RainMapConfig.get_config_summary()
    else:
        # 基础版配置
        return {
            "bounds": RainMapConfig.RAIN_BOUNDS,
            "colors": RainMapConfig.RAIN_COLORS,
            "levels": RainMapConfig.RAIN_LEVELS,
            "image_config": RainMapConfig.IMAGE_CONFIG
        }


@router.get("/rain-map/statistics")
async def get_rain_map_statistics(
        station_code: Optional[str] = None,
        current_user=Depends(get_current_user),
        db: Session = Depends(get_db)
):
    """获取降雨图生成统计信息"""
    query = db.query(RainMapRecord).filter(RainMapRecord.user_id == current_user.id)

    if station_code:
        query = query.filter(RainMapRecord.station_code == station_code)

    records = query.all()

    if not records:
        return {
            "total_count": 0,
            "station_distribution": {},
            "average_rainfall": 0,
            "max_rainfall_record": None
        }

    # 统计信息
    station_counts = {}
    total_rainfall = 0
    max_rainfall = 0
    max_rainfall_record = None

    for record in records:
        # 站点分布
        if record.station_code not in station_counts:
            station_counts[record.station_code] = 0
        station_counts[record.station_code] += 1

        # 降雨量统计
        if record.mean_rainfall:
            total_rainfall += record.mean_rainfall

        if record.max_rainfall and record.max_rainfall > max_rainfall:
            max_rainfall = record.max_rainfall
            max_rainfall_record = record.to_dict()

    return {
        "total_count": len(records),
        "station_distribution": station_counts,
        "average_rainfall": total_rainfall / len(records) if records else 0,
        "max_rainfall_record": max_rainfall_record
    }


# 管理员功能：站点管理
@router.post("/rain-map/stations", include_in_schema=False)
async def create_station(
        station_data: Dict[str, Any],
        current_user=Depends(get_current_user),
        db: Session = Depends(get_db)
):
    """创建新站点（管理员功能）"""
    # 这里应该添加管理员权限检查
    # if not current_user.is_admin:
    #     raise HTTPException(status_code=403, detail="权限不足")

    station = RainMapStation(**station_data)
    db.add(station)
    db.commit()
    db.refresh(station)

    return station.to_dict()