# scripts/init_db.py

"""
初始化数据库，创建默认用户
"""

import sys
from pathlib import Path

# 添加项目根目录到Python路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.common.database import SessionLocal, engine, Base
from app.models.base import User
from app.core.security import get_password_hash


def init_database():
    """初始化数据库"""
    # 创建所有表
    Base.metadata.create_all(bind=engine)
    print("数据库表创建成功")

    # 创建默认管理员用户
    db = SessionLocal()
    try:
        # 检查是否已存在管理员
        admin = db.query(User).filter(User.username == "admin").first()
        if not admin:
            admin = User(
                username="admin",
                email="admin@example.com",
                password_hash=get_password_hash("admin123"),
                full_name="系统管理员",
                is_active=True,
                is_superuser=True
            )
            db.add(admin)
            db.commit()
            print("默认管理员用户创建成功")
            print("用户名: admin")
            print("密码: admin123")
        else:
            print("管理员用户已存在")

    finally:
        db.close()


if __name__ == "__main__":
    init_database()