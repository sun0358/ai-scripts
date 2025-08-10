#!/usr/bin/env python3
"""
添加数据库索引脚本
用于优化查询性能，解决排序内存不足的问题
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import text
from app.common.database import engine

def add_indexes():
    """添加性能优化索引"""

    indexes_sql = [
        # 为 analysis_tasks 表添加复合索引
        "CREATE INDEX IF NOT EXISTS idx_user_task_type_created ON analysis_tasks (user_id, task_type, created_at DESC)",
        "CREATE INDEX IF NOT EXISTS idx_user_status_created ON analysis_tasks (user_id, status, created_at DESC)",

        # 优化 created_at 排序查询
        "CREATE INDEX IF NOT EXISTS idx_analysis_tasks_created_desc ON analysis_tasks (created_at DESC)",

        # 为 users 表添加优化索引
        "CREATE INDEX IF NOT EXISTS idx_users_active ON users (is_active)",
    ]

    try:
        with engine.connect() as connection:
            for sql in indexes_sql:
                print(f"执行: {sql}")
                connection.execute(text(sql))
                connection.commit()

        print("✅ 所有索引添加成功！")

    except Exception as e:
        print(f"❌ 添加索引时发生错误: {e}")
        return False

    return True

if __name__ == "__main__":
    print("开始添加数据库索引...")
    success = add_indexes()

    if success:
        print("数据库索引添加完成，查询性能已优化！")
    else:
        print("索引添加失败，请检查数据库连接和权限。")
        sys.exit(1)
