from pydantic import BaseModel, EmailStr
from typing import Optional
from datetime import datetime


class Token(BaseModel):
    """令牌响应"""
    access_token: str
    token_type: str
    username: str
    email: str
    full_name: Optional[str] = None


class TokenData(BaseModel):
    """令牌数据"""
    username: Optional[str] = None


class UserBase(BaseModel):
    """用户基础模型"""
    username: str
    email: EmailStr
    full_name: Optional[str] = None


class UserCreate(UserBase):
    """用户创建模型"""
    password: str


class UserUpdate(UserBase):
    """用户更新模型"""
    password: Optional[str] = None


class UserResponse(UserBase):
    """用户响应模型"""
    id: int
    is_active: bool
    is_superuser: bool
    created_at: datetime

    class Config:
        from_attributes = True  # SQLAlchemy 2.0使用from_attributes替代orm_mode


class UserInDB(UserBase):
    """数据库中的用户模型"""
    id: int
    password_hash: str
    is_active: bool
    is_superuser: bool
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True