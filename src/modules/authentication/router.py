from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from db.session import get_db


from modules.authentication.schemas import (
    UserRegister,
    UserResponse,
    LoginRequest,
    LoginResponse,
    RefreshRequest,
    RefreshResponse,
)

from modules.authentication.services import (
    register_user,
    login_user,
    refresh_access_token,
    UserAlreadyExistsError,
    InvalidCredentialsError,
    InactiveUserError,
    InvalidRefreshTokenError,
)


from modules.authentication.dependencies import get_current_user
from modules.authentication.models import User
from modules.authentication.rate_limit import rate_limit_by_ip
from core.config import settings

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post(
    "/register",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register(
    request: UserRegister,
    db: AsyncSession = Depends(get_db),
    _rate_limit: None = Depends(
        rate_limit_by_ip("auth.register", limit=5, window_seconds=300)
    ),
):
    try:
        user = await register_user(
            db=db,
            email=str(request.email),
            password=request.password,
        )
        return user

    except UserAlreadyExistsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc


@router.post("/login", response_model=LoginResponse)
async def login(
    request: LoginRequest,
    db: AsyncSession = Depends(get_db),
    _rate_limit: None = Depends(
        rate_limit_by_ip("auth.login", limit=10, window_seconds=60)
    ),
):
    try:
        user, access_token, refresh_token = await login_user(
            db=db,
            email=str(request.email),
            password=request.password,
        )

        return LoginResponse(
            access_token=access_token,
            refresh_token=refresh_token,
            expires_in=settings.access_token_expire_minutes * 60,
            refresh_token_expires_in=settings.refresh_token_expire_days * 86400,
            user=user,
        )

    except InvalidCredentialsError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    except InactiveUserError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc


@router.post("/refresh", response_model=RefreshResponse)
async def refresh(
    request: RefreshRequest,
    db: AsyncSession = Depends(get_db),
    _rate_limit: None = Depends(
        rate_limit_by_ip("auth.refresh", limit=30, window_seconds=60)
    ),
):
    try:
        access_token = await refresh_access_token(
            db=db,
            refresh_token=request.refresh_token,
        )
        return RefreshResponse(
            access_token=access_token,
            expires_in=settings.access_token_expire_minutes * 60,
        )
    except InvalidRefreshTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


@router.get("/me", response_model=UserResponse)
async def get_me(
    current_user: User = Depends(get_current_user),
):
    return current_user
