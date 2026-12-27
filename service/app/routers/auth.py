from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.auth import create_access_token, verify_password
from app.config import Settings, get_settings
from app.db import get_db
from app.openapi_docs import RESP_422
from app.repositories import get_user_by_username
from app.schemas import LoginRequest, TokenResponse

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Получить JWT",
    description=(
        "Проверяет логин и пароль, возвращает JWT со сроком действия и user_id. "
        "Используйте логин и пароль из .env. "
        "Для запуска и удаления экспериментов нужна роль admin. "
        "Дальше передавайте заголовок Authorization: Bearer <access_token> "
        "или кнопку Authorize в Swagger."
    ),
    responses={401: {"description": "Неверный логин или пароль."}, **RESP_422},
)
def login(
    body: LoginRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TokenResponse:
    user = get_user_by_username(db, body.username)
    if user is None or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
    token, expires_in = create_access_token(user, settings)
    return TokenResponse(
        access_token=token,
        expires_in=expires_in,
        user_id=user.id,
        role=user.role,
    )
