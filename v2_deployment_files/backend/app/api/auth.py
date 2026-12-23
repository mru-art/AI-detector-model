from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..auth import (COOKIE_NAME, current_admin, dummy_verify, find_user, login_limiter, make_session_token,
                    verify_password)
from ..config import get_settings
from ..database import get_db
from ..models import User

router = APIRouter(prefix="/api/auth", tags=["auth"])


class LoginBody(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


@router.post("/login")
def login(body: LoginBody, request: Request, response: Response, db: Session = Depends(get_db)):
    ip = request.client.host if request.client else "unknown"
    wait = login_limiter.retry_after(ip)
    if wait:
        raise HTTPException(429, f"Too many failed attempts. Try again in {max(1, wait // 60)} minutes.",
                            headers={"Retry-After": str(wait)})

    user = find_user(db, body.username.strip())
    if user is not None:
        ok = verify_password(user.password_hash, body.password) and user.is_active
    else:
        dummy_verify(body.password)
        ok = False
    if not ok:
        login_limiter.failure(ip)
        raise HTTPException(401, "Incorrect username or password.")

    login_limiter.reset(ip)
    s = get_settings()
    response.set_cookie(
        COOKIE_NAME, make_session_token(user.id),
        max_age=s.session_hours * 3600, httponly=True, samesite="lax", secure=s.cookie_secure, path="/",
    )
    return {"username": user.username}


@router.post("/logout")
def logout(response: Response):
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"ok": True}


@router.get("/me")
def me(admin: User = Depends(current_admin)):
    return {"username": admin.username}
