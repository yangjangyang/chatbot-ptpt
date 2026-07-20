from fastapi import APIRouter, Request
from pydantic import BaseModel
from fastapi.responses import FileResponse
import os
from app.database import (
    check_admin_login,
    update_admin_password
)

print("AUTH LOADED")

router = APIRouter()


class LoginData(BaseModel):
    username: str
    password: str

class PasswordData(BaseModel):
    old_password: str
    new_password: str


@router.post("/api/admin/login")
def login(data: LoginData, request: Request):

    if check_admin_login(
       data.username,
       data.password
    ):
        request.session["admin"] = True

        return {
            "success": True
        }

    return {
        "success": False
    }


@router.get("/login")
def login_page():

    return FileResponse(
        os.path.join(
            "app",
            "static",
            "admin",
            "login.html"
        )
    )


@router.post("/api/admin/logout")
def api_logout(request: Request):

    request.session.clear()

    return {
        "success": True
    }

from fastapi.responses import RedirectResponse


@router.get("/logout")
def logout_page(request: Request):

    request.session.clear()

    return RedirectResponse("/login")

@router.put("/api/admin/password")
def change_password(data: PasswordData):

    ok = update_admin_password(
        data.old_password,
        data.new_password
    )

    if ok:

        return {
            "success": True
        }

    return {
        "success": False,
        "message": "Old password incorrect."
    }



