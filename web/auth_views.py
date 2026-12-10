
import os
from functools import wraps
from urllib.parse import urlencode

import requests

from django.http import JsonResponse
from django.shortcuts import render, redirect
from django.urls import reverse
from django.middleware.csrf import rotate_token
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.csrf import csrf_protect
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_http_methods, require_POST


# DeepMASS 原有认证接口
DEEPMASS_API = "http://127.0.0.1:8000/auth"
COOKIE_NAME = "access_token"


def secure_auth_request(request):
    return (
        request.is_secure()
        or os.environ.get("ATNP_ALLOW_HTTP_LOGIN") == "1"
    )


# 验证 DeepMASS Token
def verify_token(token):
    response = requests.get(
        f"{DEEPMASS_API}/me",
        cookies={COOKIE_NAME: token},
        timeout=(3, 5),
        allow_redirects=False
    )

    if response.status_code in (401, 403):
        return None

    response.raise_for_status()

    data = response.json()

    if response.status_code != 200 or data.get("status") != "success":
        raise ValueError("Invalid authentication response")

    user = data.get("user")

    if not isinstance(user, dict) or not user.get("contact_info"):
        raise ValueError("Invalid user information")

    return user["contact_info"]


# 防止登录后跳转到外部网站
def safe_next(url):
    if (
        url
        and url.startswith("/")
        and not url.startswith("//")
        and "\\" not in url
        and url_has_allowed_host_and_scheme(
            url, allowed_hosts=set()
        )
    ):
        return url

    return "/"


# 登录
@never_cache
@csrf_protect
@require_http_methods(["GET", "POST"])
def deepmass_login(request):

    next_url = safe_next(
        request.POST.get("next") or request.GET.get("next")
    )

    context = {"next": next_url}

    if not secure_auth_request(request):
        if request.method == "POST":
            return render(
                request,
                "web/login.html",
                {
                    **context,
                    "error": "Login requires a secure HTTPS connection."
                },
                status=403
            )

    if request.method == "POST":

        email = request.POST.get("email", "").strip()
        password = request.POST.get("password", "")

        if not email or not password:
            context["error"] = "Please enter your email and password."
            return render(request, "web/login.html", context, status=400)

        try:
            response = requests.post(
                f"{DEEPMASS_API}/login",
                data={
                    "contact_info": email,
                    "password": password
                },
                timeout=(3, 10),
                allow_redirects=False
            )

            if response.status_code == 401:
                context["error"] = "Incorrect email or password."
                return render(
                    request, "web/login.html", context, status=401
                )

            response.raise_for_status()

            token = response.cookies.get(COOKIE_NAME)

            if response.status_code != 200 or not token:
                raise ValueError("Missing access token")

            user = verify_token(token)

            if not user:
                raise ValueError("Invalid access token")

        except (requests.RequestException, ValueError):
            context["error"] = "Authentication service unavailable."
            return render(
                request, "web/login.html", context, status=503
            )

        request.session.cycle_key()
        rotate_token(request)

        request.session["deepmass_token"] = token
        request.session["deepmass_user"] = user
        request.session.set_expiry(60 * 60 * 24 * 3)

        return redirect(next_url)

    return render(request, "web/login.html", context)


# 退出 ATNP 登录
@never_cache
@require_POST
@csrf_protect
def deepmass_logout(request):

    request.session.pop("deepmass_token", None)
    request.session.pop("deepmass_user", None)

    request.session.cycle_key()
    rotate_token(request)

    return redirect("home")


# 登录权限装饰器
def deepmass_required(view=None, *, api=False):

    def decorator(func):

        @wraps(func, updated=())
        def wrapper(request, *args, **kwargs):

            token = request.session.get("deepmass_token")

            if token and secure_auth_request(request):

                try:
                    user = verify_token(token)

                except (requests.RequestException, ValueError):
                    return JsonResponse(
                        {"error": "Authentication service unavailable."},
                        status=503
                    )

                if user:
                    request.session["deepmass_user"] = user
                    return func(request, *args, **kwargs)

            request.session.pop("deepmass_token", None)
            request.session.pop("deepmass_user", None)

            if api or request.method != "GET":

                return JsonResponse(
                    {"error": "Please sign in with your DeepMASS account."},
                    status=401
                )

            login_url = reverse("deepmass_login")

            query = urlencode({
                "next": request.get_full_path()
            })

            return redirect(f"{login_url}?{query}")

        return never_cache(csrf_protect(wrapper))

    if view is not None:
        return decorator(view)

    return decorator
