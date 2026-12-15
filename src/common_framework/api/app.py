"""Reusable FastAPI application factory with pre-configured middlewares and exception handlers."""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional, Sequence
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from common_framework._version import __version__
from common_framework.core.config import Settings, get_settings
from common_framework.core.exceptions import (
    AuthenticationError,
    ConfigurationError,
    FrameworkError,
    LLMProviderError,
    ModelNotFoundError,
    RateLimitError,
    StructuredOutputError,
)
from common_framework.tools.base import ToolExecutionError
from common_framework.tools.registry import ToolNotFoundError

logger = logging.getLogger("common_framework.api")


def setup_exception_handlers(app: FastAPI) -> None:
    """Register automatic exception handlers translating framework exceptions to standardized HTTP responses."""

    @app.exception_handler(RateLimitError)
    async def rate_limit_handler(request: Request, exc: RateLimitError) -> JSONResponse:
        logger.warning("Rate limit exceeded on %s %s: %s", request.method, request.url.path, exc.message)
        headers = {}
        if exc.retry_after is not None:
            headers["Retry-After"] = str(int(exc.retry_after))
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={
                "error": "rate_limit_exceeded",
                "message": exc.message,
                "provider": exc.provider,
                "retry_after": exc.retry_after,
            },
            headers=headers,
        )

    @app.exception_handler(AuthenticationError)
    async def auth_error_handler(request: Request, exc: AuthenticationError) -> JSONResponse:
        logger.error("Authentication failure on %s %s: %s", request.method, request.url.path, exc.message)
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={
                "error": "authentication_failed",
                "message": exc.message,
                "provider": exc.provider,
            },
            headers={"WWW-Authenticate": "Bearer"},
        )

    @app.exception_handler(ModelNotFoundError)
    async def model_not_found_handler(request: Request, exc: ModelNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={
                "error": "model_not_found",
                "message": exc.message,
                "provider": exc.provider,
            },
        )

    @app.exception_handler(ToolNotFoundError)
    async def tool_not_found_handler(request: Request, exc: ToolNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={
                "error": "tool_not_found",
                "message": exc.message,
                "tool_name": exc.tool_name,
            },
        )

    @app.exception_handler(ToolExecutionError)
    async def tool_execution_handler(request: Request, exc: ToolExecutionError) -> JSONResponse:
        logger.warning("Tool execution error: %s", exc.message)
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "error": "tool_execution_failed",
                "message": exc.message,
                "tool_name": exc.tool_name,
                "details": exc.details,
            },
        )

    @app.exception_handler(StructuredOutputError)
    async def structured_output_handler(request: Request, exc: StructuredOutputError) -> JSONResponse:
        logger.error("Structured output parsing error: %s", exc.message)
        cfg = getattr(request.app.state, "settings", None) or get_settings()
        # Do not expose raw LLM output in production — it may contain sensitive prompt templates
        raw = None if cfg.framework_env == "production" else exc.raw_output
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={
                "error": "structured_output_validation_failed",
                "message": exc.message,
                "raw_output": raw,
            },
        )

    @app.exception_handler(LLMProviderError)
    async def llm_provider_error_handler(request: Request, exc: LLMProviderError) -> JSONResponse:
        logger.error("Upstream LLM provider failure: %s", exc.message)
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={
                "error": "upstream_provider_error",
                "message": exc.message,
                "provider": exc.provider,
            },
        )

    @app.exception_handler(ConfigurationError)
    async def configuration_error_handler(request: Request, exc: ConfigurationError) -> JSONResponse:
        logger.error("Configuration error: %s", exc.message)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "configuration_error",
                "message": exc.message,
            },
        )

    @app.exception_handler(FrameworkError)
    async def generic_framework_handler(request: Request, exc: FrameworkError) -> JSONResponse:
        logger.error("Internal framework error: %s", exc.message)
        cfg = getattr(request.app.state, "settings", None) or get_settings()
        # Do not expose internal details in production responses
        details = None if cfg.framework_env == "production" else exc.details
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "internal_framework_error",
                "message": exc.message,
                "details": details,
            },
        )


def create_app(
    title: str = "AI Common Framework Service",
    version: Optional[str] = None,
    description: str = "Production-ready REST and MCP service powered by AI RAG Common Framework.",
    cors_origins: Optional[Sequence[str]] = None,
    cors_methods: Optional[Sequence[str]] = None,
    cors_headers: Optional[Sequence[str]] = None,
    enable_healthcheck: bool = True,
    include_metrics: bool = True,
    enable_metrics: Optional[bool] = None,
    rag_engine: Optional[Any] = None,
    enable_rag_routes: bool = False,
    rag_prefix: str = "/rag",
    rag_api_key: Optional[str] = None,
    rag_rate_limit_requests: Optional[int] = None,
    rag_rate_limit_window_seconds: float = 60.0,
    rag_rate_limit_key_func: Optional[Callable[[Request], str]] = None,
    rag_dependencies: Optional[Sequence[Any]] = None,
    mcp_server: Optional[Any] = None,
    mcp_prefix: str = "/mcp",
    mcp_api_key: Optional[str] = None,
    mcp_disable_dns_protection: bool = False,
    settings: Optional[Settings] = None,
    **fastapi_kwargs: Any,
) -> FastAPI:
    """Create and configure a production-ready FastAPI application."""
    active_settings = settings or get_settings()
    app_version = version or __version__

    app = FastAPI(
        title=title,
        version=app_version,
        description=description,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        **fastapi_kwargs,
    )

    # Attach framework settings and optional components to application state
    app.state.settings = active_settings
    app.state.rag_engine = rag_engine
    app.state.mcp_server = mcp_server

    # CORS Middleware configuration
    origins = list(cors_origins) if cors_origins is not None else ["*"]
    methods = list(cors_methods) if cors_methods is not None else ["*"]
    headers = list(cors_headers) if cors_headers is not None else ["*"]

    if active_settings.framework_env == "production" and (cors_origins is None or "*" in origins):
        logger.warning(
            "CORS wildcard origin enabled in production environment; specify explicit cors_origins for secure deployments."
        )

    # Per the CORS spec, Access-Control-Allow-Credentials cannot be combined with
    # Access-Control-Allow-Origin: * — doing so enables cross-origin credential theft.
    # Credentials are only enabled when explicit (non-wildcard) origins are provided.
    allow_credentials = bool(cors_origins and "*" not in origins)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=allow_credentials,
        allow_methods=methods,
        allow_headers=headers,
    )

    # Global Exception Handlers
    setup_exception_handlers(app)

    # Health & Readiness Endpoints
    if enable_healthcheck:
        @app.get("/healthz", tags=["System"], summary="Health check")
        async def health_check() -> dict[str, Any]:
            return {
                "status": "ok",
                "version": app_version,
                "env": active_settings.framework_env,
            }

        @app.get("/readyz", tags=["System"], summary="Readiness probe")
        async def readiness_probe() -> dict[str, Any]:
            return {
                "ready": True,
                "default_provider": active_settings.default_provider,
                "default_model": active_settings.default_model,
            }

    # Mount Prometheus metrics endpoint
    metrics_enabled = include_metrics if enable_metrics is None else (include_metrics and enable_metrics)
    if metrics_enabled:
        from common_framework.observability.metrics import create_metrics_router

        app.include_router(create_metrics_router())

    # Mount optional standard RAG routes
    if enable_rag_routes:
        from common_framework.api.routes.rag import create_rag_router

        app.include_router(
            create_rag_router(
                engine=rag_engine,
                prefix=rag_prefix,
                api_key=rag_api_key,
                rate_limit_requests=rag_rate_limit_requests,
                rate_limit_window_seconds=rag_rate_limit_window_seconds,
                rate_limit_key_func=rag_rate_limit_key_func,
                dependencies=rag_dependencies,
            )
        )

    # Mount optional MCP server over SSE
    if mcp_server is not None:
        from common_framework.api.mcp import mount_mcp_to_fastapi

        mount_mcp_to_fastapi(
            app=app,
            mcp_server=mcp_server,
            prefix=mcp_prefix,
            api_key=mcp_api_key,
            disable_dns_protection=mcp_disable_dns_protection,
        )

    return app

