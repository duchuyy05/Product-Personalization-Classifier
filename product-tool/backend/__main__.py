from .settings import Settings


def main():
    settings = Settings.from_env()
    settings.validate(http=settings.app_mode == "http")
    if settings.app_mode == "serverless":
        from .serverless import run
        run()
    else:
        import uvicorn
        # Exactly one process owns the durable queue and the GPU model bundles.
        uvicorn.run("backend.app:app", host=settings.http_host, port=settings.http_port, workers=1)


if __name__ == "__main__":
    main()

