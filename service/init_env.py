"""Create a local .env with independent credentials for the API and Postgres."""

import secrets
from pathlib import Path


def main() -> None:
    directory = Path(__file__).resolve().parent
    template = (directory / ".env.example").read_text(encoding="utf-8")
    for key in ("POSTGRES_PASSWORD", "JWT_SECRET", "DEMO_PASSWORD", "VIEWER_PASSWORD"):
        template = template.replace(f"{key}=\n", f"{key}={secrets.token_urlsafe(32)}\n")

    target = directory / ".env"
    try:
        target.touch(mode=0o600, exist_ok=False)
    except FileExistsError:
        raise SystemExit(".env уже существует. Проверьте настройки вручную.") from None
    target.write_text(template, encoding="utf-8")


if __name__ == "__main__":
    main()
