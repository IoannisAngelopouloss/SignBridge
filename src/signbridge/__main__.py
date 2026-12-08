"""Allow ``python -m signbridge``."""

from signbridge.main import main

if __name__ == "__main__":
    raise SystemExit(main())
