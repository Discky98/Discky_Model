"""Launch the Discky web workspace and document-trained AI API server."""

import os
import uvicorn


def main() -> None:
    host = os.getenv("DISCKY_HOST", "127.0.0.1")
    port = int(os.getenv("DISCKY_PORT", "8000"))
    uvicorn.run("app.server:app", host=host, port=port, reload=True)


if __name__ == "__main__":
    main()
