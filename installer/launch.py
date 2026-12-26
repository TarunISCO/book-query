import os
from pathlib import Path
import sys

from streamlit.web import bootstrap

from documents import MAX_FILE_MB


def main() -> None:
    app = Path(__file__).resolve().with_name("app.py")
    os.chdir(app.parent)
    options = {
        "browser_gatherUsageStats": False,
        "client_toolbarMode": "minimal",
        "global_developmentMode": False,
        "server_address": "127.0.0.1",
        "server_fileWatcherType": "none",
        "server_headless": "--headless" in sys.argv[1:],
        "server_maxUploadSize": MAX_FILE_MB,
        "server_showEmailPrompt": False,
    }
    print("Opening Document Q&A. Keep this window open while you use the app.")
    print("Close this window when you're done.")
    bootstrap.load_config_options(options)
    bootstrap.run(str(app), False, [], options)


if __name__ == "__main__":
    main()
