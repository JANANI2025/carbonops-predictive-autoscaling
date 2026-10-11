import os
from pathlib import Path
from flask import Flask
from dotenv import load_dotenv


def create_app():
    load_dotenv()
    app = Flask(__name__)
    # Resolve relative paths from the project root, not the caller's working directory.
    project_root = Path(__file__).resolve().parent.parent
    artifact_dir = Path(os.getenv("ARTIFACT_DIR", "artifacts"))
    prediction_dir = Path(os.getenv("PREDICTION_DIR", os.getenv("ARTIFACT_DIR", "artifacts")))
    if not artifact_dir.is_absolute():
        artifact_dir = project_root / artifact_dir
    if not prediction_dir.is_absolute():
        prediction_dir = project_root / prediction_dir
    app.config["ARTIFACT_DIR"] = str(artifact_dir)
    app.config["PREDICTION_DIR"] = str(prediction_dir)
    from .routes import bp
    app.register_blueprint(bp)
    return app
