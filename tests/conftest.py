"""Keep ordinary tests independent of deployed services."""
import os

os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["AWS_ENDPOINT_URL_S3"] = ""
os.environ["GEMINI_API_KEY"] = ""
