import os
import tempfile
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    api_key: str = ""
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    timeout: int = 1800
    max_upload_bytes: int = 20 * 1024 * 1024
    max_files: int = 5
    max_pages: int = 30
    max_pixels: int = 16_000_000
    max_text_chars: int = 100_000
    ocr_timeout: int = 120
    systemone_timeout: int = 600
    ocr_language: str = "eng"
    tesseract_cmd: str = "tesseract"
    debug_mode: bool = False
    debug_log_dir: str = ""
    systemone_ip: str = ""
    systemone_port: int = 8009
    systemone_api_key: str = ""
    systemone_model: str = "kev-latest"
    # Retained for configuration compatibility; each decision now has its own call.
    transaction_batch_size: int = 10

    @property
    def systemone_base_url(self):
        host = f"[{self.systemone_ip}]" if ":" in self.systemone_ip else self.systemone_ip
        return f"http://{host}:{self.systemone_port}"

    @classmethod
    def from_env(cls):
        return cls(
            api_key=os.getenv("OCR_API_KEY", ""),
            llm_base_url=os.getenv("LLM_BASE_URL", "").rstrip("/"),
            llm_api_key=os.getenv("LLM_API_KEY", ""),
            llm_model=os.getenv("LLM_MODEL", ""),
            systemone_ip=os.getenv("SYSTEMONE_IP", "").strip(),
            systemone_port=int(os.getenv("SYSTEMONE_PORT", "8009")),
            systemone_api_key=os.getenv("SYSTEMONE_API_KEY", ""),
            systemone_model=os.getenv("SYSTEMONE_MODEL", "kev-latest"),
            transaction_batch_size=int(os.getenv("TRANSACTION_BATCH_SIZE", "10")),
            timeout=int(os.getenv("REQUEST_TIMEOUT_SECONDS", "1800")),
            systemone_timeout=int(os.getenv("SYSTEMONE_TIMEOUT_SECONDS", "600")),
            ocr_timeout=int(os.getenv("OCR_TIMEOUT_SECONDS", "120")),
            ocr_language=os.getenv("OCR_LANGUAGE", "eng"),
            tesseract_cmd=os.getenv("TESSERACT_CMD", "tesseract"),
            debug_mode=os.getenv("DEBUG_MODE", "FALSE").strip().upper() == "TRUE",
            debug_log_dir=os.getenv("DEBUG_LOG_DIR", os.path.join(tempfile.gettempdir(), "ocr-processor-debug")),
        )

