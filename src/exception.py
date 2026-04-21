import sys
from src.logger import get_logger

logger = get_logger(__name__)


def error_message_detail(error: Exception, error_detail: sys) -> str:
    """Extract file name, line number, and message from an exception."""
    _, _, exc_tb = error_detail.exc_info()
    file_name = exc_tb.tb_frame.f_code.co_filename
    line_number = exc_tb.tb_lineno
    message = (
        f"Error in script: [{file_name}] "
        f"at line [{line_number}] — {str(error)}"
    )
    return message


class CustomException(Exception):
    """Wraps any exception with file + line context and logs it automatically."""

    def __init__(self, error: Exception, error_detail: sys):
        super().__init__(str(error))
        self.error_message = error_message_detail(error, error_detail)
        logger.error(self.error_message)

    def __str__(self) -> str:
        return self.error_message