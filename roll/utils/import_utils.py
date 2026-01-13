import importlib
from importlib.util import find_spec
from typing import Any, Optional

from roll.utils.logging import get_logger
import traceback


logger = get_logger()


def is_vllm_available() -> bool:
    return find_spec("vllm") is not None


def can_import_class(class_path: str) -> bool:
    try:
        module_path, class_name = class_path.rsplit(".", 1)
        module = importlib.import_module(module_path)
        getattr(module, class_name)
        return True
    except Exception as e:
        # 打印完整 traceback，便于定位到底是哪个模块/哪一行导入失败
        tb_str = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        logger.error(f"Failed to import class {class_path}: {e}\n{tb_str}")
        return False


def safe_import_class(class_path: str) -> Optional[Any]:
    if can_import_class(class_path):
        module_path, class_name = class_path.rsplit(".", 1)
        module = importlib.import_module(module_path)
        cls = getattr(module, class_name)
        return cls
    else:
        return None
