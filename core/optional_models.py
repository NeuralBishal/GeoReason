from importlib.util import find_spec
from config import BASE_DIR, Config


def available(name):
    if name == "rf":
        return True
    if name not in ("siamese", "bit"):
        return False
    if not all(find_spec(p) for p in ("torch", "torchvision")):
        return False
    if name == "siamese":
        return Config.SIAMESE_MODEL_PATH.is_file()
    return ((BASE_DIR / "BIT_CD/models/networks.py").is_file()
            and (Config.BIT_CHECKPOINT_PATH.is_file() or
                 (Config.BIT_MODEL_DIR / "best_ckpt_levir_mci.pt").is_file()))


def optional_engine(name):
    if not available(name):
        raise FileNotFoundError("Missing optional model assets")
    if name == "bit":
        from core.bit_detection import get_bit_engine
        return get_bit_engine()
    from core.siamese_detection import get_siamese_engine
    return get_siamese_engine()
