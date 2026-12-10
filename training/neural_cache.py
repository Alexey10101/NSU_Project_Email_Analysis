"""сохраняет рассчитанные признаки fastdetector между запусками."""

import hashlib
import json
from pathlib import Path

from model_utils import save_json
from neural_analyze import get_detector, DEFAULT_REF_MODEL, DEFAULT_EVAL_MODEL


class CachedDetector:
    def __init__(self, folder, ref_name=DEFAULT_REF_MODEL, eval_name=DEFAULT_EVAL_MODEL):
        self.detector = get_detector(ref_name, eval_name)
        self.mask_name, self.eval_name = self.detector.mask_name, self.detector.eval_name
        self.folder = Path(folder)
        from neural_analyze import __file__ as source
        self.identity = hashlib.sha256(Path(source).read_bytes()).hexdigest()

    def evaluate(self, text, perturbations, seed):
        key = hashlib.sha256(json.dumps([self.identity, self.mask_name, self.eval_name, perturbations, seed, text],
                                       ensure_ascii=False).encode("utf-8")).hexdigest()
        path = self.folder / (key + ".json")
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        result = self.detector.evaluate(text, perturbations, seed)
        save_json(path, result)
        return result
