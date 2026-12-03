"""
оценивает письма по абзацам через кривизну условной вероятности токенов.
сравнивает лог-вероятности базовой и инструктивной моделей без переписывания текста.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

from model_utils import analyze_path, print_error, print_json
from parser import EmailParser, clean_email_body
from text_analyze import sigmoid


DEFAULT_REF_MODEL = "Qwen/Qwen2.5-1.5B"
DEFAULT_EVAL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_PERTURBATIONS = 1
DEFAULT_SEED = 42


class FastDetector:
    def __init__(self, ref_model_name=DEFAULT_REF_MODEL, eval_model_name=DEFAULT_EVAL_MODEL):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        # mask_name оставлен для совместимости с метаданными catboost
        self.mask_name = ref_model_name
        self.eval_name = eval_model_name
        print(f"загрузка {ref_model_name} и {eval_model_name} на {self.device}...", file=sys.stderr)

        self.tokenizer = AutoTokenizer.from_pretrained(eval_model_name)
        self.eval_model = AutoModelForCausalLM.from_pretrained(
            eval_model_name, dtype=dtype, low_cpu_mem_usage=True).to(self.device).eval()
        self.ref_model = None
        if ref_model_name != eval_model_name:
            if len(AutoTokenizer.from_pretrained(ref_model_name)) != len(self.tokenizer):
                raise ValueError("токенизаторы базовой и оценивающей моделей не совпадают")
            self.ref_model = AutoModelForCausalLM.from_pretrained(
                ref_model_name, dtype=dtype, low_cpu_mem_usage=True).to(self.device).eval()
        print("модели загружены", file=sys.stderr)

    def _score_chunk(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        ids = inputs["input_ids"]
        if ids.shape[-1] < 4:
            return None
        labels = ids[:, 1:]
        with self.torch.inference_mode():
            logits_score = self.eval_model(**inputs, use_cache=False).logits[:, :-1, :].float()
            logits_ref = (logits_score if self.ref_model is None
                          else self.ref_model(**inputs, use_cache=False).logits[:, :-1, :].float())
        vocab = min(logits_ref.size(-1), logits_score.size(-1))
        if int(labels.max().item()) >= vocab:
            return None
        probs_ref = self.torch.softmax(logits_ref[..., :vocab], dim=-1)
        log_probs = self.torch.log_softmax(logits_score[..., :vocab], dim=-1)
        real = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        mean = (probs_ref * log_probs).sum(dim=-1)
        variance = ((probs_ref * log_probs.square()).sum(dim=-1) - mean.square()).clamp(min=0.0)
        total_var = float(variance.sum().item())
        if not math.isfinite(total_var) or total_var <= 1e-8:
            return None
        value = float((real.sum() - mean.sum()).item()) / math.sqrt(total_var)
        return value if math.isfinite(value) else None

    def evaluate(self, text, n_perturbations=DEFAULT_PERTURBATIONS, seed=DEFAULT_SEED):
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunks, pending = [], []
        for paragraph in paragraphs:
            pending.append(paragraph)
            if sum(len(part.split()) for part in pending) >= 20:
                chunks.append("\n\n".join(pending))
                pending.clear()
        if pending:
            tail = "\n\n".join(pending)
            if chunks:
                chunks[-1] = f"{chunks[-1]}\n\n{tail}"
            else:
                chunks.append(tail)

        scores = []
        for chunk in chunks:
            if len(chunk.split()) < 5:
                continue
            score = self._score_chunk(chunk)
            if score is not None:
                scores.append((score, chunk))
        if not scores:
            return dict(neural_ai_status="insufficient_text", neural_discrepancy=None,
                        neural_mean_discrepancy=None, neural_ai_score=None,
                        neural_ai_reasons=["недостаточно текста для анализа"])

        maximum, excerpt = max(scores, key=lambda row: row[0])
        return dict(neural_ai_status="ok", neural_discrepancy=round(maximum, 6),
                    neural_mean_discrepancy=round(sum(x for x, _ in scores) / len(scores), 6),
                    neural_ai_score=None,
                    neural_ai_reasons=["кривизна условной вероятности по абзацам"],
                    most_suspicious_excerpt=excerpt[:120])


_detector = None


def get_detector(ref_model_name=DEFAULT_REF_MODEL, eval_model_name=DEFAULT_EVAL_MODEL):
    global _detector
    if _detector is None or (_detector.mask_name, _detector.eval_name) != (ref_model_name, eval_model_name):
        _detector = FastDetector(ref_model_name, eval_model_name)
    return _detector


def analyze_email_from_file(file_path, n_perturbations=DEFAULT_PERTURBATIONS, seed=DEFAULT_SEED):
    parsed = EmailParser().parse_from_file(file_path)
    text = clean_email_body(parsed.text_plain or parsed.extracted_text_from_html)
    return dict(subject=parsed.subject, **get_detector().evaluate(text, n_perturbations, seed))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("file", type=Path, help="письмо или папка с eml")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--calibration", type=Path, help="json-отчёт проверки нейросети")
    cli.add_argument("--ref-model", default=DEFAULT_REF_MODEL)
    cli.add_argument("--eval-model", default=DEFAULT_EVAL_MODEL)
    cli.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = cli.parse_args()
    try:
        model = get_detector(args.ref_model, args.eval_model)
        report = json.loads(args.calibration.read_text(encoding="utf-8")) if args.calibration else None
        if report:
            if (model.mask_name, model.eval_name) != (report["mask_model"], report["eval_model"]):
                raise ValueError("калибровка рассчитана для других моделей")
            cal = report["calibration"]
            if not cal.get("usable", True):
                raise ValueError("на validation не найден рабочий порог")

        def evaluate(path):
            parsed = EmailParser().parse_from_file(path)
            text = clean_email_body(parsed.text_plain or parsed.extracted_text_from_html)
            result = dict(subject=parsed.subject, **model.evaluate(text, DEFAULT_PERTURBATIONS, args.seed))
            score = result["neural_discrepancy"]
            if report and score is not None:
                probability = sigmoid(cal["weight"] * score + cal["bias"])
                result["neural_ai_score"] = round(probability * 100, 1)
                result["neural_ai_verdict"] = "AI-Edited" if probability >= cal["threshold"] else "Human-Written"
            return result

        result = analyze_path(args.file, evaluate, "neural_ai_status")
        print_json(result, args.output)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as error:
        print_error(error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())