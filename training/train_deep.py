"""
полное дообучение многоязычного классификатора, модели фрагментов или resnet18.
train используется для весов, validation для порога, test для итоговой проверки.
checkpoint позволяет продолжить обучение после перезапуска.
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path
from time import perf_counter

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "analysis"))

from data_io import data_identity, load_records, sha256
from learned_analyze import character_scores, image_tensor, span_labels, span_metrics, text_logits
from model_utils import calculate_metrics, calibrate, save_json
from text_analyze import sigmoid


MODEL = "FacebookAI/xlm-roberta-base"


class Samples:
    def __init__(self, rows, task, tokenizer, max_length, seed):
        self.rows, self.task, self.tokenizer = rows, task, tokenizer
        self.max_length, self.seed, self.epoch = max_length, seed, 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import torch
        row = self.rows[index]
        if self.task == "image_net":
            return dict(pixel_values=image_tensor(Path(row["path"]).read_bytes()), labels=torch.tensor(row["label"]))
        text = row["text"]
        rng = random.Random(self.seed + self.epoch * len(self.rows) + index)
        width = self.max_length * 3
        start = rng.randint(0, max(0, len(text) - width))
        if row.get("spans") and rng.random() < 0.65:
            left, right = rng.choice(row["spans"])
            start = min(max(0, left - width // 3), max(0, len(text) - width))
        encoded = self.tokenizer(text[start:start + width], max_length=self.max_length, truncation=True,
                                 padding="max_length", return_offsets_mapping=True)
        offsets = [(a + start, b + start) if b > a else (0, 0) for a, b in encoded.pop("offset_mapping")]
        spans = row.get("spans")
        if self.task == "spans":
            encoded["labels"] = [-100 if b <= a else int(any(a < end and b > begin for begin, end in spans)) for a, b in offsets]
        elif spans is not None:
            encoded["labels"] = int(any(a < end and b > begin for a, b in offsets if b > a for begin, end in spans))
        else:
            encoded["labels"] = row["label"]
        return {key: torch.tensor(value) for key, value in encoded.items()}


def load_base(task, name, revision=None):
    if task == "image_net":
        import torch
        from torchvision.models import resnet18, ResNet18_Weights
        from torch.nn import Linear
        if Path(name).is_dir():
            model = resnet18(weights=None, num_classes=2)
            model.load_state_dict(torch.load(Path(name) / "model.pt", map_location="cpu", weights_only=True))
            return model, None, str(name)
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
        model.fc = Linear(model.fc.in_features, 2)
        return model, None, "torchvision/resnet18-IMAGENET1K_V1"
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForTokenClassification
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("для символьной разметки нужен быстрый tokenizer")
    loader = AutoModelForTokenClassification if task == "spans" else AutoModelForSequenceClassification
    model = loader.from_pretrained(name, revision=revision, num_labels=2)
    return model, tokenizer, name


def save_checkpoint(path, torch, model, optimizer, scaler, position, identity):
    temporary = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                    position=position, identity=identity, cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []), temporary)
    temporary.replace(path)


def train(args, parts, model, tokenizer, base_model, root, identity):
    import torch
    from torch.utils.data import DataLoader, Subset
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.allow_cpu:
        raise ValueError("cuda недоступна; для сознательного обучения на cpu укажи --allow-cpu")
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    half = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=half)
    checkpoint = root / "checkpoint-training.pt"
    position = dict(epoch=0, batches=0, steps=0)
    if args.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("checkpoint относится к другому датасету или параметрам")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        position = state["position"]
        torch.set_rng_state(state["cpu_rng"])
        if half and state["cuda_rng"]:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    samples = Samples(parts["train"], args.task, tokenizer, args.max_length, args.seed)
    total_batches = math.ceil(len(samples) / args.batch_size)
    for epoch in range(position["epoch"], args.epochs):
        samples.epoch = epoch
        order = list(range(len(samples)))
        random.Random(args.seed + epoch).shuffle(order)
        skip = position["batches"] if position["epoch"] == epoch else 0
        loader = DataLoader(Subset(samples, order[skip * args.batch_size:]), batch_size=args.batch_size,
                            num_workers=args.workers, pin_memory=half)
        optimizer.zero_grad(set_to_none=True)
        for number, batch in enumerate(loader, skip + 1):
            labels = batch.pop("labels").to(device)
            batch = {key: value.to(device, non_blocking=half) for key, value in batch.items()}
            group_size = min(args.accumulate, total_batches - ((number - 1) // args.accumulate) * args.accumulate)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=half):
                if args.task == "image_net":
                    loss = torch.nn.functional.cross_entropy(model(batch["pixel_values"]), labels)
                else:
                    loss = model(**batch, labels=labels).loss
            if not torch.isfinite(loss):
                raise ValueError("некорректная функция потерь")
            scaler.scale(loss / group_size).backward()
            if number % args.accumulate == 0 or number == total_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                position.update(epoch=epoch, batches=number, steps=position["steps"] + 1)
                if position["steps"] % args.checkpoint_every == 0:
                    save_checkpoint(checkpoint, torch, model, optimizer, scaler, position, identity)
                    print(f"эпоха {epoch + 1}/{args.epochs}, шаг {position['steps']}, loss {loss.item():.4f}", flush=True)
        position.update(epoch=epoch + 1, batches=0)
        save_checkpoint(checkpoint, torch, model, optimizer, scaler, position, identity)
    return device


def scores_for(rows, task, model, tokenizer, device, max_length, batch_size):
    import torch
    model.eval()
    scores, examples, labels, weights = [], [], [], []
    if task == "image_net":
        with torch.inference_mode():
            for start in range(0, len(rows), batch_size):
                batch = rows[start:start + batch_size]
                values = model(torch.stack([image_tensor(Path(row["path"]).read_bytes()) for row in batch]).to(device)).float().cpu()
                scores.extend((values[:, 1] - values[:, 0]).tolist())
        return scores, [row["label"] for row in rows], [row["weight"] for row in rows], examples
    for row in rows:
        result = text_logits(model, tokenizer, row["text"], device, max_length, batch_size, spans=task == "spans")
        if not result:
            continue
        if task == "spans":
            values = character_scores(row["text"], result)
            examples.append((row["text"], values, row["spans"]))
            result = [value for _, _, value in result]
        scores.append(max(result))
        labels.append(row["label"])
        weights.append(row["weight"])
    return scores, labels, weights, examples


def metrics_for(scores, labels, weights, cal):
    values = [sigmoid(cal["weight"] * score + cal["bias"]) for score in scores]
    return calculate_metrics(values, labels, weights, cal["threshold"]), values


def evaluate(args, parts, model, tokenizer, device):
    val, vy, vw, val_examples = scores_for(parts["validation"], args.task, model, tokenizer, device, args.max_length, args.batch_size)
    calibration = calibrate(val, vy, vw)
    test, ty, tw, test_examples = scores_for(parts["test"], args.task, model, tokenizer, device, args.max_length, args.batch_size)
    test_metrics, probabilities = metrics_for(test, ty, tw, calibration)
    report = dict(validation=calibration["validation_metrics"], test=test_metrics,
                  counts={split: len(rows) for split, rows in parts.items()}, threshold=calibration["threshold"])
    if args.task != "image_net":
        for field in ("language", "source"):
            report["by_" + field] = {}
            for value in sorted({row.get(field) or "unknown" for row in parts["test"]}):
                indices = [i for i, row in enumerate(parts["test"]) if (row.get(field) or "unknown") == value]
                if len(test) == len(parts["test"]) and {ty[i] for i in indices} == {0, 1}:
                    report["by_" + field][value] = dict(
                        count=len(indices), **calculate_metrics([probabilities[i] for i in indices],
                         [ty[i] for i in indices], [tw[i] for i in indices], calibration["threshold"]))
    if args.task == "spans":
        # калибруем только на символах validation, ограничивая объём таблицы.
        x, y, weights = [], [], []
        rng = random.Random(args.seed)
        for text, scores, spans in val_examples:
            labels = span_labels(len(text), spans)
            positions = [index for index, score in enumerate(scores) if score is not None]
            if len(positions) > 200:
                positions = rng.sample(positions, 200)
            for index in positions:
                x.append(scores[index])
                y.append(labels[index])
                weights.append(1.0)
        span_cal = calibrate(x, y, weights)
        report["localization"] = span_metrics(test_examples, span_cal)
    else:
        span_cal = None
    return calibration, span_cal, report, (ty, probabilities)


def run(args):
    import torch
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise ValueError("cuda недоступна; для сознательного обучения на cpu укажи --allow-cpu")
    parts = load_records(args.dataset, args.email, "image" if args.task == "image_net" else args.task)
    digest = data_identity(parts, args.task)
    root = args.output / args.task
    root.mkdir(parents=True, exist_ok=True)
    if (root / "metadata.json").is_file():
        raise ValueError("в выходной папке уже есть завершённая модель; используй новый --output")
    if (root / "checkpoint-training.pt").is_file() and not args.resume:
        raise ValueError("существует checkpoint; используй --resume или новую папку")
    settings = dict(task=args.task, model=args.model, revision=args.revision, max_length=args.max_length,
                    batch_size=args.batch_size, accumulate=args.accumulate, epochs=args.epochs, lr=args.lr, seed=args.seed)
    identity = dict(dataset=digest, settings=settings)
    model, tokenizer, base_model = load_base(args.task, args.model, args.revision)
    begun = perf_counter()
    device = train(args, parts, model, tokenizer, base_model, root, identity)
    calibration, span_cal, report, chart = evaluate(args, parts, model, tokenizer, device)
    if args.task == "image_net":
        torch.save(model.cpu().state_dict(), root / "model.pt")
    else:
        model.save_pretrained(root, safe_serialization=True)
        tokenizer.save_pretrained(root)
    group_file = root / "train_groups.json"
    save_json(group_file, sorted({row["group"] for row in parts["train"]}))
    metadata = dict(task=args.task, base_model=base_model, dataset_sha256=digest, settings=settings,
                    max_length=args.max_length, calibration=span_cal or calibration, document_calibration=calibration,
                    train_groups_sha256=sha256(group_file.read_bytes()))
    args.reports.mkdir(parents=True, exist_ok=True)
    report.update(task=args.task, dataset_sha256=digest, settings=settings, seconds=round(perf_counter() - begun, 2),
                  model=base_model, meets_quality_target=report["test"]["f1"] >= .7 and (report["test"]["roc_auc"] or 0) >= .7 and report["test"]["fpr"] <= .2)
    save_json(args.reports / f"{args.task}_metrics.json", report)
    from sklearn.metrics import RocCurveDisplay
    import matplotlib.pyplot as plt
    RocCurveDisplay.from_predictions(*chart)
    plt.savefig(args.reports / f"{args.task}_roc.png", dpi=150, bbox_inches="tight")
    plt.close()
    save_json(root / "metadata.json", metadata)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=("multilingual", "spans", "image_net"))
    cli.add_argument("--dataset", nargs="*", type=Path, default=[])
    cli.add_argument("--email", nargs="*", type=Path, default=[])
    cli.add_argument("--model", default=MODEL)
    cli.add_argument("--revision")
    cli.add_argument("--output", type=Path, default=BASE_DIR / "models")
    cli.add_argument("--reports", type=Path, default=BASE_DIR / "training/reports")
    cli.add_argument("--epochs", type=int, default=3)
    cli.add_argument("--batch-size", type=int, default=4)
    cli.add_argument("--max-length", type=int, default=256)
    cli.add_argument("--accumulate", type=int, default=4)
    cli.add_argument("--checkpoint-every", type=int, default=100)
    cli.add_argument("--workers", type=int, default=0)
    cli.add_argument("--lr", type=float, default=2e-5)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--allow-cpu", action="store_true")
    args = cli.parse_args()
    if not (args.dataset or args.email) or min(args.epochs, args.batch_size, args.accumulate, args.checkpoint_every) < 1 or not 32 <= args.max_length <= 512 or args.lr <= 0 or args.workers < 0:
        cli.error("проверь датасеты и параметры")
    run(args)


if __name__ == "__main__":
    main()
