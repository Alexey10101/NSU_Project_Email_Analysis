"""сравнение версий ResNet18 с подбором порога на валидации по допустимой доле ложных срабатываний."""
import argparse
from pathlib import Path
import json
import torch

from train_deep import scores_for, load_records, data_identity, metrics_for
from learned_analyze import load_detector
from model_utils import calibrate, save_json


def run(stage):
    root = Path(__file__).resolve().parents[1]
    reports = root/"training/reports/rtx3060-stage4"
    parts = load_records([root/"datasets/stage4/vision"], [], "image")
    for folder in ("combined", "vision"):
        source = stage / folder
        if folder == "combined" and (stage / "combined-experimental").is_dir():
            source = stage / "combined-experimental"
        model, tokenizer, meta, device = load_detector("image_net", source)
        def scores(split):
            return scores_for(parts[split],"image_net",model,tokenizer,device,256,16)[:3]
        cal = meta["calibration"]
        out = source / "image_net"
        if folder == "vision":
            state = torch.load(out/"checkpoint-training.pt", map_location="meta", mmap=True, weights_only=True)
            assert state["identity"]["dataset"] == data_identity(parts,"image_net") == meta["dataset_sha256"]
            assert state["position"]["epoch"] == 3
            print(state["position"])
            cal = calibrate(*scores("validation"),max_fpr=.10)
            target = stage / "vision-conservative/image_net"
            target.mkdir(parents=True,exist_ok=True)
            for name in ("model.pt","train_groups.json"):
                if not (target/name).exists():
                    (target/name).hardlink_to(out/name)
            save_json(target/"metadata.json",dict(meta,calibration=cal,document_calibration=cal))
            model, tokenizer, meta, device = load_detector("image_net",target.parent)
        test,_ = metrics_for(*scores("test"),cal)
        record = dict(test=test,n=len(parts["test"]),threshold=cal["threshold"])
        if folder=="vision":
            record.update(validation=cal["validation_metrics"], counts={k:len(v) for k,v in parts.items()},
                          reused_test=True, max_validation_fpr=.1)
        save_json(reports/("vision_before.json" if folder=="combined" else "vision_conservative.json"),record)
        print(folder,test)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage",type=Path,required=True)
    run(cli.parse_args().stage)
