"""сохранение дополнительного профиля для обычного текста и проверка на декодированных MIME-письмах."""
import argparse
import json
from pathlib import Path
import sys
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/p) for p in ("scripts","analysis")]
from build_mail_dataset import make_mail
from data_io import json_rows
from learned_analyze import span_labels
from mail_specialist import predict, load_profile, fingerprint
from model_utils import calculate_metrics, save_json
from parser import EmailParser


def main(root):
    reports=ROOT/"training/reports/rtx3060-stage4"
    metadata=json.loads((root/"spans/metadata.json").read_text("utf8"))
    threshold=metadata["document_calibration"]["threshold"]
    save_json(root/"mail_thresholds.json", dict(thresholds={"en":threshold,"ru":threshold},
              sha256=fingerprint(root), scope="plain RU/EN; English calibration, Russian transfer check",
              calibration_dataset="Humanual-Email research pairs", recommended_for="local research"))
    settings=load_profile(root)
    verified={}
    for dataset, report in (("business","business_business"),("mail","transfer_business")):
        data=ROOT/"datasets/stage4"/dataset
        scores,labels=[],[]
        c=Counter()
        for row in json_rows(data):
            if row["split"]!="test":
                continue
            if dataset=="mail":
                raw=(data/row["file"]).read_bytes()
                spans=[(s["start"],s["end"]) for s in row["generated_spans"]]
                label=row["ai_label"]
            else:
                raw=make_mail("Message",row["text"])
                spans=row["spans"]
                label=row["label"]
            text=EmailParser().parse_from_bytes(raw).text_plain
            result=predict(raw,root,settings)
            if result["status"]!="ok" or result["language"]!=row["language"]:
                raise ValueError("unscored sample")
            scores.append(result["ai_index"])
            labels.append(label)
            c.update(zip(span_labels(len(text),spans),span_labels(len(text),[(r["start"],r["end"]) for r in result["regions"]])))
        test=calculate_metrics(scores,labels,threshold=threshold)
        char_f1=2*c[1,1]/(2*c[1,1]+c[1,0]+c[0,1])
        reference=json.loads((reports/(report+".json")).read_text("utf8"))
        if any(abs(test[key]-reference["test"][key])>1e-4 for key in ("f1","fpr","roc_auc")) or abs(char_f1-reference["localization"]["char_f1"])>1e-6:
            raise ValueError("serialized predictions differ")
        verified[dataset]=dict(n=len(scores),test=test,char_f1=char_f1)
        print(dataset,len(scores),"verified",flush=True)
    save_json(reports/"mime_verification.json",verified)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models",required=True,type=Path)
    main(cli.parse_args().models)
