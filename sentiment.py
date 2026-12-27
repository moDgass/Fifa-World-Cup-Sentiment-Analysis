"""A reproducible text-only baseline on TweetEval. Training files stay in .cache."""
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
LABELS = ["negative","neutral","positive"]


def normalize(text):
    return " ".join(re.sub(r"https?://\S+|@\w+", " ", text.casefold()).split())


def source(name, manifest):
    target = ROOT/".cache"/name
    expected = manifest["files"][name]
    if not target.exists():
        target.parent.mkdir(exist_ok=True)
        url = f"https://raw.githubusercontent.com/cardiffnlp/tweeteval/{manifest['revision']}/datasets/sentiment/{name}"
        with urlopen(url,timeout=60) as req:
            blob = req.read()
        if hashlib.sha256(blob).hexdigest()!=expected:
            raise ValueError("Unexpected download")
        target.write_bytes(blob)
    blob=target.read_bytes()
    if hashlib.sha256(blob).hexdigest()!=expected:
        raise ValueError("Invalid cached data")
    return blob.decode("utf8").splitlines()


def unique(texts, labels, seen):
    pairs = []
    for text,label in zip(texts,labels,strict=True):
        key=normalize(text)
        if not key or key in seen:
            continue
        seen.add(key)
        pairs.append((key,int(label)))
    return [p[0] for p in pairs],np.array([p[1] for p in pairs])


def split(name, seen):
    manifest=json.loads((ROOT/"sources.json").read_text())
    return unique(source(name+"_text.txt",manifest),source(name+"_labels.txt",manifest),seen)


def train():
    seen=set()
    x,y=split("train",seen)
    valid,truth=split("val",seen)
    vec=TfidfVectorizer(ngram_range=(1,2),min_df=3,sublinear_tf=True,
                        token_pattern=r"(?u)\b\w+\b|[^\w\s]",max_features=80000)
    train_x=vec.fit_transform(x)
    val_x=vec.transform(valid)
    trials={}
    for c in [.1,.5,1.]:
        clf=LinearSVC(C=c,class_weight="balanced",random_state=7,max_iter=4000)
        clf.fit(train_x,y)
        f=recall_score(truth,clf.predict(val_x),average="macro")
        trials[c]=round(float(f),5)
        if c==max(trials,key=trials.get):
            best=clf
    return make_pipeline(vec,best),seen,dict(training=len(y),validation=len(truth),
            validation_recall=trials,selected_C=best.C,majority=int(np.bincount(y).argmax()))


def metrics(y,pred):
    return dict(accuracy=round(accuracy_score(y,pred),4),
                macro_recall=round(recall_score(y,pred,average="macro"),4),
                macro_f1=round(f1_score(y,pred,average="macro"),4),
                confusion=confusion_matrix(y,pred,labels=[0,1,2]).tolist())


if __name__=="__main__":
    model,seen,report=train()
    x,y=split("test",seen)
    report.update(test=len(y),labels=LABELS,linear=metrics(y,model.predict(x)),
                  baseline=metrics(y,np.full_like(y,report["majority"])))
    (ROOT/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)
