"""Local match sentiment reports. No account names or post text in the output."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
from html import escape
import json
from pathlib import Path
import re

from sentiment import LABELS, normalize, train

TEAMS = ("Argentina Australia Belgium Brazil Cameroon Canada Croatia Denmark Ecuador England France "
         "Germany Ghana Iran Japan Mexico Morocco Netherlands Poland Portugal Qatar Senegal Serbia "
         "Spain Switzerland Tunisia Uruguay Wales").split()
ALIASES = {name:[name] for name in TEAMS}
ALIASES.update({"South Korea":["south korea","korea republic"], "Costa Rica":["costa rica"],
                "Saudi Arabia":["saudi arabia"], "USA":["usa","usmnt","united states"],
                "England":["england","three lions"], "Argentina":["argentina","albiceleste"],
                "France":["france","les bleus"], "Brazil":["brazil","brasil"]})


def tag(text, aliases):
    return {k for k,names in aliases.items()
            if any(re.search(r"(?<!\w)"+re.escape(name.casefold())+r"(?!\w)",text) for name in names)}


def records(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        if path.suffix.lower()==".csv":
            yield from csv.DictReader(stream)
        else:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def swings(rows, minutes, minimum):
    """Compare adjacent, adequately populated windows for the same single team."""
    step = timedelta(minutes=minutes)
    previous = {}
    changes = []
    for row in sorted(rows, key=lambda r: r["utc"]):
        key = row["team"]
        if key in ("Unassigned", "Multiple teams"):
            continue
        prior = previous.get(key)
        previous[key] = row
        if not prior or min(row["n"], prior["n"]) < minimum:
            continue
        if datetime.fromisoformat(row["utc"]) - datetime.fromisoformat(prior["utc"]) != step:
            continue
        def net(r):
            return (r["positive"] - r["negative"]) / r["n"]
        changes.append(dict(team=key, start=prior["utc"], end=row["utc"],
                            prior_n=prior["n"], current_n=row["n"],
                            change=round(net(row)-net(prior), 4)))
    return sorted(changes, key=lambda r: (-abs(r["change"]), r["end"], r["team"]))


def aggregate(entries, model, minutes=10, aliases=ALIASES, minimum=5):
    if not isinstance(minimum, int) or minimum < 1:
        raise ValueError("The minimum number of comments must be positive")
    if not isinstance(aliases, dict) or not aliases or any(
        not isinstance(k,str) or not k.strip() or k in ("Unassigned","Multiple teams")
        or not isinstance(names,list) or not names
        or any(not isinstance(n,str) or not n.strip() for n in names)
        for k,names in aliases.items()
    ):
        raise ValueError("Map each distinct team name to a nonempty list of aliases")
    if minutes < 1 or minutes>1440:
        raise ValueError("Choose a window from 1 to 1440 minutes")
    seen=set()
    groups=defaultdict(Counter)
    audit=Counter()
    items=[]
    for row in entries:
        audit["received"]+=1
        dt=datetime.fromisoformat(row["created_at"].replace("Z","+00:00"))
        if dt.utcoffset() is None:
            raise ValueError("Use an ISO timestamp with UTC offset")
        text=normalize(row["text"])
        if text and not text.startswith("rt "):
            items.append((dt.astimezone(timezone.utc),text))
        else:
            audit["empty_or_repost"]+=1
    batch=[]
    for dt,text in sorted(items):
        if text in seen:
            audit["duplicate"]+=1
            continue
        seen.add(text)
        teams=tag(text,aliases)
        entity=next(iter(teams)) if len(teams)==1 else ("Multiple teams" if teams else "Unassigned")
        seconds=minutes*60
        window=datetime.fromtimestamp(int(dt.timestamp())//seconds*seconds,timezone.utc)
        batch.append((window.isoformat(),entity,text))
    if batch:
        for (window,entity,_),label in zip(batch,model.predict([x[2] for x in batch]),strict=True):
            groups[(window,entity)][LABELS[label]]+=1
    audit["scored"]=len(batch)
    rows=[]
    for (window,team),counts in sorted(groups.items()):
        total=sum(counts.values())
        rows.append(dict(utc=window,team=team,n=total,**{k:counts[k] for k in LABELS},
                         net=round((counts["positive"]-counts["negative"])/total,3)))
    return {"minutes":minutes,"audit":dict(audit),"windows":rows,
            "minimum":minimum,"swings":swings(rows,minutes,minimum)}


def render(report):
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Matchday | Sentiment by team</title><style>
body{background:#102d29;color:#f6f8eb;max-width:980px;margin:3rem auto;padding:0 1rem;font:16px/1.55 system-ui}
h1{letter-spacing:-.04em;font-size:clamp(30px,6vw,52px);margin:0}main{overflow:auto}
table{width:100%;border-collapse:collapse;text-align:left;white-space:nowrap}
th,td{padding:14px 10px;border-bottom:1px solid #33524e}
.bar{display:flex;min-width:140px;background:#b9cac9;height:13px;border-radius:4px;overflow:hidden}
.negative{background:#ff956d}.positive{background:#49d699}.negativeText{color:#ff956d}.positiveText{color:#49d699}
</style><h1>Matchday sentiment</h1>"""
    html+=f'<p>{report["audit"]["scored"]} unique comments · {report["minutes"]}-minute UTC windows</p>'
    html+='<p><span class="negativeText">Negative</span> / Neutral / <span class="positiveText">Positive</span> · Net is positive share minus negative share. Team names indicate mentions only.</p>'
    html+=f'<h2>Largest adjacent changes</h2><p>Single-team mentions · at least {report["minimum"]} posts in each window · change in net sentiment</p>'
    if not report["swings"]:
        html+='<p>No consecutive windows meet this volume threshold.</p>'
    for item in report["swings"][:5]:
        direction = "positiveText" if item["change"] >= 0 else "negativeText"
        html+=(f'<p><b>{escape(item["team"])}</b> · {item["start"][:16]} → {item["end"][:16]} UTC '
               f'· {item["prior_n"]} → {item["current_n"]} posts · '
               f'<strong class="{direction}">{item["change"]:+.3f}</strong></p>')
    html+='<h2>All windows</h2>'
    html+='<main><table><tr><th>UTC start</th><th>Team</th><th>Posts</th><th>Distribution</th><th>− / = / +</th><th>Net</th></tr>'
    for r in report["windows"]:
        html+=f'<tr><td>{escape(r["utc"][:16])}</td><td>{escape(r["team"])}</td><td>{r["n"]}</td><td><div class="bar">'
        for k in LABELS:
            html+=f'<div class="{k}" style="width:{100*r[k]/r["n"]:.3f}%"></div>'
        html+='</div></td><td>'+' / '.join(str(r[k]) for k in LABELS)+f'</td><td>{r["net"]:+.2f}</td></tr>'
    return html+'</table></main><p>English general sentiment model. Small groups and sarcasm can be misleading. The report omits post text and user names.</p></html>'


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("--minutes",type=int,default=10)
    parser.add_argument("--minimum",type=int,default=5,help="Minimum posts per window for the change ranking")
    parser.add_argument("--out",type=Path,default=Path(".cache/report"))
    parser.add_argument("--aliases",type=Path)
    args=parser.parse_args()
    aliases=json.loads(args.aliases.read_text(encoding="utf8")) if args.aliases else ALIASES
    report=aggregate(records(args.input),train()[0],args.minutes,aliases,args.minimum)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    (args.out/"report.html").write_text(render(report),encoding="utf8")
    print(report["audit"])
