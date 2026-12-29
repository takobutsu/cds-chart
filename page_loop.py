# -*- coding: utf-8 -*-
"""GitHubの機械の中で、決まった時刻まで待ってからページ(kairi.html)を作る(2026-12-29)。.github/workflows/kairi.yml から呼ばれる。
GitHubの「決まった時刻の実行」は30分〜2時間半遅れ、近い時刻に何本入れても1日に1回しか動かない(12/14〜12/29の記録: 14:07・14:27・14:42と入れて、動いたのは14:44〜16:07に1回だけ。12/29は15:28)。
それでは15時すぎの判断に間に合わないので、昼前に始まるように入れておき、この中で時刻まで待つ。
  早く始まった回              … TIMES の時刻に1回ずつ作って置く。最後の回で「夜だけの買い」の株が決まる(night_page.FIX)
  後から始まった回            … 先に始まった回がまだ待っていれば、何もしないで終わる。待っていなければ、すぐに1回作ってから残りの時刻も作る
  手で動かした回・引け後の回  … 1回だけ作る"""
import datetime as dt
import json
import os
import subprocess
import sys
import time
import urllib.request

H = os.path.dirname(os.path.abspath(__file__))
JST = dt.timezone(dt.timedelta(hours=9))
TIMES = ("14:10", "14:40", "15:04")
LAST = dt.time(15, 20)
FILES = ("kairi.html", "data_cds/topix_codes.csv", "data_cds/night_page.json")


def now():
    return dt.datetime.now(JST)


def say(*a):
    print(f"{now():%H:%M:%S}", *a, flush=True)


def git(*a, check=True):
    r = subprocess.run(("git",) + a, cwd=H, capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(a)}: {r.stderr.strip()[:300]}")
    return r.returncode


def newest():
    """待っている間に置き直されたファイル(計算の直しなど)も使えるように、GitHubの今の中身にそろえる"""
    git("fetch", "-q", "origin", "main")
    git("reset", "-q", "--hard", "origin/main")


def put():
    """作ったファイルをGitHubに置く。ほかの回が先に置いていたら、その上に置き直す"""
    keep = {f: open(os.path.join(H, f), "rb").read() for f in FILES if os.path.exists(os.path.join(H, f))}
    for a in range(5):
        newest()
        for f, b in keep.items():
            with open(os.path.join(H, f), "wb") as g:
                g.write(b)
        git("add", *keep)
        if git("diff", "--cached", "--quiet", check=False) == 0:
            say("前と同じなので置かない")
            return True
        git("commit", "-q", "-m", f"kairi {now():%Y-%m-%d %H:%M}")
        if git("push", "-q", "origin", "HEAD:main", check=False) == 0:
            say("置いた")
            return True
        say("置けなかったので、やり直す")
        time.sleep(3 + 4 * a)
    return False


def build():
    for a in range(3):
        try:
            newest()
            if subprocess.run([sys.executable, "dev30_watch.py"], cwd=H).returncode == 0 and put():
                return True
        except Exception as e:
            say("失敗:", e)
        if a < 2:
            say("1分後にやり直す")
            time.sleep(60)
    return False


def other():
    """先に始まった別の「決まった時刻の回」が、まだ動いているか"""
    try:
        u = f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}/actions/workflows/kairi.yml/runs?event=schedule&status=in_progress&per_page=20"
        q = urllib.request.Request(u, headers={"Authorization": "Bearer " + os.environ["GITHUB_TOKEN"], "Accept": "application/vnd.github+json"})
        R = json.loads(urllib.request.urlopen(q, timeout=30).read())["workflow_runs"]
        return [r["run_number"] for r in R if r["run_number"] < int(os.environ["GITHUB_RUN_NUMBER"])]
    except Exception as e:
        say("ほかの回を調べられなかった:", e)
        return []


def decided(day):
    """今日の「夜だけの買い」の株が、もう記録にあるか"""
    try:
        return any(x["d"] == str(day) for x in json.load(open(os.path.join(H, "data_cds", "night_page.json"), encoding="utf-8"))["days"][-3:])
    except Exception:
        return False


def main():
    import numpy as np
    from dev30_watch import HOLIDAYS
    sys.stdout.reconfigure(encoding="utf-8")
    t = now()
    auto = os.environ.get("GITHUB_EVENT_NAME") == "schedule"
    if auto and not np.is_busday(np.datetime64(t.date()), holidays=HOLIDAYS):
        say("休みの日なので、何もしない")
        return 0
    if not auto or t.time() > LAST:
        return 0 if build() else 1
    o = other()
    if o:
        say(f"先に始まった回({o})が待っているので、何もしない")
        return 0
    todo = [dt.datetime.combine(t.date(), dt.time.fromisoformat(s), JST) for s in TIMES]
    late, todo = [x for x in todo if x <= t], [x for x in todo if x > t]
    ok = True
    if late and (not todo or (todo[0] - t).total_seconds() > 480):   # もう過ぎた時刻の分は、すぐに1回だけ作る。次の時刻まで8分もなければ、次を待つ
        ok = build()
    for x in todo:
        w = (x - now()).total_seconds()
        if w > 0:
            say(f"{x:%H:%M}まで待つ")
            time.sleep(w)
        ok = build()
    while now().time() < dt.time(15, 16) and not decided(t.date()):   # 値が取れなかった時など。15:16まで、1分おきにやり直す
        say("夜だけの買いの株がまだ決まっていないので、1分後にもう一度作る")
        time.sleep(60)
        ok = build()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
