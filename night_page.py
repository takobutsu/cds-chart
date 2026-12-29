# -*- coding: utf-8 -*-
"""ページ(kairi.html)の「夜だけの買い」の欄(2026-12-29、ユーザーの希望「通知だけじゃなくてページにも」)。dev30_watch.py の main から呼ばれる。
GitHubの機械だけで選べるように、PCの night_watch.py・night_model.py・nd_ml.py・nd_map.py・night_cost.py の「選ぶ」計算だけを1つにまとめた(同じ値を入れれば同じ株・同じ予想になる。確かめは tools_backup/test_night_page.py)。
計算: 引けまでに分かる52個の数字の、その日の全銘柄の中での順位 → 前の年までで学んだ重み(data_cds/night_W.npz) → 次の夜(引け→翌朝の寄り)の動きの予想。(予想 - 呼値1刻み) ÷ 20日の値動き が大きい順。
決めるのは1日1回、FIX(15:02〜15:20)に動いた最初の回。それより前は「仮」。決めた5つは data_cds/night_page.json に残し(消さない)、PCの15:10の通知(night_watch.py)もこれを読んで同じ株を送る。
重みは年末に PCで学び直す(python night_model.py fit → data_cds/night_W.npz に、次の年の分を写して置き直す)。"""
import datetime as dt
import html as _h
import json
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHT = os.path.join(HERE, "data_cds", "night_W.npz")
REC = os.environ.get("NIGHT_REC") or os.path.join(HERE, "data_cds", "night_page.json")   # NIGHT_REC は試し用
FIXDIV = os.path.join(HERE, "data_cds", "div_fix.json")
FIX = (dt.time(15, 2), dt.time(15, 20))   # この間に動いた最初の回で、その日の株を決める
MINLIQ, MAXP, SHOW, USE = 5e8, 7500, 5, 3   # night_watch.py と同じ
FLAT5, FLAT2 = .015, .01
COL = ("O", "H", "L", "C", "V", "DV")
SRCCOL = ("Open", "High", "Low", "Close", "Volume", "Dividends")
ED = np.array([.02, .1, .2, .3, .4, .5, .6, .7, .8, .9, .98])
NB = 12


# ---------- 計算の部品(nd_map.py・nd_ml.py・night_model.py と同じ) ----------
def rm(x, k, mp=None):
    return pd.DataFrame(x).rolling(k, min_periods=mp or max(3, int(k * .7))).mean().values


def rsd(x, k):
    return pd.DataFrame(x).rolling(k, min_periods=int(k * .7)).std().values


def sh(x, k=1):
    return np.vstack([np.full((k, x.shape[1]), np.nan, "f4"), x[:-k]])


def smean(x, w, S):
    """業種の平均(自分を含む)。業種不明・3銘柄未満は全体の平均"""
    z = np.where(w, x, np.nan)
    al = np.nanmean(z, 1)
    o = np.repeat(al[:, None], x.shape[1], 1)
    for s in range(S.max() + 1):
        q = S == s
        v = z[:, q]
        c = np.isfinite(v).sum(1)
        o[:, q] = np.where(c >= 3, np.nansum(v, 1) / np.maximum(c, 1), al)[:, None]
    return o


def features(A, w, S):
    """引けまでに分かる52個の数字(並びは重みと同じ。変えない)"""
    O, H, L, C, V, n, d, r, Cf, DV = (A[k] for k in ("O", "H", "L", "C", "V", "n", "d", "r", "Cf", "DV"))
    lr = np.log1p(r)
    cs = lambda k: np.expm1(pd.DataFrame(lr).rolling(k, min_periods=int(k * .8)).sum().values)
    mx = lambda k, m: pd.DataFrame(Cf).rolling(k, min_periods=m).max().values
    F = {"今日の昼": d, "昨夜": n, "今日の全体": r, "引けの位置(安値0〜高値1)": np.where(H > L, (C - L) / np.where(H > L, H - L, 1), np.nan),
         "5日の上げ": cs(5), "20日の上げ": cs(20), "60日の上げ": cs(60), "120日の上げ": cs(120), "1年(直近1か月除く)": sh(cs(230), 20),
         "5日線からの離れ": C / rm(Cf, 5) - 1, "25日線からの離れ": C / rm(Cf, 25) - 1, "夜の平均20日": rm(n, 20), "夜の平均60日": rm(n, 60), "夜の平均250日": rm(n, 250),
         "昼の平均20日": rm(d, 20), "昼の平均60日": rm(d, 60), "昼の平均250日": rm(d, 250), "夜-昼の平均60日": rm(n, 60) - rm(d, 60), "夜-昼の平均250日": rm(n, 250) - rm(d, 250),
         "値動きの大きさ20日": rsd(r, 20), "今日の値幅/20日平均": (H / L - 1) / sh(rm(H / L - 1, 20)), "出来高/20日平均": V / sh(rm(V, 20)), "代金": A["liq"],
         "1年の高値から": Cf / mx(250, 120) - 1, "本当の株価": A["RP"], "20日の最大の上げ": pd.DataFrame(r).rolling(20, min_periods=14).max().values}
    J = C.shape[1]
    mk = np.nanmean(np.where(w, r, np.nan), 1)
    x = np.where(np.isfinite(r), np.repeat(mk[:, None], J, 1), np.nan)
    beta = (rm(x * r, 250, 120) - rm(x, 250, 120) * rm(r, 250, 120)) / (rm(x * x, 250, 120) - rm(x, 250, 120) ** 2)
    r5, r20 = cs(5), cs(20)
    F.update({"昨日": sh(r), "おととい": sh(r, 2), "3日": cs(3), "10日": cs(10), "250日": cs(240), "75日線": Cf / rm(Cf, 75) - 1, "200日線": Cf / rm(Cf, 200) - 1,
              "60日安値から": Cf / pd.DataFrame(Cf).rolling(60, min_periods=40).min().values - 1, "60日高値から": Cf / mx(60, 40) - 1, "夜5日": rm(n, 5), "昼5日": rm(d, 5),
              "夜のブレ": rsd(n, 60), "昼のブレ": rsd(d, 60), "夜昼のブレの比": rsd(n, 60) / rsd(d, 60), "ベータ": beta, "業種の今日": smean(r, w, S), "業種との差": r - smean(r, w, S),
              "業種の5日": smean(r5, w, S), "業種との差5日": r5 - smean(r5, w, S), "業種の20日": smean(r20, w, S), "業種との差20日": r20 - smean(r20, w, S),
              "代金の伸び": np.log(A["liq"] / rm(C * V, 250, 120)), "動きやすさ": rm(np.abs(r) / (C * V + 1e6), 60),
              "利回り": pd.DataFrame(DV).rolling(250, min_periods=200).sum().values / Cf, "ゆがみ": pd.DataFrame(r).rolling(60, min_periods=40).skew().values, "夜昼の逆向き": rm(np.sign(n) * np.sign(d), 60)})
    return F, mk


def quant(x, w):
    """その日の中の順位(0..250)、無ければ255"""
    z = np.where(w & np.isfinite(x), x, np.nan)
    rk = pd.DataFrame(z).rank(axis=1, method="average").values
    v = (rk - .5) / np.maximum(np.isfinite(z).sum(1)[:, None], 1)
    return np.where(np.isfinite(v), np.round(np.nan_to_num(v) * 250), 255).astype("u1")


def state(mk):
    """相場の状態(その日の全体の平均の動き)"""
    mk = np.nan_to_num(mk)
    vv = np.array([mk[max(0, i - 20):i + 1].std() for i in range(len(mk))])
    return np.stack([mk <= -.007, mk >= .007, vv >= .012], 1).astype("f4")


def design(Q, st):
    """順位 → 12の区切り・相場の状態との掛け合わせ・2つずつの掛け合わせ"""
    n, k = Q.shape
    q = Q.astype("f4") / 250
    ok = Q != 255
    s = np.where(ok, q - .5, 0).astype("f4")
    b = np.searchsorted(ED, q, side="right")
    Z = np.zeros((n, k * NB), "f4")
    r = np.arange(n)
    for a in range(k):
        m = ok[:, a]
        Z[r[m], a * NB + b[m, a]] = 1
    pr = np.array([(a, b) for a in range(k) for b in range(a + 1, k)])
    return np.concatenate([Z] + [s * st[:, [j]] for j in range(st.shape[1])] + [(s[:, pr[:, 0]] * s[:, pr[:, 1]]) * 4], 1)


def ticks(p, size):
    """呼値/株価。size: 2=Core30・Large70、1=Mid400(どちらも細かい刻み)、0=ほか"""
    x = np.nan_to_num(p, nan=1000.).astype("f8")
    nt = np.select([x <= 3000, x <= 5000, x <= 30000, x <= 50000, x <= 300000, x <= 500000], [1, 5, 10, 50, 100, 500], 1000.)
    ft = np.select([x <= 1000, x <= 3000, x <= 10000, x <= 30000, x <= 100000, x <= 300000], [.1, .5, 1, 5, 10, 50], 100.)
    return np.where(size > 0, ft, nt) / x


def flat(Hh, L, C):
    """最後の日に、値段が張り付いている株(TOB・MBOなど)"""
    g = lambda k: (Hh[-k:].max(0) - L[-k:].min(0)) / C[-1]
    return (g(5) <= FLAT5) | (g(2) <= FLAT2)


# ---------- 表を作って選ぶ(night_watch.py の clean・panel・choose と同じ) ----------
def table(full, today=None):
    """{'7203.T': 日足の表} → 日付x銘柄の表。出来高0・値の欠け・動いていない足を除く。today の行は途中の値なので出来高を見ない"""
    X = {k: {} for k in COL}
    for t, x in full.items():
        x = x.copy()
        i = pd.DatetimeIndex(x.index)
        x.index = (i.tz_localize(None) if i.tz is not None else i).normalize()
        x = x[~x.index.duplicated(keep="last")]
        for k, n in zip(COL, SRCCOL):
            X[k][t[:-2]] = x[n].astype("f8") if n in x else pd.Series(0.0, x.index)
    F = {k: pd.DataFrame(v).sort_index() for k, v in X.items()}
    O, Hh, L, C, V = (F[k] for k in COL[:5])
    ok = O.notna() & Hh.notna() & L.notna() & C.notna() & (O > 0) & (C > 0)
    vol = (V > 0) & ~((O == Hh) & (Hh == L) & (L == C) & (V < 1000))
    if today is not None:
        vol.loc[vol.index == pd.Timestamp(today)] = True
    ok &= vol
    dv = F["DV"].fillna(0.0)
    for i, j in zip(*np.nonzero(((dv > 0) & ~ok).values)):   # 値が無い日の配当は、次に値が付いた日へ
        k = np.nonzero(ok.values[i:, j])[0]
        if len(k):
            dv.iat[i + k[0], j] += dv.iat[i, j]
            dv.iat[i, j] = 0.0
    F = {k: F[k].where(ok) for k in COL[:5]}
    F["DV"] = dv.where(ok, 0.0)
    keep = F["C"].notna().sum(axis=1) > 200
    return {k: v[keep] for k, v in F.items()}


def weights(y):
    z = np.load(WEIGHT)
    k = max((int(q) for q in z.files if q.isdigit() and int(q) <= y), default=min(int(q) for q in z.files if q.isdigit()))
    return z[str(k)], [str(s) for s in z["names"]]


def choose(F, day, live, sector, size, n=SHOW, stop_width=None):
    """day の引けで買う候補の上から n 行と、比べた銘柄の数"""
    X = {k: v[v.index <= pd.Timestamp(day)].tail(420) for k, v in F.items()}
    D = X["C"].index
    if D[-1] != pd.Timestamp(day):
        raise ValueError(f"{day} の値が無い(一番新しい日 {D[-1].date()})")
    K = np.array(X["C"].columns, dtype=str)
    A = {k: X[k].values.astype("f4") for k in COL}
    A["DV"] = np.nan_to_num(A["DV"])
    if live:   # 今日の出来高は途中の値なので、前日までの20日の平均で埋める
        v = pd.DataFrame(A["V"][-21:-1])
        A["V"][-1] = np.where(np.isfinite(A["C"][-1]), v.mean().where(v.notna().sum() >= 10).values, np.nan)
    O, C, V = A["O"], A["C"], A["V"]
    Cf = pd.DataFrame(C).ffill(limit=5).values
    pc = sh(Cf)
    nn, d, r = (O + A["DV"]) / pc - 1, C / O - 1, (C + A["DV"]) / pc - 1
    bad = (np.abs(nn) > .35) | (np.abs(d) > .45)
    nn[bad] = d[bad] = r[bad] = np.nan
    A.update(RP=C.copy(), Cf=Cf, n=nn, d=d, r=r, liq=rm(C * V, 20, 15))
    w = (A["liq"] >= 1e8) & (A["RP"] >= 100) & np.isfinite(C)
    nm = sorted({v for v in sector.values() if v and v != "-"})
    S = np.array([nm.index(sector[k]) if sector.get(k) in nm else -1 for k in K])
    G, mk = features(A, w, S)
    W, names = weights(D[-1].year)
    if list(G) != names:
        raise ValueError("数字の並びが重みと違う")
    J = np.nonzero(w[-1])[0]
    Q = np.stack([quant(x[-1:], w[-1:])[0, J] for x in G.values()], 1)
    p = design(Q, np.repeat(state(mk)[-1:], len(J), 0)) @ W
    c, hh, lo = A["C"][-1], A["H"][-1], A["L"][-1]
    tick = np.maximum(ticks(c, np.array([size.get(k, 0) for k in K])), 2e-4)
    v20 = np.clip(np.nan_to_num(rsd(r[-40:], 20)[-1], nan=.03), .01, .3)
    up = np.array([bool(np.isfinite(b)) and a >= b + stop_width(float(b)) - 1.5e-3 * b for a, b in zip(c, pc[-1])])   # ストップ高のまま
    q = pd.DataFrame({"j": J, "pred": p})
    q["net"] = q.pred - tick[J]
    q["s"] = np.where(q.net > 0, q.net / v20[J], q.net)
    q = q[(A["liq"][-1, J] >= MINLIQ) & (c[J] <= MAXP) & ~up[J] & ~flat(A["H"], A["L"], A["C"])[J] & np.isfinite(q.net.values)].sort_values("s", ascending=False).head(n)
    j = q.j.values
    ibs = np.where(hh > lo, (c - lo) / np.where(hh > lo, hh - lo, 1), .5)
    m = lambda x, k: rm(x[-k - 5:], k)[-1]
    P = pd.DataFrame({"c": K[j], "px": c[j].astype("f8").round(1), "pred": q.pred.values * 1e4, "tick": (tick[j] * 1e4).round(2), "v20": v20[j] * 100,
                      "ibs": ibs[j].astype("f8"), "n0": nn[-1, j] * 100.0, "r0": r[-1, j] * 100.0, "n60": m(nn, 60)[j] * 100, "d20": m(d, 20)[j] * 100})
    return P, len(J)


# ---------- 記録と成績 ----------
def load():
    try:
        return json.load(open(REC, encoding="utf-8"))["days"]
    except Exception as e:
        print("夜だけの買いの記録を読めない:", type(e).__name__)
        return []


def save(days):
    os.makedirs(os.path.dirname(REC), exist_ok=True)
    s = "[\n" + ",\n".join(json.dumps(x, ensure_ascii=False) for x in days[-400:]) + "\n]"
    open(REC + ".tmp", "w", encoding="utf-8").write('{"days": ' + s + "}\n")
    os.replace(REC + ".tmp", REC)


def interest(d, holidays):
    """SBIの数え方: 受け渡し日(2営業日後)で両端入れ。dの引けで買い、次の営業日の寄りで売る。年2.8%"""
    s = np.busday_offset(np.datetime64(d), [2, 3], roll="forward", holidays=holidays)
    return ((s[1] - s[0]).astype(int) + 1) * .028 / 365


def results(days, F, holidays):
    """決めた株の、引け値・次の朝の寄り値・損益(%、配当と金利と呼値1刻みの後)を埋める。後から株式分割があっても、割合なので変わらない"""
    D, ch = F["C"].index, False
    for x in days:
        t = D.searchsorted(pd.Timestamp(x["d"]))
        if t >= len(D) or D[t] != pd.Timestamp(x["d"]):
            continue
        for r in x["rows"]:
            if r.get("net") is not None or r["c"] not in F["C"]:
                continue
            c = F["C"][r["c"]].iloc[t]
            o = F["O"][r["c"]].iloc[t + 1:t + 11].dropna()
            if np.isfinite(c) and len(o):
                dv = F["DV"][r["c"]].loc[D[t] + pd.Timedelta(days=1):o.index[0]].sum()
                g = (o.iloc[0] + .84685 * dv) / c - 1 - interest(x["d"], holidays)
                r.update(close=round(float(c), 1), open=round(float(o.iloc[0]), 1), net=round(float((g - r["tick"] / 1e4) * 100), 3))
                ch = True
    return ch


def stat(v, days):
    v = np.asarray(v, float)
    if not len(v):
        return "まだ0件"
    w, l = v[v > 0], v[v <= 0]
    lose = len(l) and l.sum() < 0
    return (f"{days}晩{len(v)}件・勝率{len(w) / len(v) * 100:.0f}%・1件平均{v.mean():+.2f}%・PF" + (f"{w.sum() / -l.sum():.2f}" if lose else "負けなし")
            + "・ペイオフ" + (f"{w.mean() / -l.mean():.2f}" if lose and len(w) else "-"))


# ---------- 注意書き ----------
def exdiv(F, code, d1, holidays):
    """d1(次の営業日)が月末の権利落ち日で、去年の同じころにも配当があった株なら (配当(円), "去年")。会社の今の予想を書いた表(div_fix.json)があればそちら。無ければ (0, "")"""
    try:
        fix = json.load(open(FIXDIV, encoding="utf-8")).get(str(d1.date()), {})
        if code in fix:
            return float(fix[code]), "今年の予想"
    except Exception:
        pass
    last = np.busday_offset(np.datetime64((d1 + pd.offsets.MonthEnd(0)).date()), 0, roll="backward", holidays=holidays)
    if np.busday_offset(last, -1, holidays=holidays) != np.datetime64(d1.date()):
        return 0.0, ""
    x, a = F["DV"][code], d1 - pd.DateOffset(years=1)
    x = x[(x.index >= a - pd.Timedelta(days=12)) & (x.index <= a + pd.Timedelta(days=12))]
    return (float(np.nan_to_num(x.max())), "去年") if len(x) else (0.0, "")


def notes(V, F, code, d1):
    e, src = exdiv(F, code, d1, V.HOLIDAYS)
    if e <= 0:
        return ""
    s = f"次の朝は配当落ちの見込み({src}{e:,g}円"
    if src == "去年":
        x = [d for d, t in V.NEWS.get(code, []) if re.search("配当予想.*修正|無配|減配|増配|復配", t) and "数値データ" not in t]
        s += f"。{int(x[0][5:7])}/{int(x[0][8:10])}に配当の予想が変わっている" if x else ""
    return s + ")。その分、朝は安く寄る。配当の約85%は後で受け取る"


def asof(codes, now):
    """今見えている値の時刻(5分足の一番新しい足の終わり)。取れなければ、遅れ15分とみなす"""
    try:
        import yfinance as yf
        x = yf.download([c + ".T" for c in codes] + ["1306.T"], period="1d", interval="5m", auto_adjust=False, group_by="ticker", progress=False)
        return min(pd.Timestamp(x.index[-1]).tz_convert("Asia/Tokyo").tz_localize(None) + pd.Timedelta("5min"), pd.Timestamp(now.replace(tzinfo=None))).strftime("%H:%M")
    except Exception as e:
        print("値の時刻は分からなかった:", type(e).__name__)
        return (now - dt.timedelta(minutes=15)).strftime("%H:%M")


# ---------- ページの欄 ----------
def md(d):
    d = pd.Timestamp(d)
    return f"{d.month}/{d.day}({'月火水木金土日'[d.weekday()]})"


def pick(V, F, today, now, names, sector, size):
    """今の値で選ぶ。TOB・MBOの発表がある株は外して、次の順位の株に替える"""
    a, b = F["C"].notna().sum(axis=1).values[-1], F["C"].notna().sum(axis=1).values[-2]
    if a < b * .8:
        raise ValueError(f"今日の値がある銘柄が少ない({a}/{b})ので、選ばない")
    P, k = choose(F, today, True, sector, size, SHOW + 5, V.stop_width)
    nw = V.tob_news(list(P.c))
    d1 = pd.Timestamp(V.bday(today, 1))
    bad = [c for c in P.c if nw.get(c) not in ("", None)]
    q = P[~P.c.isin(bad)].head(SHOW)
    out = [f"{names.get(c, c)}({c}) {nw[c]}" for c in P.c[:q.index.max()] if c in bad] if len(q) else []   # 外したことで順位が替わった株だけ書く
    P = q
    rows = [dict(c=r.c, n=names.get(r.c, r.c), px=r.px, tick=r.tick, pred=round(float(r.pred), 1), ibs=round(float(r.ibs), 2), r0=round(float(r.r0), 2), n0=round(float(r.n0), 2), n60=round(float(r.n60), 3), d20=round(float(r.d20), 3),
                 note="。".join(s for s in (notes(V, F, r.c, d1), "" if nw.get(r.c) == "" else "TOB・MBOの発表がないかは、調べられなかった") if s)) for r in P.itertuples()]
    return dict(d=str(today), at=now.strftime("%H:%M"), asof=asof([r["c"] for r in rows], now), n=k, rows=rows, out=out)


def section(V, full, names, sector, size, live, now, latest):
    """V=dev30_watch。戻り: 欄のHTML, 株数やボタンのJS(dev30_watch.py の ACTION_JS の後に置く)"""
    F = table(full, latest if live else None)
    days = load()
    ch = results(days, F, V.HOLIDAYS)
    rec = next((x for x in days if x["d"] == str(latest)), None)
    late = False
    if live and rec is None:
        x = pick(V, F, latest, now, names, sector, size)
        if FIX[0] <= now.time() <= FIX[1]:
            days.append(x)
            rec, ch = x, True
        else:
            late = now.time() > FIX[1]
    if ch:
        save(days)
    cur = rec or (x if live else None)
    nx = V.bday(latest, 1)   # 次の営業日
    mode = "buy" if live and rec else "temp" if live else "sell" if rec else "none"
    C = F["C"].iloc[-1]
    rows = [dict(r, px=round(float(C.get(r["c"], r["px"])), 1) if np.isfinite(C.get(r["c"], np.nan)) else r["px"]) for r in cur["rows"]] if cur else []
    if mode == "buy":
        head = (f"<b>今日の引けで買う株が決まった</b>({cur['at']}に、{cur['asof']}の値で選んだ。15:10の通知と同じ)<br>"
                f"① 今日の<b>15:25まで</b>に<b>「引成」</b>で信用買い(持ち越すので「日計り」は使わない)<br>② 夕方以降に、<b>{md(nx)}の「寄成」</b>で返済売りを入れておく")
    elif mode == "temp":
        head = (f"<span class='warn'><b>今日は更新が遅れて、決めるのに間に合わなかった。15:10の通知の株を使う</b></span>(下は{cur['asof']}の値での順番)" if late else
                f"<span class='warn'><b>まだ仮の順番</b></span>({cur['asof']}の値)。<b>15:07ごろに決まる</b>ので、その後にもう一度開く。値段が動くと、3つのうち1つか2つは入れ替わる")
    elif mode == "sell":
        head = f"<b>{md(latest)}の引けで買った株 → {md(nx)}の朝9時前に「寄成」で売る</b>(下の値段は{md(latest)}の終値)"
    else:
        head = f"次に買うのは<b>{md(nx)}の引け</b>。14:13ごろに仮の順番、<b>15:07ごろに決まった株</b>がここに出る(15:10の通知と同じ株)"
    done = [x for x in days if any(r.get("net") is not None for r in x["rows"][:USE])]
    net = [r["net"] for x in done for r in x["rows"][:USE] if r.get("net") is not None]
    tr = "".join(f"<tr><td>{md(x['d'])}</td><td style='text-align:left'>" + "<br>".join(f"{_h.escape(r['n'])} {r['close']:,g}→{r['open']:,g}円 <b class='{'up' if r['net'] > 0 else 'dv'}'>{r['net']:+.2f}%</b>" for r in x["rows"][:USE] if r.get("net") is not None)
                 + f"</td><td>{np.mean([r['net'] for r in x['rows'][:USE] if r.get('net') is not None]):+.2f}%</td></tr>" for x in done[-10:][::-1])
    ex = f"<p class='sub'>TOB・MBOの発表があるので外した株: {_h.escape('・'.join(cur['out']))}</p>" if cur and cur.get("out") else ""
    nt = dict(mode=mode, d=str(latest), rows=[{k: r.get(k) for k in ("c", "n", "px", "ibs", "r0", "n0", "n60", "d20", "note")} for r in rows], use=USE)
    page = f"""
<h2 id="yoru" style="margin-top:22px">夜だけの買い(引けで買い → 次の朝に売る)</h2>
<div class="rule">{head}<br><span id="ntfree"></span></div>
<div id="night"></div>{ex}
<h3 style="font-size:14px;margin:12px 0 4px">これまでの記録(毎日の上から{USE}つ)</h3>
<p class="sub">{stat(net, len(done))}。引け値で買い、次の朝の寄り値で売った計算(金利と、値段の1刻み分の不利を引いた後・税引き前)。12/28から記録。</p>
{"<table><tr><th>買った日</th><th style='text-align:left'>引け→次の朝</th><th>平均</th></tr>" + tr + "</table>" if tr else ""}
{RULE.replace('{SLOTS}', str(V.SLOTS))}
"""
    return page, "\n<script>\nconst NT = " + json.dumps(nt, ensure_ascii=False) + ";" + JS + "</script>\n"


RULE = f"""<details style="margin-top:8px"><summary style="font-size:14px"><b>選び方と、これまでの検証</b>(押すと開く)</summary>
<div class="rule" style="margin-top:6px">
<b>考え方</b>: 日本株は、夜(引け→次の朝の寄り)に上がりやすく、昼(寄り→引け)はほぼ平ら。その夜だけを持つ。<br>
<b>選び方</b>: 毎日、TOPIXの株(20日平均の売買代金1億円以上、約1,350銘柄)を、引けまでに分かる52個の数字の順位で比べ、過去のデータで学んだ点数で「次の夜の上がりやすさ」を予想する。予想から値段の1刻み分を引き、ふだんの値動きの大きさで割って、大きい順に{USE}つ(残り{SHOW - USE}つは予備)。<br>
<b>選ばれやすい株</b>: ①今日は安値の近くで終わりそう ②昨夜も上がり、ここ60日の夜の平均が高い ③昼は売られがち ④25日線・75日線より下 ⑤同じ業種が今日は強い ⑥ふだんの値動きが小さい。1つだけでは効かず、52個を合わせた点数で決まる。<br>
<b>除く株</b>: 代金5億円未満・100株が75万円を超える・ストップ高・値段がほとんど動かない・TOBやMBOの発表がある。<br>
<b>枠</b>: 押し目買い・乖離-30%と同じ{'{'}SLOTS{'}'}枠の中で、<b>空いている枠だけ</b>に入れる。乖離-30%の合図がある日は、そちらが先。もう持っている株は飛ばす。
</div>
<p class="sub">検証(上から{USE}つ、金利と1刻み分の不利を引いた後・税引き前): 2009〜2015年 勝率50%・1件平均+0.15%・<b>PF1.38・ペイオフ1.36</b> / 2016〜2022年 50%・+0.12%・<b>1.29・1.27</b> / 2023年〜 52%・+0.13%・<b>1.37・1.27</b>。18年とも、1年の合計はプラス。
ただし2008年は約2割の負け。一番悪い夜は3つの平均で-9.3%(2020年3月)、1件では-13.5%。<br>
300万円(7枠・1枠17.5%)で、押し目買いと乖離-30%の空いた枠に足すと: 2016〜2022年 747万円→1,596万円、2023年〜 2,383万円→3,883万円。途中の一番大きい落ち込みはほぼ同じ(-42→-41%、-30→-29%)。<br>
<b>注意</b>: 1件のもうけは小さい(50万円で平均600円ほど)。もう1刻み不利な値段で約定すると、もうけは約3分の2に減る。選んだ時の値段と引け値はずれる(引け値で選び直すと、3つのうち1つか2つは入れ替わる)。記録は始めたばかりなので、はじめは少ない金額で。過去の検証で、投資助言ではありません。</p>
</details>"""

JS = r"""
function night(){
  const sy = slotYen(), cr = hold.filter(q=>!q.g && !gone(q)).length, free = Math.max(SLOTS-cr, 0);
  const d30 = LIVE ? C.filter(c=>c.m===2 && c.hit && !(c.stuck && NHIT<=SOLO)).length : 0;
  const can = Math.max(0, Math.min(NT.use, free-d30)), sell = NT.mode==="sell";
  $("#ntfree").innerHTML = sell||NT.mode==="none" ? "" : `空き枠は${free}${d30?`、乖離-30%の合図が${d30}銘柄で先`:""} → <b>夜だけの買いは、上から${can}つまで</b>(最大${NT.use}つ)。今日もう買った株があれば、先に下の「持っている銘柄」に入れる(空き枠の数が変わる)。`;
  let b = 0, h = "";
  NT.rows.forEach((r,i)=>{
    const have = hold.some(q=>q.code===r.c && !gone(q));
    let n = sy>0 ? Math.round(sy/(r.px*100)) : 0;
    if (sy>0 && n===0 && r.px*100<=sy*1.5) n = 1;
    const big = sy>0 && n===0, ok = !have && !big && b<can;
    if (ok && !sell) b++;
    const tag = sell ? (i<NT.use ? "<span class='tag hitt'>朝に売る(買っていれば)</span>" : "<span class='tag'>予備</span>")
      : have ? "<span class='tag'>持っているので飛ばす</span>" : big ? "<span class='tag warn'>1枠の1.5倍を超えるので飛ばす</span>"
      : ok ? `<span class='tag ${NT.mode==="buy"?"hitt":""}'>${NT.mode==="buy"?"買う":"仮"}</span>` : "<span class='tag'>予備</span>";
    const p = v => (v>=0?"+":"")+v.toFixed(2)+"%";
    h += `<div class='card'${!sell&&!ok||sell&&i>=NT.use?" style='opacity:.6'":""}><div><b>${i+1}. ${r.n}</b> <span class='cd'>${r.c}</span> ${tag}</div>`+
      `<div>${sell?"終値":"今の値"} ${r.px.toLocaleString()}円`+(n>0 ? ` ・ 1枠なら<b>${(n*100).toLocaleString()}株</b>(約${yen(n*r.px/100)}万円)` : ` ・ 100株 約${yen(r.px/100)}万円`)+`</div>`+
      `<div class='sub'>選んだ時: 今日${p(r.r0)}(今日の値幅の下から${Math.round(r.ibs*100)}%) ・ 昨夜${p(r.n0)} ・ 夜の平均${p(r.n60)}(60日) ・ 昼の平均${p(r.d20)}(20日)</div>`+
      (r.note ? `<div class='warn'>※${r.note}</div>` : "")+
      (NT.mode==="buy"||sell ? (have ? "" : `<button style='font-size:12px;margin-top:4px' onclick='nadd(${i},${n*100})'>買った(持っている銘柄に入れる)</button>`) : "")+`</div>`;
  });
  $("#night").innerHTML = h;
}
function nadd(i, sh){ const r = NT.rows[i]; hold.push({code:r.c, m:"3", date:NT.d, price:String(r.px), sh:sh?String(sh):"", g:0}); sv("kairi_hold", hold); render(); }
const render0 = render;
render = function(){ render0(); night(); };
night();
"""
