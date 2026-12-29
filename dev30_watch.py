"""25日線乖離-30%の引け前チェック(2026-12-12、ユーザーの希望)。
dev25_maxd.py で一番だった形(乖離-30%を引けで買い、終値が25日線以上→翌朝売り、19営業日で打ち切り。2026-12-23に20日から変更)を実際に使うための一覧。

やること:
 1. JPXのTOPIX構成銘柄一覧(topixweight_j.csv)を取る(取れなければ前回の控え data_cds/topix_codes.csv)。
 2. Yahoo Financeから約3か月の日足を取る。場中なら今日の行は途中の値(約20分遅れ)。
 3. 銘柄ごとに、-30%ライン = その値段で引けたら、ちょうど乖離-30%になる値段 を出す。
      前の24日の終値の合計をS24とすると、 -30%ライン = 0.7 x S24 / (25 - 0.7)
    (今日の値段で25日線も動くので、それを入れた値段。dev25_touch.pyの場中買いと同じ式)
 4. 代金(20日平均)1億円以上の銘柄で(2026-12-18から株価100円未満も。押し目買いは100円以上のまま)、乖離-30%以下の全部と、-30%に近い順に10銘柄を出す。
 出力: 環境変数 KAIRI_HTML(なければ kairi_watch.html)
休場日・場が開く前に動かした場合は、最後の終値で計算し、「次の営業日の-30%ライン」として出す。
"""
import datetime as dt
import html
import io
import json
import os
import sys
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
HTML = os.path.join(HERE, os.environ.get("KAIRI_HTML", "kairi_watch.html"))
CODES = os.path.join(HERE, "data_cds", "topix_codes.csv")
JPX = "https://www.jpx.co.jp/automation/markets/indices/topix/files/topixweight_j.csv"
X = 0.30
SOLO = 4   # 2026-12-25 ユーザーの判断: -30%以下がこの数以下の日(その株だけの急落)は、ストップ安に張り付いて引けそうな銘柄を見送る(dev30_stop_kind.py)
S1_T = 0.25
N225 = set("""1332 1605 1721 1801 1802 1803 1808 1812 1925 1928 1963 2002 2269 2282 2413 2432 2501 2502 2503 2768 2801 2802 285A 2871 2914 3086 3092 3099 3289 3382 3401 3402 3405 3407 3436 3659 3697 3861 4004 4005 4021 4042 4043 4061 4062 4063 4151 4183 4188 4208 4307 4324 4385 4452 4502 4503 4506 4507 4519 4523 4543 4568 4578 4661 4689 4704 4751 4755 4901 4911 5016 5019 5020 5101 5108 5201 5214 5233 5301 5332 5333 5401 5406 5411 5631 5706 5711 5713 5714 5801 5802 5803 5831 6098 6103 6113 6146 6178 6273 6301 6302 6305 6326 6361 6367 6471 6472 6473 6479 6501 6503 6504 6506 6525 6526 6532 6645 6701 6702 6723 6724 6752 6753 6758 6762 6770 6841 6857 6861 6902 6920 6954 6963 6971 6976 6981 6988 7011 7012 7013 7186 7201 7202 7203 7211 7261 7267 7269 7270 7272 7453 7532 7731 7733 7735 7741 7751 7752 7832 7911 7912 7951 7974 8001 8002 8015 8031 8035 8053 8058 8233 8252 8253 8267 8304 8306 8308 8309 8316 8331 8354 8411 8591 8601 8604 8630 8697 8725 8750 8766 8795 8801 8802 8804 8830 9001 9005 9007 9008 9009 9020 9021 9022 9064 9101 9104 9107 9147 9201 9202 9432 9433 9434 9501 9502 9503 9531 9532 9602 9697 9735 9766 9843 9983 9984""".split())   # 日経225(2026-11-19時点、入れ替えのたびに直す)
T225 = " <span class='tag n225'>225</span>"
S1_GAP = 0.04   # 押し目買いの利確: 合図の翌朝の寄りが前日の終値より4%以上安ければ、寄りで売らずその日の引けで売る(s1_tp_gap.py、2026-12-23 ユーザーの判断。35件だけの仮のルール)
S1_TP, S1_SL = 0.30, 0.16   # 押し目買いの利確+30%・損切り-16%(終値で判断→翌朝の寄り。n225_s1_grid.py、2026-12-24 ユーザーの判断。前は+21%)
S1_HOLD = 60     # 押し目買い: 最長60営業日(2026-12-24、前は40)
S1_NEW = "2026-12-25"   # 押し目買いは日経225の銘柄だけ・新しい売り方(2026-12-24)。この日より前に買った分は、前の売り方(+21%・40営業日)で表示する
S1_UPMAX = 2.0  # 押し目買い: 合図までの120営業日の上げが+200%以上なら買わない(s1_filter_grid.py、2026-12-12)
TOB_RNG = 0.015  # 5営業日の(高値-安値)/今の値 がこれ以下=TOB・MBOで値段が張り付いているとみなして買わない(tob_filter_check.py、2026-12-13、6727ワコム)
TOB_RNG2 = 0.01  # 押し目買いだけ: 直近2営業日の値幅がこれ以下でも張り付きとみなす(発表直後用。tob2_check.py、2026-12-15、9632スバル興業)
JST = dt.timezone(dt.timedelta(hours=9))
# 東証の休場日(土日以外)。40営業日目などの日付の目安に使う(2026-12-12追加)。毎年足す。
HOLIDAYS = ["2026-12-31", "2027-01-01", "2027-01-11", "2027-02-11", "2027-02-23", "2027-03-22", "2027-04-29",
            "2027-05-03", "2027-05-04", "2027-05-05", "2027-07-19", "2027-08-11", "2027-09-20", "2027-09-23",
            "2027-10-11", "2027-11-03", "2027-11-23", "2027-12-31"]
GSLOTS = 2   # 2026-12-24: 信用の7枠が埋まった日だけ、担保のTOPIXを売って現物で持つ8・9枠目(s1_dev30_combo.py COMBO_GEN=2)
SLOT_PCT, SLOTS = 20, 7   # 1枠=保証金の20%、2つの手法で共有7枠(s1_dev30_combo.py)
# ペアトレード(Bと同じ形、9:30入り)。候補は pair_weekly.py の結果(12/11時点)。入れ替えるときはここを直す。
PAIRS = [("6981", "6976", "B 本命", "9/8〜12/11: 37件・勝率81%・平均+94bps・PF4.48(B2(利確あり))。ただし3年(10:00入り)では+11bpsと弱い。"),
         ("4062", "6981", "候補", "先週3件・+512bps / その前4週 平均+97bps(13件) / 9/8〜 平均+51bps(35件)"),
         ("4062", "6890", "候補", "先週2件・+426bps / その前4週 平均+54bps(13件) / 9/8〜 平均+84bps(34件)"),
         ("285A", "6920", "候補", "先週5件・+359bps / その前4週 平均+104bps(13件) / 9/8〜 平均+43bps(39件)"),
         ("6857", "6941", "候補", "先週2件・+382bps / その前4週 平均+83bps(16件) / 9/8〜 平均+27bps(33件)"),
         ("6871", "6890", "候補", "先週3件・+369bps / その前4週 平均+71bps(12件) / 9/8〜 平均+17bps(26件)")]
PAIRS_ASOF = "12/11"
try:   # 毎週土曜にGitHubで pair_pick.py が選び直した結果があれば、そちらを使う(2026-12-13)
    _pj = json.load(open(os.path.join(HERE, "data_cds", "pairs.json"), encoding="utf-8"))
    PAIRS, PAIRS_ASOF = [tuple(p) for p in _pj["pairs"]], _pj["asof"] + "(毎週土曜に自動で選び直し)"
except Exception:
    pass
# 固定(2026-12-25 ユーザーの希望): 毎週の選び直しに関係なく、本命の次にいつも出す。notify.py の FIXED と同じ組にする。数字は pair_ibiden2.py(手で直す)
FIXED = [("4062", "6981", "固定", "10/1〜12/25: 35件・勝率66%・平均+88bps・PF2.82・ペイオフ1.47。8〜9月は12件・平均-9bps。3年(10:00入り)は平均-5bps・PF0.93・ペイオフ1.01。"),
         ("4062", "6752", "固定", "10/1〜12/25: 39件・勝率72%・平均+96bps・PF3.38・ペイオフ1.33。8〜9月は12件・平均+75bps。3年(10:00入り)は平均-14bps・PF0.84・ペイオフ0.89。")]
_fx = {frozenset(p[:2]) for p in FIXED}
PAIRS = PAIRS[:1] + FIXED + [p for p in PAIRS[1:] if frozenset(p[:2]) not in _fx]
# 別枠: 12/19に直近の成績で選んだ6組のうち5組(イビデン-村田は12/25に上の固定へ。pair_detail6.py、手で固定。毎週の選び直しとは別。追試は pair_forward.py、2026-12-20 ユーザーの希望)
# ★の組(2026-12-20 ユーザーの希望): 3つの選び方(連動が強まった+値動きが大きい / GitHubの選び方 / 12/19の追加の選び方)を全部満たした組。順番は問わない。手で直す
STAR = {frozenset(p.split("-")) for p in ["6976-6999", "7717-7729", "4062-6752", "6622-6976"]}
STAR_NOTE = "★ = 12/20時点で3つの選び方を全部満たした組(①最近のほうが2銘柄の連動が強く、直近5日の値動きも大きい ②毎週の選び方 ③12/19の追加の選び方)。どれも結果を見て作った条件の重ね合わせで、追試前。"
# 説明の数字は12/14〜12/18の週を「先週」として計算した(six_stat、pair_forward.pyと同じ計算)。自動では更新しない。
PAIRS2 = [("5713", "5857", "12/19の組", "先週1件・勝率100%・+146bps / その前4週 平均+24bps(10件) / 9/8〜先週の前まで 平均+78bps(19件)。3年(10:00入り)は+2bps。"),
          ("6146", "6407", "12/19の組", "先週1件・勝率0%・-20bps / その前4週 平均+38bps(13件) / 9/8〜先週の前まで 平均+65bps(35件)。3年は-4bps。"),
          ("6779", "6981", "12/19の組", "先週1件・勝率100%・+52bps / その前4週 平均-57bps(8件) / 9/8〜先週の前まで 平均+56bps(32件)。3年は-9bps。"),
          ("6976", "6999", "12/19の組", "先週2件・勝率100%・+336bps / その前4週 平均+30bps(9件) / 9/8〜先週の前まで 平均+85bps(38件)。3年のデータなし。"),
          ("7717", "7729", "12/19の組", "先週4件・勝率50%・+316bps / その前4週 平均+35bps(9件) / 9/8〜先週の前まで 平均+56bps(21件)。3年のデータなし。")]


NEWS = {}         # tob_newsで読んだ適時開示 {コード: [(日時, 題名)] 新しい順}
TOB_DAYS = 180   # この日数以内の適時開示の題名を見る


def is_tob(titles):
    """その会社自身の開示の題名[(日付, 題名)](新しい順)から、自社がTOB・MBOの対象になっている発表の日付を返す。なければ ""。"""
    for d, t in titles:
        t = t.upper().replace("Ｍ", "M").replace("Ｂ", "B").replace("Ｏ", "O").replace("Ｔ", "T").replace(" ", "").replace("　", "")
        about = "公開買付" in t or "MBO" in t or "TOB" in t
        if about and any(w in t for w in ("不成立", "撤回", "中止")):
            return ""
        if about and ("意見表明" in t or "応募" in t and "推奨" in t or "MBOの実施" in t
                      or "当社株式に対する公開買付" in t or "当社株券等に対する公開買付" in t):
            return d
    return ""


def tob_news(codes):
    """適時開示(TDnetの情報を配っている無料の窓口)で、候補の会社のTOB・MBOの発表を探す(2026-12-15)。{コード: 日付 / "" / None(読めなかった)}"""
    out, ng = {}, 0
    lim = (dt.datetime.now(JST) - dt.timedelta(days=TOB_DAYS)).strftime("%Y-%m-%d")
    for c in codes:
        out[c] = None
        if ng >= 3:   # 3回続けてつながらなければ、ページが遅れないように打ち切る
            continue
        try:
            q = urllib.request.Request(f"https://webapi.yanoshin.jp/webapi/tdnet/list/{c}.json?limit=60", headers={"User-Agent": "Mozilla/5.0 (compatible; generic-client)"})
            j = json.loads(urllib.request.urlopen(q, timeout=15).read().decode("utf-8"))
            its = [i.get("Tdnet") or i.get("TDnet") or i for i in j["items"]]   # 2026-12-27: 中身がじかに並ぶ形で返る会社もある(イオンなど)
            its = [(i["pubdate"], i["title"]) for i in its if str(i.get("company_code", ""))[:4] == c]
            if its:   # 1件も無いのは読めていないとみなす
                NEWS[c] = sorted((x for x in its if x[0][:10] >= lim), reverse=True)
                out[c] = is_tob([(d[:10], s) for d, s in NEWS[c]])
            ng = 0
        except Exception as e:
            ng += 1
            print("TOB確認できず", c, type(e).__name__)
        time.sleep(0.5)
    return out


def why_up(code, name, frames, sectors):
    """急騰の理由の推測(2026-12-15、ユーザーの希望。間違っていてもよい)。直近15営業日で大きく上げた日(+5%以上、2日まで)に、
    会社の発表があったか・同じ業種も上がっていたかを見る。うわさは自動で読めない(Xの自動収集は規約で禁止)ので、検索のボタンを付ける。"""
    x = frames[code + ".T"]
    c, v = x["Close"], x["Volume"].fillna(0)
    r = c.pct_change()
    big = r.iloc[-15:].sort_values(ascending=False)
    days = sorted(d for d in big.index[:2] if big[d] >= 0.05) or [big.index[0]]
    sec = sectors.get(code, "")
    peers = [k for k, s in sectors.items() if s == sec and k != code and k + ".T" in frames] if sec else []
    news = NEWS.get(code)
    lines, found, sector, used = [], False, False, set()
    for d in days:
        i = x.index.get_loc(d)
        vm = v.iloc[max(0, i - 20):i].mean()
        pr = [frames[k + ".T"]["Close"].pct_change().get(d, np.nan) for k in peers]
        pr = [p for p in pr if np.isfinite(p)]
        pm = float(np.median(pr)) if len(pr) >= 3 else None
        s = f"<b>{d:%m/%d} {r[d]*100:+.1f}%</b>"
        if vm > 0:
            s += f"(出来高はふだんの{v.iloc[i]/vm:.1f}倍)"
        if pm is not None:
            s += f" 同じ業種({sec})の真ん中は{pm*100:+.1f}%"
            sector |= pm >= 0.02 and pm >= r[d] * 0.3
        a, b = f"{x.index[i-1]:%Y-%m-%d} 15:00", f"{d:%Y-%m-%d} 15:29"   # 前の日の引け前後〜その日の引けまでの発表
        for nd, nt in [q for q in news or [] if a <= q[0][:16] <= b and not q[1].isascii()][:2]:
            s += f"<br>　発表 {nd[5:16].replace('-', '/')} 「{html.escape(nt[:60])}」"
            found = True
            used.add((nd, nt))
        lines.append(s)
    since = f"{x.index[-25]:%Y-%m-%d}"
    rest = [q for q in news or [] if q[0][:10] >= since and q not in used and not q[1].isascii()][:2]
    for nd, nt in rest:
        lines.append(f"最近の発表 {nd[5:10].replace('-', '/')} 「{html.escape(nt[:60])}」")
    if found:
        g = "会社の発表がきっかけかもしれない"
    elif sector:
        g = "業種全体が上がった流れかもしれない"
    elif news is None:
        g = "会社の発表は読めなかった。業種の上げでは説明できない"
    else:
        g = "その日の会社の発表は見つからず、業種の上げでも説明できない。ニュース・うわさ・大口の買いかもしれない"
    q = urllib.parse.quote
    s0 = f"{days[0] - pd.Timedelta(days=1):%Y-%m-%d}"
    ask = (f"X(旧Twitter)の投稿を調べて、{name}(証券コード{code})の株価が{'と'.join(f'{d.month}/{d.day}' for d in days)}に急騰した理由を教えて。"
           "多かった意見を多い順に3つ、うわさと確かな情報を分けて、短く。")
    links = [("Xで検索", "https://x.com/search?f=live&q=" + q(f"({name} OR {code}) since:{s0}")),
             ("Grokに聞く(Xのまとめ)", "https://grok.com/?q=" + q(ask)),
             ("Yahoo!リアルタイム(X)", "https://search.yahoo.co.jp/realtime/search?p=" + q(name)),
             ("株探ニュース", f"https://kabutan.jp/stock/news?code={code}"),
             ("Yahoo!掲示板", f"https://finance.yahoo.co.jp/quote/{code}.T/forum")]
    memo = ""
    try:   # Claudeが掲示板・Xを読んで書いた要約(data_cds/why_memo.json)。14日より古いものは出さない
        m = json.load(open(os.path.join(HERE, "data_cds", "why_memo.json"), encoding="utf-8")).get(code)
        if m and (dt.datetime.now(JST).date() - dt.date.fromisoformat(m["date"])).days <= 14:
            memo = f"<b>掲示板・Xで多かった話({m['date'][5:].replace('-', '/')}に調べた・うわさを含む)</b><br>" + "<br>".join("・" + html.escape(i) for i in m["items"]) + "<br>"
    except Exception:
        pass
    return (memo + f"<b>急騰の理由(自動の推測・間違いもある)</b><br>{g}<br>" + "<br>".join(lines) + "<br>"
            + "".join(f"<a class='lk' target='_blank' rel='noopener' href='{u}'>{a}</a>" for a, u in links))


def bday(d, n):
    """dからn営業日後の日付(目安)。"""
    return np.busday_offset(np.datetime64(d), n, roll="forward", holidays=HOLIDAYS).astype(object)


# 「今日やること」と「持っている銘柄」の欄。保証金・持っている銘柄はスマホの中(localStorage)だけに保存し、公開ページには載せない。
ACTION_JS = r"""
<script>
const C = __CANDS__, H = __HOLD__, DATES = __DATES__, LIVE = __LIVE__, BDAY = "__BDAY__", PCT0 = __PCT__, SLOTS = __SLOTS__, GS = __GSLOTS__, PR = __PAIRS__;
const TPX = __TPX__, SLX = __SLX__, GAP = __GAP__, S1H = __S1H__, S1NEW = "__S1NEW__", NHIT = __NHIT__, SOLO = __SOLO__, MADE = "__MADE__", NEXTS = __NEXTS__;
// 利確の翌朝の寄指の値段 = 前日の終値の-4%より上の、一番安い呼値
function gapPx(p, up=1){ const v = p*(1-GAP), t = v<3000?1:v<5000?5:v<30000?10:v<50000?50:v<300000?100:v<500000?500:1000; return (Math.floor(v/t+1e-9)+up)*t; }   // up=0: 寄りで決済しない一番高い値段
const $ = s => document.querySelector(s);
const yen = v => Math.round(v).toLocaleString();
function ld(k, d){ try{ const v = JSON.parse(localStorage.getItem(k)); return v===null?d:v; }catch(e){ return d; } }
function sv(k, v){ try{ localStorage.setItem(k, JSON.stringify(v)); }catch(e){} }
let hold = ld("kairi_hold", []);
const gone = q => q.m==="3" && DATES.some(x => x > q.date);   // 夜だけの買いで、売る日(次の営業日の朝)を過ぎた分。枠に数えない
// 2026-12-17: 別の端末へ写す。持っている銘柄・保証金をリンクの#の後ろに入れる(#の後ろはGitHubへ送られない。リンクを他人に送らない)
(function(){ const m = location.hash.match(/^#h=([\w-]+)/); if(!m) return;
  try{ let b = m[1].replace(/-/g,"+").replace(/_/g,"/"); while(b.length%4) b += "=";
    const o = JSON.parse(decodeURIComponent(escape(atob(b))));
    if(confirm(`リンクの持っている銘柄(${o.h.length}銘柄)で、この端末の内容を置き換えますか？`)){ hold = o.h; sv("kairi_hold", hold); if(o.mg) sv("kairi_mg", o.mg); if(o.pc) sv("kairi_pc", o.pc); }
  }catch(e){ alert("リンクを読めませんでした"); }
  history.replaceState(null, "", location.pathname + location.search); })();
function shareHold(){
  const b = btoa(unescape(encodeURIComponent(JSON.stringify({h:hold, mg:$("#mg").value, pc:$("#pc").value})))).replace(/\+/g,"-").replace(/\//g,"_").replace(/=+$/,"");
  const url = location.href.split("#")[0] + "#h=" + b;
  if(navigator.share) navigator.share({title:"持っている銘柄", url}).catch(()=>{});
  else if(navigator.clipboard) navigator.clipboard.writeText(url).then(()=>alert("リンクをコピーしました。自分あてに送って、もう一方の端末で開いてください。"), ()=>prompt("このリンクを写す", url));
  else prompt("このリンクを写す", url);
}
function slotYen(){ const m = parseFloat($("#mg").value)||0, p = parseFloat($("#pc").value)||PCT0; return m*10000*p/100; }
function md(s){ return s.slice(5).replace("-","/"); }
function render(){
  sv("kairi_mg", $("#mg").value); sv("kairi_pc", $("#pc").value);
  const sy = slotYen(), gn = hold.filter(q=>q.g).length, cr = hold.filter(q=>!q.g && !gone(q)).length, free = Math.max(SLOTS - cr, 0), gf = Math.max(GS - gn - Math.max(cr - SLOTS, 0), 0);
  $("#slotinfo").innerHTML = sy>0 ? `1枠 = <b>${(Math.round(sy/1000)/10).toLocaleString()}万円</b>(保証金の${$("#pc").value||PCT0}%)`
                                   : "上に保証金(万円)を入れると、株数と金額が出ます。";
  $("#slotinfo").innerHTML += `<br>信用 ${cr}/${SLOTS}枠・現物 ${gn}/${GS}枠 → <b>今日新しく買えるのは、あと${free+gf}銘柄まで</b>(信用${free}・現物${gf})`+
    (cr > SLOTS ? `<br><span class="sell">信用が${cr}銘柄 → 1枠分のTOPIXを売って、${cr-SLOTS}銘柄を現引する</span>`
     : free===0 && gf>0 ? `<br><span class="warn"><b>信用${SLOTS}枠が埋まっている。次に買えた銘柄は、TOPIXを売って現引する(下の「8・9枠目」)</b></span>` : "");
  let h = "";
  if (!C.length) h = "<p class='none'>今は買いの候補なし</p>";
  C.forEach((c,i)=>{
    // 株数 = 1枠に一番近い100株単位(切り上げもある)。100株が1枠の1.5倍を超える銘柄は見送り(s1_dev30_combo.py lot、2026-12-13)
    const px = c.m===1 ? c.line : c.price;   // 押し目買いは指値の値段で計算
    let n100 = sy>0 ? Math.round(sy/(px*100)) : 0;
    if (sy>0 && n100===0 && px*100 <= sy*1.5) n100 = 1;
    const sh = n100*100;
    const amt = sh*px;
    const size = sy<=0 ? "" : (sh>0 ? `<b>${sh.toLocaleString()}株</b>(約${yen(amt/10000)}万円${amt>sy*1.05?"・1枠より少し多い":""})` : `<span class='warn'>100株で約${yen(px*100/10000)}万円。1枠の1.5倍を超えるので見送り(次の候補へ)</span>`);
    const mark = c.m===1 ? (c.hit ? "<span class='tag hitt'>今日タッチ済み</span>" : `<span class='tag'>指値まで${(c.gap*100).toFixed(1)}%</span>`)
                         : (c.hit ? (c.stuck && NHIT<=SOLO ? "<span class='tag warn'>張り付き中</span>" : "<span class='tag hitt'>条件を満たしている</span>") : `<span class='tag'>あと${(c.gap*100).toFixed(1)}%</span>`);
    // 2026-12-25: その株だけの急落(-30%以下がSOLO銘柄以下の日)は、ストップ安に張り付いて引けそうなら見送る。ストップ安が-30%ラインより上なら関係ない
    const L = `ストップ安(${yen(c.lim)}円)`;
    const st = c.m!==2 || c.lim>c.line ? "" : !LIVE ? `ただし<b>${L}に張り付いて引けそうなら買わない</b>(-30%以下が${SOLO}銘柄以下の日。使い方の6)。<br>`
      : NHIT>SOLO ? `今日は-30%以下が${NHIT}銘柄(相場全体の急落)なので、${L}に張り付いていても買う。<br>`
      : c.stuck ? `<span class='sell'>今、${L}に張り付き。15:00〜15:20もこのままなら、今日は買わない</span><br>`
      : `ただし<b>${L}に張り付いて引けそうなら、今日は買わない</b>(使い方の6)。<br>`;
    let rule;
    if (c.m===2) rule = `<b>${BDAY}</b>の15:00〜15:20に <b>${yen(c.line)}円以下</b>なら引成で買う ${size}<br>`+st+
      `買ったら: 毎日の終値が<b>25日線(今は約${yen(c.ma)}円・毎日少し動く)以上</b>になったら翌朝の寄りで売る。`+
      `<b>${md(c.cut)}</b>の引けまでに戻らなければ翌朝の寄りで売る(19営業日)。`;
    else rule = (c.hit ? `今日すでに <b>${yen(c.line)}円</b>以下にタッチ。指値を入れていれば買えている(寄りが下なら寄り値) ${size}<br>`
                       : `${LIVE?"今日("+BDAY+")中":"<b>"+BDAY+"</b>の朝(9時前)"}に <b>${yen(c.line)}円で指値買い</b>(当日中)を入れておく。寄りがそれより下なら寄り値で買える ${size}<br>`)+
      `買えたら(指値で買えた場合): 終値が<b>${yen(c.line*TPX)}円以上</b>(+${Math.round((TPX-1)*100)}%)で翌朝の寄りで利確(寄りが前日の終値より${Math.round(GAP*100)}%以上安ければ、寄りで売らずその日の引けで売る)。`+
      `終値が<b>${yen(c.line*SLX)}円以下</b>(-${Math.round((1-SLX)*100)}%)で翌朝の寄りで損切り。どちらもなければ<b>${md(c.cut)}</b>の翌朝の寄りで売る(${S1H}営業日)。`+
      `<br><span class='sub'>利確・損切りの値段は、実際の買値 x${TPX} / x${SLX} で決まる。下の「持っている銘柄」に入れると自動で出る。</span>`;
    h += `<div class='card'><div><b>${i+1}. ${c.name}</b> <span class='cd'>${c.code}</span> ${c.n225?"<span class='tag n225'>日経225</span> ":""}`+
         `<span class='tag m${c.m}'>${c.m===2?"乖離-30%":"押し目買い"}</span> ${c.m===2&&c.dev<=-0.30?(c.d?"<span class='tag dd'>◎D 場中の下げ</span> ":"<span class='tag'>窓の下げ</span> "):""}${mark}</div>`+
         `<div class='sub'>今の値 ${yen(c.price)}円${c.m===2?` ・ 乖離${(c.dev*100).toFixed(1)}%`:` ・ 前日の乖離${c.dv>=0?"+":""}${(c.dv*100).toFixed(1)}% ・ 10日の最大乖離+${(c.md*100).toFixed(0)}% ・ 半年の上げ${c.up>=0?"+":""}${(c.up*100).toFixed(0)}%`}</div><div>${rule}</div>${c.why?`<div class='why'>${c.why}</div>`:""}</div>`;
  });
  $("#cands").innerHTML = h;
  let t = "";
  hold.forEach((q,i)=>{
    // 2026-12-29: 買った後に株式分割があれば、買値を分割後に直して計算する
    const d = H[q.code], sp = ((d&&d[5])||[]).filter(s => s[0] > q.date), buy = sp.reduce((a,s) => a/s[1], parseFloat(q.price));
    const n = DATES.filter(x => x > q.date).length;
    let msg = "", act = "", late = "";
    if (!d) { msg = "データなし(コードを確認)"; }
    else {
      const p = d[1];
      const now = LIVE ? "今の値" : "最後の終値";
      if (q.m==="1") {
        const old = q.date < S1NEW, mx = old ? 40 : S1H, tp = buy*(old ? 1.21 : TPX), sl = buy*SLX;
        msg = `利確 <b>${yen(tp)}円以上</b> / 損切り <b>${yen(sl)}円以下</b>(終値で判断)・${n}営業日目(${mx}で売る)${old?"<br><span class='sub'>12/24までに買った分なので、買った時の売り方(+21%・40営業日)</span>":""}`;
        if (p >= tp) act = "利確";
        else if (p <= sl) act = "損切り";
        else if (n >= mx) act = mx+"営業日";
        // 場中: 昨日の終値で利確の合図が出ていた銘柄(今朝の寄りで売る日)
        if (LIVE && n >= 2 && d[3] >= tp) late = d[4]>0 && d[4] <= d[3]*(1-GAP)
          ? `昨日の終値で利確の合図。今朝の寄り${yen(d[4])}円は${Math.round(GAP*100)}%以上安いので、<b>今日の引けで売る(11:30を過ぎてから引成)</b>。明日には持ち越さない`
          : `昨日の終値で利確の合図 → <b>今朝の寄りで売る日</b>。まだ持っていれば、すぐ売る`;
        msg += `<br>${now} ${yen(p)}円(${((p/buy-1)*100).toFixed(1)}%)`;
      } else if (q.m==="3") {
        msg = (gone(q) ? "<span class='sell'>売る日を過ぎている</span>(売れていれば「消す」。枠には数えない)" : "<b>次の営業日の朝9時前に「寄成」で売る</b>(夕方以降に注文を入れておける)")+`<br>${now} ${yen(p)}円(${((p/buy-1)*100).toFixed(1)}%)`;
      } else {
        msg = `25日線 <b>${yen(d[2])}円以上</b>で引けたら売る・${n}営業日目(19で売る)`;
        if (p >= d[2]) act = "25日線に戻った";
        else if (n >= 19) act = "19営業日";
        msg += `<br>${now} ${yen(p)}円(${((p/buy-1)*100).toFixed(1)}%)`;
      }
      if (late) msg += `<br><span class='sell'>${late}</span>`;
      else if (act==="利確" && !LIVE) msg += `<br><span class='sell'>「利確」→ 次の営業日に売る</span>`+
        `<br>寄りが <b>${yen(gapPx(d[1]))}円以上</b> → 寄りで決済`+
        `<br>寄りが <b>${yen(gapPx(d[1],0))}円以下</b>(前日の終値${yen(d[1])}円より${Math.round(GAP*100)}%以上安い) → <b>寄りでは決済しない。その日の引けで決済</b>`+
        `<br><b>注文</b> ①朝9時前に<b>寄指(寄り付きだけの指値)の売り ${yen(gapPx(d[1]))}円</b>を入れる。これ以上で寄れば、寄り値で売れて終わり。`+
        `<br>②売れずに残ったら、<b>11:30を過ぎてから引成の売り</b>を入れて、その日の引けで必ず売る(朝に入れると、11:30の前場の引けで売れてしまう)。明日には持ち越さない。`;
      else if (act==="利確") msg += `<br><span class='sell'>このまま引ければ「利確」→ 明日売る</span><br>今の値で引けた場合: 明日の寄りが <b>${yen(gapPx(d[1]))}円以上</b>なら寄りで決済、<b>${yen(gapPx(d[1],0))}円以下</b>なら寄りでは決済せず、明日の引けで決済(金額は今日の終値で決まる)`;
      else if (act) msg += LIVE ? `<br><span class='sell'>このまま引ければ「${act}」→ 明日の寄りで売る</span>`
                           : `<br><span class='sell'>「${act}」→ 次の営業日の寄りで成行で売る</span>`;
      else if (q.m!=="3") msg += `<br><span class='keep'>${LIVE?"今のところ持ち続ける":"持ち続ける"}</span>`;
    }
    if (sp.length) msg += `<br><span class="sub">${sp.map(s => md(s[0])+"に株式分割(1株→"+s[1]+"株)").join("・")}。買値を ${yen(parseFloat(q.price))}円→${yen(buy)}円に直して計算(株数は${sp.reduce((a,s)=>a*s[1],1)}倍になっている)</span>`;
    t += `<tr><td><b>${d?d[0]:""}</b><br><span class='cd'>${q.code}・${q.m==="1"?"押し目買い":q.m==="3"?"夜だけ":"乖離-30%"}・${q.g?"<b>現物</b>":"信用"}</span><br><span class='cd'>${md(q.date)} ${yen(buy)}円 ${q.sh||""}株</span></td>`+
         `<td style='text-align:left'>${msg}</td><td><button onclick='del(${i})'>消す</button><br><button style='font-size:11px;margin-top:6px' onclick='gen(${i})'>${q.g?"信用にする":"現物にする"}</button></td></tr>`;
  });
  $("#hold").innerHTML = hold.length ? `<table>${t}</table>` : "<p class='none'>まだ入っていません。買ったら下で追加してください。</p>";
}
function add(){
  const q = {code:$("#hc").value.trim().toUpperCase(), m:$("#hm").value, date:$("#hd").value, price:$("#hp").value, sh:$("#hs").value, g:$("#hg").value==="1"?1:0};
  if(!q.code||!q.date||!q.price){ alert("コード・買った日・買値を入れてください"); return; }
  hold.push(q); sv("kairi_hold", hold); render();
}
function gen(i){ hold[i].g = hold[i].g ? 0 : 1; sv("kairi_hold", hold); render(); }
function del(i){ if(confirm("消しますか？")){ hold.splice(i,1); sv("kairi_hold", hold); render(); } }
// ---- ペアトレード ----
const pct = v => (v>=0?"+":"")+(v*100).toFixed(2)+"%";
function pairs(){
  sv("kairi_leg", $("#leg").value);
  const leg = (parseFloat($("#leg").value)||0)*10000;
  let h = "", h2 = "";
  PR.forEach((p,i)=>{
    const sh = (pr)=> leg>0 ? Math.max(100, Math.round(leg/(pr*100))*100).toLocaleString()+"株" : "";
    let now = "";
    if (p.ca!==null){
      const ra = p.ca/p.pa-1, rb = p.cb/p.pb-1, z = ra-rb;
      const st = Math.abs(z)>=0.015 ? "<span class='warn'>±1.5%以上に開いている</span>" : (Math.abs(z)<=0.01?"<span class='keep'>±1.0%以内(持っていれば利確の範囲)</span>":"");
      now = `<div class='sub'>今(約20分遅れ): ${p.na} ${yen(p.ca)}円(${pct(ra)}) ・ ${p.nb} ${yen(p.cb)}円(${pct(rb)}) ・ <b>乖離 ${pct(z)}</b> ${st}</div>`;
    }
    const c = `<div class='card'><div>${p.star?"<b style='color:#e0a800'>★</b> ":""}<b>${p.na}</b> <span class='cd'>${p.a}</span> と <b>${p.nb}</b> <span class='cd'>${p.b}</span> `+
         `<span class='tag ${/^(B|固定)/.test(p.tag)?"m2":""}'>${p.tag}</span></div>`+
         `<div class='sub'>${LIVE?"昨日の終値(今日":"最後の終値(次の営業日"}の基準): ${p.na} ${yen(p.pa)}円 ・ ${p.nb} ${yen(p.pb)}円${leg>0?` ・ 1脚の株数の目安 ${p.na} ${sh(p.pa)} / ${p.nb} ${sh(p.pb)}`:""}</div>`+
         `<div>乖離 = ${p.na}の前日比 − ${p.nb}の前日比<br>`+
         `・<b>+1.5%以上</b>(${p.na}のほうが上) → <b>${p.na}を売り・${p.nb}を買い</b><br>`+
         `・<b>−1.5%以下</b>(${p.nb}のほうが上) → <b>${p.na}を買い・${p.nb}を売り</b><br>`+
         `・入った後、乖離が<b>±1.0%以内</b>に縮んだら両方決済(利確)。縮まなければ大引けで両方決済</div>${now}`+
         `<div class='sub'>${p.stat}</div></div>`;
    if (p.tag.startsWith("12/19")) h2 += c; else h += c;
  });
  $("#pairs").innerHTML = h || "<p class='none'>データなし</p>";
  $("#pairs2").innerHTML = h2 || "<p class='none'>データなし</p>";
  $("#psel").innerHTML = PR.map((p,i)=>`<option value='${i}'>${p.star?"★ ":""}${p.na} と ${p.nb}${p.tag.startsWith("12/19")?"(12/19の組)":p.tag==="固定"?"(固定)":""}</option>`).join("");
  $("#psel").value = ld("kairi_psel", 0);
  pcalc();
}
function pcalc(){
  sv("kairi_psel", $("#psel").value);
  const p = PR[parseInt($("#psel").value)||0]; if(!p){ return; }
  $("#pla").textContent = p.na; $("#plb").textContent = p.nb;
  const A = parseFloat($("#pxa").value), Bv = parseFloat($("#pxb").value);
  if (!(A>0 && Bv>0)) { $("#pres").innerHTML = `${p.na}と${p.nb}の今の値段を入れてください(前日の終値 ${yen(p.pa)}円 / ${yen(p.pb)}円 で計算)。`; return; }
  const ra = A/p.pa-1, rb = Bv/p.pb-1, z = ra-rb;
  let act;
  if (z>=0.015) act = `<span class='sell'>入る: ${p.na}を売り・${p.nb}を買い(同じ金額)</span>`;
  else if (z<=-0.015) act = `<span class='sell'>入る: ${p.na}を買い・${p.nb}を売り(同じ金額)</span>`;
  else if (Math.abs(z)<=0.01) act = "<span class='keep'>±1.0%以内: 持っていれば利確(両方決済)。まだ入っていなければ入らない</span>";
  else act = "入らない(乖離が±1.5%に届いていない)。持っていれば持ち続ける";
  const lo = p.pa*(1+rb-0.01), hi = p.pa*(1+rb+0.01);
  $("#pres").innerHTML = `${p.na} ${pct(ra)} ・ ${p.nb} ${pct(rb)} ・ <b>乖離 ${pct(z)}</b><br>${act}<br>`+
    `<span class='sub'>利確の値段: ${p.nb}が今の${yen(Bv)}円のままなら、${p.na}が <b>${yen(lo)}〜${yen(hi)}円</b> の間に入ったら利確(乖離±1.0%以内)。届かなければ大引けで両方決済。</span>`;
}
// 2026-12-29: GitHubの更新が遅れて古いページのままの時に知らせる(判断に使う14:25〜15:30だけ)
(function(){ const n = new Date(Date.now()+9*3600e3).toISOString(), d = n.slice(0,10), t = n.slice(11,16), md0 = MADE.slice(0,10), mt = MADE.slice(11);
  let s = "";
  if (t>="14:25" && t<"15:30" && md0<d && (NEXTS.includes(d) || d>NEXTS[NEXTS.length-1])) s = "今日の分の更新が、まだ届いていません";
  else if (t>="15:10" && t<"15:30" && md0===d && mt<"15:00") s = "15時すぎの更新が、まだ届いていません";
  if (s) $("#stale").innerHTML = `<p style="border:2px solid #b00;border-radius:8px;padding:8px 10px;color:#b00"><b>${s}。</b>この表は ${md(md0)} ${mt} に作った古いものです。少し待って開き直すか、通知を見てください。 <button onclick="location.replace(location.pathname+'?t='+Date.now())">開き直す</button></p>`; })();
$("#leg").value = ld("kairi_leg", "");
$("#mg").value = ld("kairi_mg", ""); $("#pc").value = ld("kairi_pc", PCT0);
$("#hd").value = DATES[DATES.length-1];
render(); pairs();
</script>
"""


def get_codes():
    try:
        req = urllib.request.Request(JPX, headers={"User-Agent": "Mozilla/5.0"})
        raw = urllib.request.urlopen(req, timeout=60).read()
        t = pd.read_csv(io.BytesIO(raw), encoding="cp932", dtype=str)
        t = t[t["コード"].notna()]
        t["コード"] = t["コード"].str.strip()
        t = t[t["コード"].str.len().between(4, 5)]
        t = t[["コード", "銘柄名"] + [c for c in ("業種", "ニューインデックス区分") if c in t]]   # 後ろの2つは夜だけの買い(night_page.py)で使う
        if len(t) > 1000:
            os.makedirs(os.path.dirname(CODES), exist_ok=True)
            t.to_csv(CODES, index=False, encoding="utf-8-sig")
            return t, "JPX"
    except Exception as e:
        print("JPX取得失敗:", e)
    return pd.read_csv(CODES, dtype=str, encoding="utf-8-sig"), "控え"


_LIM = [(100, 30), (200, 50), (500, 80), (700, 100), (1000, 150), (1500, 300), (2000, 400), (3000, 500), (5000, 700), (7000, 1000),
        (10000, 1500), (15000, 3000), (20000, 4000), (30000, 5000), (50000, 7000), (70000, 10000), (100000, 15000), (150000, 30000)]


def stop_width(p):
    """東証の制限値幅(前日終値pで決まる)。"""
    for t, w in _LIM:
        if p < t:
            return w
    return 40000


def fix_split(t, x):
    """2026-12-29: 株式分割の権利落ちの日、Yahooは最後の1〜2日だけ分割後の値にして、それより前を直していないことがある(堀場製作所など10銘柄が乖離-30%以下に見えた)。
    分割の比だけ飛んだ所を直近15日で探し、それより前の値を分割後にそろえる。制限値幅を超えて動いたのに分割の記録が無い時は、その銘柄だけYahooに聞く。
    それでも無ければ本当の値動き(値幅の拡大など)なので、そのまま。戻り: 表, この期間の分割 [[日付, 比]], 直したか"""
    def day(d):
        d = pd.Timestamp(d)
        return (d.tz_localize(None) if d.tz else d).normalize()
    c, D, n, done = x["Close"].values.astype(float), [day(d) for d in x.index], len(x), False
    ev = {day(d): float(r) for d, r in x["Stock Splits"].items() if r > 0 and r != 1} if "Stock Splits" in x else {}
    lo = max(1, n - 15)
    jump = [i for i in range(lo, n) if abs(c[i] - c[i - 1]) > stop_width(c[i - 1]) * 1.05]
    if jump and not any(d >= D[jump[0]] - pd.Timedelta(days=7) for d in ev):
        try:
            ev.update({day(d): float(r) for d, r in yf.Ticker(t).splits.items() if day(d) >= D[0]})
        except Exception as e:
            print("分割の記録を読めなかった:", t, e)
    ev = {d: r for d, r in ev.items() if 0.005 <= r <= 200}   # TOBの後の「300万株→1株」のような併合(上場廃止になる株)は見ない
    for d, r in sorted(ev.items()):
        L = np.log(r)
        e, i = min(((abs(np.log(c[i - 1] / c[i]) - L), i) for i in range(lo, n) if abs((D[i] - d).days) <= 7), default=(9, 0))
        if e < min(0.35 * abs(L), 0.2):
            x, done = x.copy(), True
            for k in ("Open", "High", "Low", "Close", "Dividends", "Volume"):
                if k in x:
                    v = x[k].values.astype(float)
                    v[:i] = v[:i] * r if k == "Volume" else v[:i] / r
                    x[k] = v
            c = x["Close"].values.astype(float)
    return x, [[str(d.date()), r] for d, r in sorted(ev.items())], done


def dev_at(c, k):
    """位置kの終値の25日線乖離(kを含む25日)。"""
    return c[k] / c[k - 24:k + 1].mean() - 1 if k - 24 >= 0 else np.nan


def tick_floor(p):
    """指値用に呼値の刻みで切り下げる(ふつうの銘柄の刻み。TOPIX100の細かい刻みにも合う)。"""
    for lim, t in [(3000, 1), (5000, 5), (30000, 10), (50000, 50), (300000, 100), (500000, 500), (3000000, 1000)]:
        if p <= lim:
            return float(np.floor(p / t) * t)
    return float(np.floor(p / 5000) * 5000)


def s1_busy(c, o, lo, v, upto):
    """前の合図の取引(検証上の仮の取引)がまだ続いている最後の日の位置を返す(2026-12-14、ユーザーの判断)。
    検証(s1_touch_grid.py)と同じく、合図の日 i に買い、S1_TP/S1_SL(終値で判断→翌朝の寄り)、S1_HOLD日で打ち切り。
    続いている間の合図は見送り、取引が終わった日(翌朝に売る日)の後の合図から、また数える。upto より前の合図だけ見る。"""
    busy = -1
    for i in range(36, upto):
        if i <= busy:
            continue
        if not (c[i - 1] > c[i - 5:i].mean()):
            continue
        if max(dev_at(c, k) for k in range(i - 10, i)) < S1_T:
            continue
        if not ((c[i - 21:i - 1] * v[i - 21:i - 1]).mean() >= 1e8 and c[i - 1] >= 100):
            continue
        if i - 121 >= 0 and c[i - 1] / c[i - 121] - 1 >= S1_UPMAX:
            continue
        lim = c[i - 4:i].mean()
        if not (lo[i] <= lim):
            continue
        e = min(o[i], lim) if np.isfinite(o[i]) else lim
        off = S1_HOLD + 1
        for k in range(i + 1, min(i + S1_HOLD + 1, len(c))):
            if c[k] >= e * (1 + S1_TP) or c[k] <= e * (1 - S1_SL):
                off = k - i + 1
                break
        busy = i + off
    return busy


def s1_info(c, lo, live, o=None, v=None):
    """急騰後の押し目買い・場中に5日線タッチで指値買い(s1_ma5_touch.py・s1_touch_grid.py、2026-12-14)。
    条件(買う日の前日までで決まる): 前日の終値が前日の5日線より上、前日までの10日の25日線乖離の最大が+25%以上。
    指値 line5 = 前の4日の終値の平均(この値段で引けるとちょうど5日線)を呼値で切り下げ。買う日の安値が指値以下なら買えた(寄りが下なら寄り値)。
    場中(live): 今日が買う日。kind 0=今日もうタッチした、1=まだ(指値は有効)。
    引け後: kind 0=今日タッチした(確定)、1=次の営業日の候補(line5は次の営業日の指値)。"""
    n = len(c)
    if n < 40:
        return None

    def today_sig(t):  # t=買う日。前日までの値で条件・指値を出す
        if not (c[t - 1] > c[t - 5:t].mean()):
            return None
        md = max(dev_at(c, k) for k in range(t - 10, t))
        if md < S1_T:
            return None
        line5 = tick_floor(c[t - 4:t].mean())
        return dict(line5=line5, md=md, dv=dev_at(c, t - 1), up=c[t - 1] / c[max(0, t - 121)] - 1, touched=bool(lo[t] <= line5))

    t = n - 1

    def busy_at(day):  # その日に、前の合図の取引がまだ続いているか(続いていれば候補から外す)
        return o is not None and v is not None and day <= s1_busy(c, o, lo, v, min(day, n))

    if live:
        s = today_sig(t)
        if not s or busy_at(t):
            return None
        return dict(kind=0 if s["touched"] else 1, line5=s["line5"], gap=s["line5"] / c[t] - 1, md=s["md"], dv=s["dv"], up=s["up"])
    s = today_sig(t)
    if s and s["touched"]:
        if busy_at(t):
            return None
        return dict(kind=0, line5=s["line5"], gap=0.0, md=s["md"], dv=s["dv"], up=s["up"])
    # 次の営業日の候補(今日の終値まででの条件)
    if c[t] > c[t - 4:t + 1].mean() and not busy_at(n):
        md = max(dev_at(c, k) for k in range(t - 9, t + 1))
        if md >= S1_T:
            line5 = tick_floor(c[t - 3:t + 1].mean())
            return dict(kind=1, line5=line5, gap=line5 / c[t] - 1, md=md, dv=dev_at(c, t), up=c[t] / c[max(0, t - 120)] - 1)
    return None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    now = dt.datetime.now(JST)
    if os.environ.get("KAIRI_NOW"):   # 試し用(その時刻のつもりで作る。例 2026-12-29 15:05)
        now = dt.datetime.strptime(os.environ["KAIRI_NOW"], "%Y-%m-%d %H:%M").replace(tzinfo=JST)
    codes, src = get_codes()
    names = dict(zip(codes["コード"], codes["銘柄名"]))
    tickers = [f"{c}.T" for c in codes["コード"]]
    use_night = not os.environ.get("NO_NIGHT")   # 2026-12-29: 夜だけの買いの欄。PCの14時台の回(local_notify.py)では要らないので作らない
    frames, nocl = {}, []   # nocl = 始値はあるのに終値が空の一番新しい日(Yahooが夜中に終値だけ空で返すことがある、2026-12-23)
    for k in range(0, len(tickers), 200):
        chunk = tickers[k:k + 200]
        for _ in range(3):
            try:
                df = yf.download(chunk, period="15mo" if use_night else "8mo", interval="1d", auto_adjust=False, actions=True, group_by="ticker",
                                 progress=False, threads=True)
                break
            except Exception as e:
                print("取得やり直し:", e)
                df = None
        if df is None:
            continue
        for t in chunk:
            try:
                x = df[t][[k for k in ("Close", "Volume", "High", "Low", "Open", "Dividends", "Stock Splits") if k in df[t]]]
                y = x.dropna(subset=["Open"])
                if len(y) and np.isnan(y["Close"].iloc[-1]):
                    nocl.append(y.index[-1].date())
                x = x.dropna(subset=["Close"])
            except Exception:
                continue
            if len(x) >= 26:
                frames[t] = x
    today = now.date()
    splits, sfix = {}, []   # 2026-12-29: 株式分割
    for t in list(frames):
        frames[t], sp, done = fix_split(t, frames[t])
        if sp:
            splits[t] = sp
        if done:
            sfix.append(t[:-2])
    if sfix:
        print("分割前の値が残っていたので直した:", *sfix)
    full = frames   # 夜だけの買い用(15か月)。ほかの計算は今までどおり8か月分で
    if use_night:
        cut = pd.Timestamp(today) - pd.DateOffset(months=8)
        frames = {t: x[(x.index if x.index.tz is None else x.index.tz_localize(None)) >= cut] for t, x in full.items()}
        frames = {t: x for t, x in frames.items() if len(x) >= 26}
    last_dates = pd.Series([x.index[-1].date() for x in frames.values()])
    latest = last_dates.max() if len(last_dates) else None
    if latest and len(nocl) > len(frames) * 0.3:
        sys.exit(f"Yahooの{max(nocl)}の終値が空({len(nocl)}銘柄)。1日古いページになるので、作り直さずに前のページを残す")
    live = latest == today and dt.time(9, 0) <= now.time() < dt.time(15, 40)

    rows, s1_rows = [], []
    hold_data = {}
    dates = []
    for t, x in frames.items():
        c = x["Close"].values.astype(float)
        v = x["Volume"].fillna(0).values.astype(float)
        if x.index[-1].date() != latest:
            continue
        # 持っている銘柄の売り判定用: [名前, 今の値(最後の終値), 乖離-30%の売りライン(この値段以上で引ければ終値>=25日線)]
        mline = c[-25:-1].sum() / 24 if live else c[-24:].sum() / 24
        hold_data[t[:-2]] = [names.get(t[:-2], ""), round(float(c[-1]), 1), round(float(mline), 1),
                             round(float(c[-2]), 1), round(float(np.nan_to_num(x["Open"].values[-1])), 1)] + ([splits[t]] if t in splits else [])   # 前日の終値・今日の始値(利確の翌朝が安く寄ったかの判定用)
        if len(x) > len(dates):
            dates = [d.strftime("%Y-%m-%d") for d in x.index]
        if live:
            price = c[-1]
            s24 = c[-25:-1].sum()          # 今日より前の24日
            past = slice(-21, -1)           # 代金は今日を除く20日
        else:
            price = c[-1]
            s24 = c[-24:].sum()             # 次の営業日に使う24日(最後の日を含む)
            past = slice(-20, None)
        liq = (c[past] * v[past]).mean()
        if not liq >= 1e8:   # 2026-12-18: 乖離-30%は株価100円未満も出す(ユーザーの判断。押し目買いは100円以上のまま、下のs1_info)
            continue
        if live:
            ma = (s24 + price) / 25
            dev = price / ma - 1
        else:
            ma_last = c[-25:].mean()
            dev = price / ma_last - 1
            ma = ma_last
        line = (1 - X) * s24 / (25 - (1 - X))
        code = t[:-2]
        hi5, lo5 = x["High"].values[-5:], x["Low"].values[-5:]
        rng5 = (np.nanmax(hi5) - np.nanmin(lo5)) / price if np.isfinite(hi5).any() and np.isfinite(lo5).any() else 1.0
        tob = bool(rng5 <= TOB_RNG)
        hi2, lo2 = hi5[-2:], lo5[-2:]
        tob2 = tob or bool(np.isfinite(hi2).all() and np.isfinite(lo2).all() and (hi2.max() - lo2.min()) / price <= TOB_RNG2)   # TOB発表の直後
        # 乖離-30%のB・D(ideas_cand4_combo.py、2026-12-13)
        o = x["Open"].values.astype(float)
        pc = np.r_[np.nan, c[:-1]]
        with np.errstate(all="ignore"):
            intra20 = np.nansum(np.log(c[-20:] / o[-20:]))   # 直近20日の場中の下げ(寄り→引け)の合計
            gap20 = np.nansum(np.log(o[-20:] / pc[-20:]))    # 直近20日の窓(前日の引け→寄り)の合計
        dmark = bool(intra20 <= gap20)                       # 場中の下げのほうが大きい=D
        b0 = pc[-1] if live else price
        lim = max(b0 - stop_width(b0), 1)   # ストップ安の値段(場中は今日、引け後は次の営業日)
        stuck = bool(live and price <= lim + 1e-9)   # 今、ストップ安に張り付き
        ichi = bool(stuck and o[-1] == x["High"].values[-1] == x["Low"].values[-1] == c[-1])   # 今、一文字ストップ安
        rows.append(dict(code=code, name=names.get(code, ""), price=price, dev=dev, line=line,
                         gap=line / price - 1, ma=ma, liq=liq / 1e8, tob=tob, dmark=dmark, ichi=ichi, lim=lim, stuck=stuck))
        s1 = s1_info(c, x["Low"].values.astype(float), live, o, v) if price >= 100 and code in N225 else None
        if s1:
            s1.update(code=code, name=names.get(code, ""), price=price, liq=liq / 1e8, tob=tob2)
            s1_rows.append(s1)
    R = pd.DataFrame(rows)
    S1 = pd.DataFrame(s1_rows)
    # ペアトレード: 基準の前日終値(場中は昨日の終値、引け後は今日の終値=次の営業日用)と、場中は今の値
    pairs = []
    for a, b, tag, stat in PAIRS + PAIRS2:
        fa, fb = frames.get(a + ".T"), frames.get(b + ".T")
        if fa is None or fb is None or fa.index[-1].date() != latest or fb.index[-1].date() != latest:
            continue
        ca, cb = fa["Close"].values.astype(float), fb["Close"].values.astype(float)
        p = dict(a=a, b=b, na=names.get(a, a), nb=names.get(b, b), tag=tag, stat=stat, star=frozenset((a, b)) in STAR)
        if live:
            p.update(pa=round(ca[-2], 1), pb=round(cb[-2], 1), ca=round(ca[-1], 1), cb=round(cb[-1], 1))
        else:
            p.update(pa=round(ca[-1], 1), pb=round(cb[-1], 1), ca=None, cb=None)
        pairs.append(p)
    if len(S1):
        S1 = S1.sort_values("dv")   # 2026-12-23: 前日の25日線乖離が小さい順(前は10日の最大乖離が大きい順。s1_order_check.py)
        nw = tob_news([r["code"] for _, r in S1.iterrows() if not r["tob"] and r["up"] < S1_UPMAX][:25])
        S1["tobd"] = ["?" if nw.get(c, "") is None else nw.get(c, "") for c in S1["code"]]   # 日付=発表あり、""=なし、"?"=確認できず
        S1["tob"] = S1["tob"].astype(bool) | S1["tobd"].map(lambda d: d not in ("", "?"))
    s1_hit = S1[S1["kind"] == 0] if len(S1) else S1
    s1_near = S1[S1["kind"] == 1] if len(S1) else S1
    if len(R):
        R = R.sort_values("dev")
    hit = R[R["dev"] <= -X] if len(R) else R
    near = R[R["dev"] > -X].head(10) if len(R) else R  # -30%に近い順に10銘柄

    def table(D, show_gap):
        if D is None or len(D) == 0:
            return "<p class='none'>なし</p>"
        h = ["<table><tr><th>銘柄</th><th>今の値</th><th>乖離</th><th>-30%ライン</th>" + ("<th>あと</th>" if show_gap else "") + "<th>代金</th></tr>"]
        for _, r in D.iterrows():
            # 印は乖離-30%以下に届いた銘柄だけ(届いていない銘柄に付けると買う合図と間違えやすい、2026-12-13ユーザーの希望)
            dm = "" if r['dev'] > -X else ("<br><span class='tag dd'>◎D 場中の下げ</span>" if r['dmark'] else "<br><span class='tag'>窓の下げ</span>")
            ic = ("<br><span class='warn'>買わない(一文字ストップ安)</span>" if r['ichi'] else
                  "<br><span class='warn'>今ストップ安に張り付き。このまま引けそうなら買わない</span>" if r['stuck'] and r['dev'] <= -X and len(hit) <= SOLO else "")
            st = " style='color:#aaa'" if r['ichi'] else ""
            h.append(f"<tr{st}><td><b>{r['name']}</b><br><span class='cd'>{r['code']}</span>{T225 if r['code'] in N225 else ''}{dm}{ic}</td><td>{r['price']:,.0f}</td>"
                     f"<td class='dv'>{r['dev']*100:.1f}%</td><td class='ln'>{r['line']:,.0f}</td>"
                     + (f"<td>{r['gap']*100:+.1f}%</td>" if show_gap else "")
                     + f"<td>{r['liq']:,.0f}億</td></tr>")
        h.append("</table>")
        return "".join(h)

    def table_s1(D, show_gap):
        if D is None or len(D) == 0:
            return "<p class='none'>なし</p>"
        h = ["<table><tr><th>銘柄</th><th>今の値</th><th>指値(5日線)</th>" + ("<th>あと</th>" if show_gap else "") + "<th>前日の乖離</th><th>半年の上げ</th></tr>"]
        for _, r in D.iterrows():
            ex = r['up'] >= S1_UPMAX
            tb = bool(r.get('tob', False))
            st = " style='color:#aaa'" if (ex or tb) else ""
            h.append(f"<tr{st}><td><b>{r['name']}</b><br><span class='cd'>{r['code']}</span>{T225 if r['code'] in N225 else ''}"
                     + ("<br><span class='warn'>買わない(半年+200%以上)</span>" if ex else "")
                     + ((f"<br><span class='warn'>買わない(TOB・MBOの発表 {r['tobd']})</span>" if r['tobd'] not in ('', '?') else "<br><span class='warn'>買わない(TOB・MBOで値段が張り付き)</span>") if tb else "<br><span class='warn'>TOBは未確認</span>" if r['tobd'] == '?' else "")
                     + f"</td><td>{r['price']:,.0f}</td><td class='ln'>{r['line5']:,.0f}</td>"
                     + (f"<td>{r['gap']*100:+.1f}%</td>" if show_gap else "")
                     + f"<td class='up'>{r['dv']*100:+.1f}%</td><td>{r['up']*100:+.0f}%</td></tr>")
        h.append("</table>")
        return "".join(h)

    # 今日やること: 買いの候補(乖離-30%を先、次に押し目買い)。買う日 = 場中は今日、引け後は次の営業日。
    buy_day = latest if live else (bday(latest, 1) if latest else today)
    cands = []
    if len(R):
        for _, r in R[((R["dev"] <= -X) | (R["gap"] >= -0.05)) & (~R["tob"]) & (~R["ichi"])].iterrows():
            cands.append(dict(m=2, code=r["code"], name=r["name"], n225=r["code"] in N225, price=round(r["price"], 1), line=round(r["line"], 1),
                              ma=round(r["ma"], 1), dev=round(r["dev"], 4), gap=round(r["gap"], 4), d=bool(r["dmark"]),
                              hit=bool(live and r["dev"] <= -X), lim=round(r["lim"], 1), stuck=bool(r["stuck"]), cut=str(bday(buy_day, 19))))
    sectors = {}
    try:
        sc = pd.read_csv(os.path.join(HERE, "data_cds", "topix_sectors.csv"), dtype=str)
        sectors = dict(zip(sc["コード"], sc["業種"]))
    except Exception as e:
        print("業種を読めず", type(e).__name__)

    def why(code, name):
        try:
            return why_up(code, name, frames, sectors)
        except Exception as e:   # 理由の欄が失敗しても、ページは出す
            print("理由の推測に失敗", code, type(e).__name__, e)
            return ""
    if len(S1):
        pool = S1 if live else S1[S1["kind"] == 1]   # 場中は今日の候補(タッチ済みも)、引け後は次の営業日の候補
        pool = pool[(pool["up"] < S1_UPMAX) & (~pool["tob"].astype(bool))]   # 半年で+200%以上上げた銘柄・TOB/MBOで張り付いた銘柄は買わない
        for _, r in pool.sort_values("dv").head(15).iterrows():
            cands.append(dict(m=1, code=r["code"], name=r["name"] + ("(TOBは未確認)" if r["tobd"] == "?" else ""), n225=r["code"] in N225, price=round(r["price"], 1), line=round(r["line5"], 1),
                              md=round(r["md"], 4), dv=round(r["dv"], 4), up=round(r["up"], 3), gap=round(r["gap"], 4), hit=bool(live and r["kind"] == 0),
                              cut=str(bday(buy_day, S1_HOLD)), why=why(r["code"], r["name"])))
    js = (ACTION_JS.replace("__CANDS__", json.dumps(cands, ensure_ascii=False))
          .replace("__HOLD__", json.dumps(hold_data, ensure_ascii=False))
          .replace("__DATES__", json.dumps([d for d in dates if d <= str(latest)][-90:]))
          .replace("__LIVE__", "true" if live else "false").replace("__BDAY__", f"{buy_day:%m/%d}" + "(" + "月火水木金土日"[buy_day.weekday()] + ")")
          .replace("__PAIRS__", json.dumps(pairs, ensure_ascii=False))
          .replace("__TPX__", str(1 + S1_TP)).replace("__SLX__", str(1 - S1_SL)).replace("__GAP__", str(S1_GAP)).replace("__S1H__", str(S1_HOLD)).replace("__S1NEW__", S1_NEW)
          .replace("__NHIT__", str(len(hit))).replace("__SOLO__", str(SOLO))
          .replace("__MADE__", f"{now:%Y-%m-%d %H:%M}").replace("__NEXTS__", json.dumps([str(bday(latest, i)) for i in range(1, 15)] if latest else []))
          .replace("__PCT__", str(SLOT_PCT)).replace("__SLOTS__", str(SLOTS)).replace("__GSLOTS__", str(GSLOTS)))
    night, night_js = "", ""
    if use_night:
        try:
            import night_page
            col = lambda k: dict(zip(codes["コード"], codes[k])) if k in codes else {}
            size = {c: 2 if s in ("TOPIX Core30", "TOPIX Large70") else 1 if s == "TOPIX Mid400" else 0 for c, s in col("ニューインデックス区分").items()}
            night, night_js = night_page.section(sys.modules[__name__], full, names, {**sectors, **col("業種")}, size, live, now, latest)
        except Exception as e:   # ここが失敗しても、ほかの欄は出す
            print("夜だけの買いの欄に失敗:", repr(e)[:300])
            night = "<h2 id=\"yoru\">夜だけの買い</h2><p class=\"warn\">今回は計算できませんでした。15:10の通知を使ってください。</p>"
    when = f"今日({latest:%m/%d})" if live else (f"次の営業日({buy_day:%m/%d})" if latest else "")
    action_html = f"""
<h2 style="margin-top:14px">今日やること({when}の買い)</h2>
<div class="rule">保証金(万円) <input id="mg" type="number" inputmode="decimal" style="width:6em" oninput="render()" placeholder="例 340">
 1枠 <input id="pc" type="number" inputmode="decimal" style="width:3.5em" oninput="render()">%(保証金の)<br>
<span id="slotinfo"></span><br>
<span class="sub">保証金 = SBIの画面の委託保証金(現金+株の評価x0.8)。入れた数字はこのスマホの中だけに保存され、ページには載りません。</span></div>
<p class="sub">空き枠の数だけ、上から順に入れる。押し目買いは朝に指値を入れる(場中に買える)。乖離-30%は15:00〜15:20にSBIアプリの値段で判断(引けが15:30なので、引けに近いほど検証に近い。このページは約10〜20分遅れ)。信用は{SLOTS}枠まで、埋まった日だけ現物で{GSLOTS}枠まで足す。持っている銘柄は売って入れ替えない。株数は1枠に一番近い100株単位(切り上げもある)。100株が1枠の1.5倍を超える銘柄は見送って次の候補へ。5日の値幅が1.5%以下の銘柄(TOB・MBOで値段が張り付いている)は候補から外す。押し目買いは、2日の値幅が1%以下でも外し、会社の発表(適時開示)の題名でTOB・MBOが見つかった銘柄も外す(うわさ・思惑は分からない。読めなかったときは「TOBは未確認」と出す)。乖離-30%は、その日が一文字ストップ安なら買わない。緑の<span class="tag dd">◎D</span>は乖離-30%の中で過去の成績が良かった側(場中の下げ)。黄色の「日経225」「225」の印=日経225の銘柄(乖離-30%の対象はTOPIX全体、押し目買いの対象は日経225だけ)。</p>
<div class="rule"><b>8・9枠目(信用{SLOTS}枠が全部埋まった日だけ)</b><br>
担保のTOPIXのETFを売り、そのお金で合図の株を<b>現物</b>で持つ。最大{GSLOTS}銘柄。1枠の金額は信用と同じ。<br>
1. 合図の選び方・順番・買う値段はいつもと同じ。まず<b>信用で買う</b>(押し目買いは朝に指値、乖離-30%は15:00〜15:20に引成)。買えるか分からないうちは、TOPIXを売らない。<br>
2. <b>買えて信用が{SLOTS}銘柄を超えたら</b>、その日のうちに<b>同じ金額のTOPIXのETFを売る</b>(引けで買ったときは、次の営業日の朝)。<br>
3. そのお金で、超えた分の株を<b>現引</b>する(信用で買った株を、代金を払って現物にすること)。SBIの画面で<b>「現引余力」</b>が足りるのを確かめる。TOPIXを売ったお金がまだ使えないときは、使えるようになった日に現引する(それまでは信用のまま持つ)。<br>
4. 下の「持っている銘柄」で<b>「現物にする」</b>を押す。売る条件は信用と同じ。<br>
5. 売れたお金は、損切り用の現金を残して、<b>次の月の初めにTOPIXのETFへ戻す</b>。<br>
<span class="sub">TOPIXを売ると、もうけに約20%の税金がかかる。現物の株も担保になるが、8割で数える。検証(その時点の銘柄・コストと金利と税金込み、毎年始め直した平均): 信用{SLOTS}枠だけ 1.22倍 → 8・9枠目も使う 1.25倍、11年のうち7年で上。維持率は一番低い時で37%。出番は2016〜2022年で10件・2023年からで21件だけなので、差は偶然の範囲かもしれない。取引の成績(8・9枠目も含む全部)は 2016〜2022年 171件・勝率53%・PF1.52・ペイオフ1.36、2023年以降 150件・勝率66%・PF2.28・ペイオフ1.16。検証ではTOPIXをその日の終値で売った計算で、現引の手順は入っていない。投資助言ではありません。</span></div>
<div id="cands"></div>
{night}
<h2 id="motte">持っている銘柄(売るかどうか)</h2>
<div id="hold"></div>
<div class="rule" style="margin-top:6px">追加: コード <input id="hc" style="width:4.5em" placeholder="4588">
 <select id="hm"><option value="2">乖離-30%</option><option value="1">押し目買い</option><option value="3">夜だけ</option></select>
 <select id="hg"><option value="0">信用</option><option value="1">現物</option></select><br>
 買った日 <input id="hd" type="date"> 買値 <input id="hp" type="number" inputmode="decimal" style="width:6em"> 株数 <input id="hs" type="number" inputmode="numeric" style="width:5em">
 <button onclick="add()">追加</button><br>
 <button onclick="shareHold()">ほかの端末に写す(リンクを作る)</button> <span class="sub">スマホとPCは別々に保存される。写したい側で押し、できたリンクを自分あて(LINE・メールなど)に送って、もう一方で開く。リンクには持っている銘柄と保証金が入るので、他人には送らない。</span><br>
 <span class="sub">{"場中は今の値で「このまま引ければ」を出す。売るかどうかは引け後(16時台の更新)の表示で確定。" if live else "最後の終値で判断。「売る」と出たら、次の営業日の寄りで成行で売る(押し目買いの利確だけは、寄指→残れば11:30の後に引成)。"}</span></div>
<h2 id="pea" style="margin-top:22px">ペアトレード(朝9:30・日計り。村田-太陽誘電のBと同じ形)</h2>
<div class="rule">
<b>入る(エントリー)</b>: 9:30ごろ(9:25〜9:30の値段)、2銘柄の<b>前日比</b>をSBIアプリで見る。<b>乖離 = 1つ目の前日比 − 2つ目の前日比</b>。<br>
・乖離が<b>+1.5%以上</b> → 上がりすぎた1つ目を<b>売り</b>、2つ目を<b>買い</b>。<br>
・乖離が<b>−1.5%以下</b> → 1つ目を<b>買い</b>、上がりすぎた2つ目を<b>売り</b>。<br>
・2つは<b>同じ金額</b>にする(株数=金額÷株価、100株単位)。売りはHYPER空売り(日計り)。<br>
・9:30までにどちらかがストップ高・ストップ安に届いていたら見送り。<br>
<b>利確(B2)</b>: 乖離が<b>±1.0%以内</b>に縮んだら、2つとも決済(返済)する。<br>
<b>届かなければ</b>: 大引けで2つとも決済(引成)。日計りなので持ち越さない。損切りはしない(検証では効果がなかった)。<br>
<b>計算の例</b>: 1つ目が+2.0%、2つ目が+0.3%なら乖離+1.7% → 1つ目売り・2つ目買い。その後1つ目+1.2%・2つ目+0.4%で乖離+0.8% → 利確。
</div>
<p class="sub">要するに「上がりすぎた方(前日比が大きい方)を売り、遅れている方を買う」。差が1.5%に届かなければ入らない。値段を入れて確かめたいときは下の計算に入れる。このページの更新は14時台と16時台なので、9:30の判断はアプリの前日比で。</p>
<div class="rule">1脚の金額(万円) <input id="leg" type="number" inputmode="decimal" style="width:6em" oninput="pairs()" placeholder="例 450"> <span class="sub">(株数の目安を出す。このスマホの中だけに保存)</span><br>
計算: <select id="psel" onchange="pcalc()"></select><br>
<span id="pla"></span> <input id="pxa" type="number" inputmode="decimal" style="width:6em" oninput="pcalc()">円
<span id="plb"></span> <input id="pxb" type="number" inputmode="decimal" style="width:6em" oninput="pcalc()">円<br>
<span id="pres"></span></div>
<p class="sub"><b>固定の2組</b>(イビデン-村田・イビデン-パナソニック、12/25から): 毎週の選び直しに関係なく、ページと通知にいつも出す。利益のほとんどはイビデンの値動きからで、両方に合図が出た日の94%は、イビデンの売り買いが同じ向きだった。<b>両方に入るとイビデンが2倍になるので、入るなら1日1組、乖離の大きい方だけ</b>。参考(8/21〜12/25): 村田-太陽誘電の合図が無い日だけ大きい方に入ると、29件・勝率69%・平均+71bps・PF2.74・ペイオフ1.23、一番の負け-563bps。強いと分かった後に選んだ組なので、数字は良く出ている。<br><b>注意</b>: 10/30は、イビデンが9:30のすぐ後にストップ安に張り付いた。カードの数字は引け値で売れたとした計算で、売れずに翌営業日の寄りまで持っていたら約-360〜-510bps。ストップ高・ストップ安の近くまで動いている日は、見送りが安全。</p>
<p class="sub"><b style="color:#e0a800">★</b> {STAR_NOTE}</p>
<div id="pairs"></div>
<p class="sub">候補({PAIRS_ASOF}時点): 同じ業種・値動きの相関0.6以上・代金20億円以上のペアから、先週2件以上でプラス・その前の4週もプラス・それより前の約2か月もプラスのペアを、先週の成績の上位5組(9:30入り・B2(利確あり)、コスト20bps込み)。条件に合うペアが少ない週は5組より少なくなる。<b>注意</b>: 1,000組以上から選んだ形で偶然の可能性が大きい。3年分(10:00入り)では「先週良かったペアを翌週やる」形は負けていた(-14bps)。村田-太陽誘電以外は、まず記録だけで試すのがおすすめ。山一電機・フェローテック・日本マイクロニクスはHYPERで売れない日があるかもしれない。過去の検証で、投資助言ではありません。</p>
<h3 style="margin-top:16px">別枠: 12/19に直近の成績で選んだ5組(参考・追試中)</h3>
<p class="sub">(選んだ6組のうち、イビデン-村田は12/25に上の「固定」へ移した。)上の毎週の選び直しとは別に、9/8〜12/18の5分足(9:30入り・B2(利確あり)、コスト20bps込み)で成績の良かった組を12/19に手で選んで固定した。入り方・利確・大引けは上と同じ。<b>注意</b>: 結果を見てから選んだ組で、1時間足(10:00入り)の約3年では、どの組もほぼ0〜マイナス。12/21からの成績を記録して確かめている途中。上の計算の選択にも入っている。投資助言ではありません。</p>
<div id="pairs2"></div>
"""
    if live:
        s1_hit_title = f"今日もう指値にタッチした銘柄({len(s1_hit)}銘柄・指値を入れていれば買えている)"
        s1_near_title = f"今日まだタッチしていない(指値は今日中有効・{len(s1_near)}銘柄、前日の乖離が小さい順)"
        s1_note = "指値 = 前の4日の終値の平均(この値段で引けるとちょうど5日線)。今日の安値がこれ以下なら買えた"
    else:
        s1_hit_title = f"{latest:%m/%d}に指値にタッチした銘柄(確定・{len(s1_hit)}銘柄)" if latest else "タッチした銘柄"
        s1_near_title = f"次の営業日の候補({len(s1_near)}銘柄、前日の乖離が小さい順)"
        s1_note = "指値 = 次の営業日に入れる指値買いの値段(前の4日の終値の平均=この値段で引けるとちょうど5日線)"

    if live:
        mode = f"今日({latest:%m/%d})の場中の値(Yahoo、約20分遅れ)で計算"
        line_note = "-30%ライン = 今日この値段以下で引ければ、乖離-30%以下になる値段"
    else:
        mode = f"最後の終値({latest:%m/%d})で計算。-30%ラインは次の営業日用" if latest else "データが取れませんでした"
        line_note = "-30%ライン = 次の営業日に、この値段以下で引ければ乖離-30%以下になる値段"
    html = f"""<!DOCTYPE html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>引け前チェック(乖離-30%・押し目・夜だけ)</title>
<style>
body{{font-family:-apple-system,"Hiragino Sans","Yu Gothic UI",sans-serif;margin:12px;color:#222;max-width:720px}}
h1{{font-size:19px;margin:0 0 4px}} h2{{font-size:16px;margin:18px 0 6px}}
.sub{{color:#666;font-size:12px;line-height:1.5}} table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{border-bottom:1px solid #ddd;padding:6px 4px;text-align:right;vertical-align:top}} th:first-child,td:first-child{{text-align:left}}
th{{font-size:12px;color:#555;font-weight:normal}} .cd{{color:#888;font-size:12px}} .dv{{color:#b00}} .ln{{font-weight:bold}}
.none{{color:#888}} .rule{{font-size:13px;line-height:1.7;background:#f5f5f5;padding:8px 10px;border-radius:8px}}
.hit h2{{color:#b00}} .up{{color:#06a}}
.card{{border:1px solid #ddd;border-radius:8px;padding:8px 10px;margin:8px 0;font-size:14px;line-height:1.6}}
 .why{{margin-top:6px;padding:6px 8px;border-left:3px solid #999;font-size:13px;line-height:1.6}}
 .lk{{display:inline-block;margin:6px 6px 0 0;padding:5px 9px;border:1px solid #888;border-radius:6px;text-decoration:none}}
.tag{{display:inline-block;font-size:11px;padding:1px 6px;border-radius:10px;background:#eee;color:#555}}
.m2{{background:#fde8e8;color:#b00}} .n225{{background:#fff3cd;color:#8a6d00}} .m1{{background:#e6f0fb;color:#06a}} .hitt{{background:#b00;color:#fff}}
.dd{{background:#0a7d3b;color:#fff;font-weight:bold}} .warn{{color:#b60}} .sell{{color:#fff;background:#b00;padding:1px 6px;border-radius:4px;font-weight:bold}} .keep{{color:#070}}
input,select,button{{font-size:15px;max-width:100%}}
</style></head><body>
<h1>引け前チェック(乖離-30%・急騰後の押し目・夜だけの買い)</h1>
<div class="sub">作成 {now:%m/%d %H:%M} ・ {mode} ・ 対象 {len(frames)}銘柄(一覧: {src})</div>
<div id="stale"></div>
<div class="sub">ここから下へ飛ぶ: <a href="#yoru">夜だけの買い</a> ・ <a href="#motte">持っている銘柄</a> ・ <a href="#pea">ペアトレード</a></div>
{action_html}
<h1 style="margin-top:28px">25日線乖離-30%(くわしい表)</h1>
<div class="sub">{line_note}</div>
<div class="hit"><h2>-30%以下({len(hit)}銘柄)</h2>{table(hit, False)}</div>
<h2>-30%に近い順(10銘柄)</h2>{table(near, True)}
<h2>使い方(検証した形)</h2>
<div class="rule">
0. PF(プロフィットファクター)=勝った額の合計÷負けた額の合計。ペイオフレシオ=1回の平均の勝ち÷平均の負け。どちらも1より大きければ良い。<br>
1. 15:00〜15:20に、SBIのアプリで今の値段を見る。<b>-30%ライン以下</b>なら引成で買う(Yahooは約20分遅れなので、必ずアプリの値段で判断)。<br>
2. 1枠=保証金の{SLOT_PCT}%。押し目買いと合わせて信用で最大{SLOTS}枠、埋まったら現物で{GSLOTS}枠(同じ日は乖離-30%を先、多いときは乖離の深い順)。<br>
3. 毎日、終値が25日線以上になったら、翌朝の寄りで売る。<br>
4. 買った日の翌営業日から数えて<b>19営業日</b>目の終値までに戻らなければ、翌朝の寄りで売る。損切りはしない。<span class="sub">2026-12-23に20日から変更。その時点のTOPIX銘柄で計算すると、13〜25日でほとんど差がなく、19日と20日の差(2016年からの合計で約20万円)は偶然の範囲。</span><br>
5. <b>除く</b>: その日が<b>一文字ストップ安</b>(寄りからずっとストップ安に張り付いたまま=始値・高値・安値・今の値が全部同じ)なら買わない(B)。場中の表示では灰色になり、候補から外れる。<br>
6. <b>見送り</b>(12/25から): -30%以下が<b>{SOLO}銘柄以下の日</b>(その株だけの急落)は、15:00〜15:20に<b>ストップ安に張り付いている銘柄</b>を買わない。次の日以降、張り付かずに引けそうで、まだ-30%以下なら、その日に買う。{SOLO + 1}銘柄以上の日(相場全体の急落)は、張り付いていても買う(一文字は買わない)。<span class="sub">2016年からの26回: その日に買うと1回平均+4.4%・勝率65%・PF1.73・ペイオフ0.91。待つと買えたのは23回で、+10.8%・65%・3.71・1.98。回数が少なく、偶然の可能性もある。</span><br>
7. <b>印</b>:<span class="tag dd">◎D 場中の下げ</span> = 直近20日の下げが、窓(前日の引け→寄り)より場中(寄り→引け)で大きかった銘柄。過去はこちらのほうが1回の成績が良かった。<span class="tag">窓の下げ</span> = 窓で下げた銘柄(買ってよいが、過去の成績は◎より下)。引け後の表示は今日までの20日で見た目安(次の営業日の値動きで変わることがある)。印は乖離が-30%以下に届いた銘柄にだけ付く(印だけでは買わない。買うのは-30%以下になったときだけ)。<br>
対象: TOPIX構成銘柄、20日平均の売買代金1億円以上(株価100円未満も出す。100円未満は過去の例がほぼ無く、成績は分からない)。
</div>
<p class="sub">検証(<b>その時点のTOPIX銘柄</b>で計算し直した数字、2026-12-23。コスト込み・税金なし、10枠・1枠100万円): <b>今のルール(-30%・19日・25日線)</b> 2023年以降 +1,257万円・勝率76%・85件・<b>PF4.74・ペイオフ1.53</b>(1回平均+14.8%)、2016〜2022年 +666万円・勝率58%・111件・<b>PF2.17・ペイオフ1.59</b>(1回平均+6.0%)。TOPIXを1,000万円持つだけなら +1,277万円と +430万円。<b>◎の銘柄</b>は1回平均+17.9%・PF6.44(49件)と+9.3%・PF3.32(46件)、<b>窓の下げ</b>は+10.1%・PF2.97(35件)と+3.8%・PF1.64(65件)。買う線・日数・売る線を1,920通り変えても、両方の期間で今のルールを上回る形はなかった。もうけは暴落の時期に固まり、2018年 +9万円・2021年 +13万円のようにほとんど増えない年もある。-30%という線は2023年以降の成績も見て選んだので、その期間の数字は少し甘め。この段の数字に、使い方の6の見送りは入っていない。300万円・7枠(1枠60万円のまま)で比べると、見送りを入れる前→後で、2023年以降 857→900万円、2016〜2022年 559→582万円。過去の検証で、投資助言ではありません。</p>

<h1 style="margin-top:28px">急騰後の押し目買い(日経225の銘柄だけ・場中に5日線タッチで指値買い)</h1>
<div class="sub">{s1_note}</div>
<div class="hit"><h2>{s1_hit_title}</h2>{table_s1(s1_hit, live)}</div>
<h2>{s1_near_title}</h2>{table_s1(s1_near, True)}
<h2>使い方(検証した形)</h2>
<div class="rule">
1. 候補: <b>日経225の銘柄</b>で、直近10営業日に、終値が25日線より<b>+25%以上</b>上の日があり、前の日の終値が5日線より上。<span class="sub">2026-12-24にTOPIX全体から225だけに変更。その時点のTOPIX全体で計算すると、225以外の銘柄の押し目は成績が弱かった。</span><br>
2. <b>除く</b>: 約半年(120営業日)前より<b>+200%以上</b>(3倍以上)上がっている銘柄は買わない(表では灰色)。上げきった後の押し目は、過去の成績が悪かった。<br>
2b. <b>除く</b>: その銘柄に前に押し目の合図が出ていて、その取引(合図の日に買い、下の売り方で売る仮の取引)がまだ続いている銘柄は出さない。検証と同じ形。<br>
3. 買い: 朝(9時前)に、表の<b>指値</b>の値段で<b>指値買い(当日中)</b>を入れておく。場中にそこまで下がれば買える。寄りがそれより下なら寄り値で買える。買えなければ取り消さずにその日は終わり(当日中の注文なので自動で消える)。<br>
4. 1枠=保証金の{SLOT_PCT}%。乖離-30%と合わせて信用で最大{SLOTS}枠、埋まったら現物で{GSLOTS}枠(上の「8・9枠目」)。空き枠の数だけ、上から順(<b>前日の終値の25日線乖離が小さい順</b>)に指値を入れる。<span class="sub">枠が足りない日にどれを先にするかだけの違いで、順番による差は小さい。</span><br>
5. 利確: 終値が買値の<b>+{S1_TP*100:.0f}%以上</b>になった日の翌朝の寄りで売る。<b>ただし寄りが前日の終値より{S1_GAP*100:.0f}%以上安ければ、寄りで売らずその日の引けで売る</b>(持ち越さない)。注文は、朝9時前に「前日の終値の-{S1_GAP*100:.0f}%より少し上」で寄指の売り→残ったら、11:30を過ぎてから引成の売り(朝に入れると、11:30の前場の引けで売れてしまう)。<span class="sub">この-4%の決まりは、過去の例が35件だけの仮のルール。下の成績には入っていない。</span><br>
6. 損切り: 終値が買値の<b>-{S1_SL*100:.0f}%以下</b>になった日の翌朝の寄りで売る(安く寄っても寄りで売る。上の例外は利確だけ)。<br>
7. どちらも来なければ、買った日の翌営業日から数えて<b>{S1_HOLD}営業日</b>目の翌朝の寄りで売る。<br>
12/24までに買った分は、買った時の売り方(+21%・-16%・40営業日)のまま「持っている銘柄」に出る。
</div>
<p class="sub">検証(<b>その時点の日経225の銘柄</b>で計算、2026-12-24。コストと金利込み・税金なし、朝に空き枠の数だけ指値): <b>押し目買いだけ</b>(7枠・1枠100万円) 2023年以降 +899万円・勝率64%・82件・<b>PF3.07・ペイオフ1.73</b>、2016〜2022年 +263万円・勝率51%・65件・<b>PF1.54・ペイオフ1.49</b>。前の売り方(+21%・40日)は +598万円・PF2.26 と +107万円・PF1.28。<b>TOPIXのETFを担保に、乖離-30%と一緒に</b>(300万円から・共有{SLOTS}枠・1枠{SLOT_PCT}%・100株単位): 2023年以降 4,541万円・勝率67%・PF2.25・ペイオフ1.10(TOPIXを持つだけ683万円)、2016〜2022年 856万円・勝率52%・PF1.43・ペイオフ1.30(同429万円)。<b>途中で一番大きな落ち込みは-58%</b>、維持率は一番低い時で約32%。<br>
<b>注意</b>: 約3万通りから選んだ形で、もうけの多くは2025〜2026年。2016〜2019年だけなら前の売り方のほうが少し上だった。昔の株価は株式分割の後の安い値段で計算しているので、実際は100株が高くて買えない銘柄がもっと増える。過去の検証で、投資助言ではありません。</p>
{js}{night_js}
</body></html>"""
    tmp = HTML + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(html)
    os.replace(tmp, HTML)
    print(f"{now:%Y-%m-%d %H:%M} 対象{len(frames)} -30%以下{len(hit)} 近い順の一番{near['dev'].min()*100 if len(near) else 0:.1f}% "
          f"押し目 合図{len(s1_hit)} 候補{len(s1_near)} live={live} -> {HTML}")


if __name__ == "__main__":
    main()



