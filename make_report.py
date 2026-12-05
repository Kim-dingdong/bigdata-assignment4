"""results/, figures/ 를 읽어 report4.pdf 생성. main.py 실행 후 실행."""
import math
from pathlib import Path

import pandas as pd
from PIL import Image as PI
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

GITHUB = "https://github.com/Kim-dingdong/bigdata-assignment4"
ROOT = Path(__file__).parent
FIG, RES = ROOT / "figures", ROOT / "results"
pdfmetrics.registerFont(TTFont("Malgun", "C:/Windows/Fonts/malgun.ttf"))
pdfmetrics.registerFont(TTFont("MalgunB", "C:/Windows/Fonts/malgunbd.ttf"))
pdfmetrics.registerFontFamily("Malgun", normal="Malgun", bold="MalgunB")
B = ParagraphStyle("b", fontName="Malgun", fontSize=9.5, leading=15)
L1 = ParagraphStyle("l1", parent=B, fontSize=10, leading=15.5, leftIndent=12, bulletIndent=2,
                    bulletFontSize=10, spaceBefore=2, spaceAfter=1)
L2 = ParagraphStyle("l2", parent=B, fontSize=8.8, leading=13.5, leftIndent=26, bulletIndent=16,
                    bulletFontSize=8.8, textColor=colors.HexColor("#333333"))
H1 = ParagraphStyle("h1", fontName="MalgunB", fontSize=14, leading=20, spaceBefore=12, spaceAfter=6,
                    textColor=colors.HexColor("#1f3b6f"))
H2 = ParagraphStyle("h2", fontName="MalgunB", fontSize=11, leading=16, spaceBefore=8, spaceAfter=3)
TITLE = ParagraphStyle("t", fontName="MalgunB", fontSize=18, leading=26, alignment=1)
CENTER = ParagraphStyle("c", parent=B, alignment=1)
QS = ParagraphStyle("q", fontName="MalgunB", fontSize=11, leading=16, textColor=colors.HexColor("#8a1c1c"))
TC = ParagraphStyle("tc", fontName="Malgun", fontSize=8, leading=11)
TCC = ParagraphStyle("tcc", parent=TC, alignment=1)
TH = ParagraphStyle("th", parent=TCC, fontName="MalgunB")
W = A4[0] - 3.6 * cm
story, cur = [], []  # cur: 한 페이지에 함께 있어야 하는 설명 단위


def keep():
    global cur
    if cur:
        story.append(KeepTogether(cur))
    cur = []


def h1(t):
    keep()
    cur.append(Paragraph(t, H1))


def h2(t):
    if not (cur and isinstance(cur[-1], Paragraph) and cur[-1].style is H1):
        keep()
    cur.append(Paragraph(t, H2))


def p(t):
    cur.append(Paragraph(t, B))


def bl(items, out=None):
    """items: 문자열 또는 (문자열, [하위 항목]) 튜플."""
    out = cur if out is None else out
    for it in items:
        head, subs = (it, []) if isinstance(it, str) else it
        out.append(Paragraph(head, L1, bulletText="•"))
        out.extend(Paragraph(s, L2, bulletText="–") for s in subs)
    out.append(Spacer(1, 4))
    return out


def img(name, w=W):
    iw, ih = PI.open(FIG / f"{name}.png").size
    cur.extend([Image(str(FIG / f"{name}.png"), width=w, height=w * ih / iw), Spacer(1, 4)])


def table(rows, cols, col_w=None, hl_rows=()):
    cell = lambda v, i, j: Paragraph(str(v), TH if i == 0 else TC if j == 0 else TCC)  # noqa: E731
    data = [[cell(v, i, j) for j, v in enumerate(r)] for i, r in enumerate([cols] + list(rows))]
    t = Table(data, colWidths=col_w, repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe7f3")),
          ("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
    st += [("BACKGROUND", (0, r + 1), (-1, r + 1), colors.HexColor("#fff3c4")) for r in hl_rows]
    t.setStyle(TableStyle(st))
    cur.extend([t, Spacer(1, 6)])


def qa(q, answer, items):
    """최종 분석 질문 강조 박스 (직전 제목이 있으면 함께 묶음)."""
    global cur
    inner = [Paragraph(q, QS), Spacer(1, 3), Paragraph(f"<b>답: {answer}</b>", B)]
    bl(items, inner)
    t = Table([[inner]], colWidths=[W])
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1.4, colors.HexColor("#8a1c1c")),
                           ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fff8f0")),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(KeepTogether(cur + [t, Spacer(1, 8)]))
    cur = []


pct = lambda v, d=2: f"{v * 100:.{d}f}%"  # noqa: E731
kb = lambda b: f"{b / 1024:,.1f} KB" if b < 2**20 else f"{b / 2**20:,.1f} MB"  # noqa: E731

# ── 결과 로드 ──
st = pd.read_csv(RES / "data_stats.csv", index_col=0)["value"]
mc = pd.read_csv(RES / "main_compare.csv")
bloom = pd.read_csv(RES / "bloom_sweep.csv")
cms = pd.read_csv(RES / "cms_sweep.csv")
cmain = pd.read_csv(RES / "cms_main.csv", index_col=0)["value"]
hll = pd.read_csv(RES / "hll_sweep.csv")
N = int(st.records)
M = mc.set_index(["algorithm", "task"])
base_tp = mc[mc.kind == "base"].throughput.iloc[0]
bf_row, bset = M.loc[("Bloom Filter", "(user,movie) 포함 여부")], M.loc[("Python set", "(user,movie) 포함 여부")]
cm_row, cdict = M.loc[("Count-Min Sketch", "영화별 평점 수")], M.loc[("dict(Counter)", "영화별 평점 수")]
hl_row, hset = M.loc[("HyperLogLog", "고유 사용자-일 수")], M.loc[("Python set", "고유 사용자-일 수")]
bget = lambda b, k: bloom[(bloom.bits_per_elem == b) & (bloom.k == k)].iloc[0]  # noqa: E731
cget = lambda w, d: cms[(cms.w == w) & (cms.d == d)].iloc[0]  # noqa: E731
hget = lambda t, p: hll[(hll.target == t) & (hll.p == p)].iloc[0]  # noqa: E731
fixed = cms[cms.counters == 2048].sort_values("d")

# ── 표지 ──
cur += [Paragraph("[과제4] 스트리밍 알고리즘 3종 구현 및<br/>정확도·메모리·시간 트레이드오프 분석", TITLE),
        Paragraph("빅데이터분석 01분반 · 2026년 2학기", CENTER),
        Paragraph(f"소스코드: <link href='{GITHUB}' color='blue'><u>{GITHUB}</u></link>", CENTER), Spacer(1, 8)]
bl([("<b>구현 알고리즘 (3종, 라이브러리 없이 직접 구현)</b>",
     ["Bloom Filter: (사용자, 영화) 평가 여부 판정", "Count-Min Sketch: 영화별 평점 수(빈도) 추정",
      "HyperLogLog: 고유 사용자-일(일별 활성 사용자 누적) 개수 추정"]),
    ("<b>핵심 결과 (기본 설정)</b>",
     [f"Bloom: 메모리 {kb(bf_row.mem_bytes)} (set 대비 <b>1/{bset.mem_bytes / bf_row.mem_bytes:.0f}</b>), "
      f"FPR <b>{pct(bf_row.value)}</b>, 거짓 음성 {int(st.bloom_false_negatives)}건",
      f"HyperLogLog: 메모리 {kb(hl_row.mem_bytes)} (set 대비 <b>1/{hset.mem_bytes / hl_row.mem_bytes:.0f}</b>), "
      f"상대오차 <b>{pct(hl_row.value)}</b>",
      f"Count-Min Sketch: 메모리 {kb(cm_row.mem_bytes)} (dict 대비 1/{cdict.mem_bytes / cm_row.mem_bytes:.0f}), "
      f"인기 상위 100편 상대오차 {pct(cmain.head_rel_err, 0)}, 비인기 영화는 수백 배 과대추정"]),
    "<b>[가산점] 파라미터 비교 실험 수행</b>: Bloom (m/n, k) 55개, CMS (w, d) 58개, HLL p 7개 × 5 seeds × 3개 대상"])
keep()

# ── 1. 데이터셋 ──
h1("1. 데이터셋 설명")
bl([("<b>MovieLens 1M</b> (GroupLens, ratings.dat)",
     ["형식: <font face='Malgun'>UserID::MovieID::Rating::Timestamp</font> (텍스트 1줄 = 이벤트 1건)",
      f"레코드 <b>{N:,}건</b> (조건 100,000건 이상 충족), 파일 {st.file_mb:.1f} MB",
      "사용자가 영화에 평점을 남긴 <b>사용자 이벤트 로그</b> → 한 줄씩 읽는 스트림으로 처리"]),
    ("<b>스트림 처리 방식</b>",
     ["파이썬 제너레이터가 파일을 한 줄씩 읽어 (user, movie, rating, ts)를 내보냄",
      "스케치는 레코드를 본 뒤 버리며, 전체 데이터를 메모리에 올리지 않음",
      "정답(Ground Truth)은 비교를 위해 별도 패스에서 set/dict로 계산"])])
table([["레코드 수", f"{N:,}"], ["고유 사용자", f"{int(st.users):,}"], ["고유 영화", f"{int(st.movies):,}"],
       ["고유 (사용자, 영화) 쌍", f"{int(st.user_movie_pairs):,} (모든 평점이 서로 다른 쌍)"],
       ["고유 (사용자, 날짜) 쌍", f"{int(st.user_days):,}"],
       ["영화별 평점 수", f"최대 {int(st.top1_movie_count):,} / 중앙값 {int(st.median_movie_count)} / "
                     f"10건 이하 영화 {int(st.movies_le_10)}편"]],
      ["항목", "값"], [5 * cm, 10 * cm])
img("01_data")
bl(["영화 인기도는 긴 꼬리(long-tail) 분포 → 상위 소수 영화에 평점 집중, 다수는 소수의 평점",
    "이 치우침이 Count-Min Sketch의 항목별 오차를 크게 좌우함 (6장)"])

# ── 2. 알고리즘 개요 ──
h1("2. 선택한 알고리즘 개요")
table([["Bloom Filter", "원소 포함 여부", "m비트 배열 + k개 해시, 삽입 시 k비트를 1로",
        "거짓 음성 0, 거짓 양성 존재", "(1-e<sup>-kn/m</sup>)<sup>k</sup>"],
       ["Count-Min Sketch", "항목별 빈도", "d×w 카운터, 행마다 해시 칸 +1, 질의는 d칸 최솟값",
        "항상 과대추정", "오차 ≤ εN (확률 1-δ), ε=e/w, δ=e<sup>-d</sup>"],
       ["HyperLogLog", "고유 원소 수", "m=2<sup>p</sup> 레지스터, 해시 선행 0 개수 최댓값 기록",
        "편향 거의 없음", "표준오차 ≒ 1.04/√m"]],
      ["알고리즘", "목적", "핵심 아이디어", "오차 특성", "이론 오차"],
      [2.6 * cm, 2 * cm, 5.3 * cm, 2.7 * cm, 3.6 * cm])
table([["Bloom Filter", "(user, movie) 쌍을 모두 삽입 → 평점을 남기지 않은 쌍 10만 개로 질의", "Python set"],
       ["Count-Min Sketch", "MovieID 빈도 카운트 → 3,706편 전체 질의", "dict (collections.Counter)"],
       ["HyperLogLog", "(user, 날짜) 고유 개수 + 사용자·영화 고유 개수", "Python set의 len()"]],
      ["알고리즘", "적용 과제", "Ground Truth"], [2.8 * cm, 9 * cm, 4.4 * cm])
p("고유 사용자-일 수 = 서비스 로그의 '일별 활성 사용자(DAU)를 기간 전체에 대해 합한 값'.")

# ── 3. 구현 방식 ──
h1("3. 구현 방식")
bl([("<b>공통</b>: 순수 Python 직접 구현 (외부 스트리밍/스케치 라이브러리 미사용)",
     ["해시: <b>BLAKE2b 64비트</b> (hashlib, salt로 seed별 독립 해시 생성)",
      "자가 검증 selfcheck(): Bloom 거짓 음성 0, CMS 과소추정 0, HLL 오차 5% 이내를 assert로 확인 후 실험 시작"]),
    ("<b>Bloom Filter</b> — <font face='Malgun'>bytearray</font> 비트 배열",
     ["Kirsch–Mitzenmacher 이중 해싱: 64비트 해시 하나를 h1(하위 32비트), h2(상위 32비트)로 나눠 "
      "g<sub>i</sub>(x) = h1 + i·h2 mod m 으로 k개 위치 생성 → 해시 계산 1회로 k개 해시 효과",
      "add: k개 비트를 1로 / query: k개 비트가 모두 1이면 '있음'"]),
    ("<b>Count-Min Sketch</b> — 행마다 <font face='Malgun'>array('I')</font> (uint32 카운터)",
     ["키를 BLAKE2b로 64비트 x로 만든 뒤 행 j마다 2-universal 해시 ((a<sub>j</sub>·x + b<sub>j</sub>) mod (2<sup>61</sup>-1)) mod w",
      "add: d개 칸 +1 / query: d개 칸의 <b>최솟값</b> (충돌은 항상 더하기만 하므로 최솟값이 최선의 상한)",
      "<b>구현 중 발견한 함정</b>: 처음에는 MovieID 정수에 바로 universal 해시를 적용 → w=8192, d=1에서도 "
      "오차가 <b>정확히 0</b>. 작은 연속 정수 ID에 (a·x+b) mod (2<sup>61</sup>-1) mod 2<sup>k</sup>를 쓰면 "
      "거의 순열(bijection)이 되어 충돌이 무작위가 아니었음 → 키를 먼저 BLAKE2b로 섞도록 수정 후 이론과 일치"]),
    ("<b>HyperLogLog</b> — <font face='Malgun'>bytearray(2<sup>p</sup>)</font> 레지스터",
     ["64비트 해시의 상위 p비트 = 버킷 번호, 나머지 비트의 (선행 0 개수 + 1) = ρ, 레지스터에 최댓값 저장",
      "추정: E = α<sub>m</sub>·m²/Σ2<sup>-M[j]</sup>, E ≤ 2.5m이고 빈 레지스터가 있으면 Linear Counting "
      "m·ln(m/V)로 보정 (작은 카디널리티 편향 제거)"]),
    ("<b>측정 방법</b>",
     ["<b>시간</b>: time.perf_counter로 '파일 읽기+파싱+갱신' 전체 패스 시간, 읽기+파싱만 하는 기준 패스를 빼서 알고리즘 순수 시간 산출",
      "<b>메모리</b>: tracemalloc으로 자료구조가 실제로 점유한 바이트 (스케치·정답 자료구조 모두 같은 방법)",
      "<b>정확도</b>: Bloom = FPR, CMS = 절대/상대오차·Top-10 재현율, HLL = 상대오차 (5개 seed 평균)"])])

# ── 4. 실험 환경 ──
h1("4. 실험 환경")
table([["CPU / RAM", "Intel Core i5-14600KF / 32 GB"], ["OS", "Windows 11 Pro"],
       ["언어", "Python 3.12.10 (단일 스레드)"],
       ["패키지", "hashlib·array·tracemalloc(표준 라이브러리), pandas·matplotlib(결과 정리·시각화), reportlab(보고서)"],
       ["재현", "python main.py → python make_report.py (전체 약 4분, seed 고정)"]],
      ["항목", "내용"], [3.5 * cm, 12.7 * cm])

# ── 5. 파라미터 설정 ──
h1("5. 파라미터 설정")
table([["Bloom Filter", f"m = 10n ({kb(bf_row.mem_bytes)}), k = 7",
        "최적 k = (m/n)·ln2 ≒ 6.9, 이론 FPR 0.82%",
        "m/n ∈ {2,4,6,8,10,12,16}, k ∈ {1..12}"],
       ["Count-Min Sketch", "w = 272, d = 5 (6.8 KB)", "ε = 0.01 → w = ceil(e/ε), δ = 0.01 → d = ceil(ln(1/δ))",
        "w ∈ {32..8192}, d ∈ {1..6}, 고정 메모리 2048칸에서 d ∈ {1..32}"],
       ["HyperLogLog", "p = 12 (m = 4096, 4 KB)", "표준오차 1.04/√4096 = 1.6%",
        "p ∈ {4,6,...,16}, seed 5개"]],
      ["알고리즘", "기본 설정", "설정 근거", "[가산점] 비교 범위"], [2.7 * cm, 3.6 * cm, 5 * cm, 4.9 * cm])

# ── 6. 정확도 ──
h1("6. 정확도 비교 결과")
h2("6-1. 기본 설정 종합 (스케치 vs 정확값)")
table([["Bloom Filter", "False Positive Rate", pct(bf_row.value), f"이론 {pct(bget(10, 7).fpr_theory)}, 거짓 음성 0건"],
       ["Count-Min Sketch", "평균 절대오차", f"{cmain.mean_abs_err:,.0f}건", f"오차 한계 εN = {0.01 * N:,.0f}건 이내 {pct(cmain.within_eps_bound, 0)}"],
       ["", "상대오차 (인기 상위 100편)", pct(cmain.head_rel_err, 1), f"Top-10 재현율 {cmain.top10_recall:.1f}"],
       ["", "상대오차 (빈도 하위 50%)", pct(cmain.tail_rel_err, 0), "비인기 영화는 사실상 사용 불가"],
       ["HyperLogLog", "상대오차 (사용자-일)", pct(hl_row.value), f"추정 {int(st.user_days * (1 + hl_row.value)):,} / 정답 {int(st.user_days):,}"]],
      ["알고리즘", "지표", "값", "비고"], [2.8 * cm, 4.3 * cm, 2.6 * cm, 6.5 * cm])

h2("6-2. [가산점] Bloom Filter: 비트 배열 크기 m, 해시 개수 k")
img("02_bloom")
b8 = bloom[bloom.bits_per_elem == 8]
b4 = bloom[bloom.bits_per_elem == 4]
bl([(f"실측 FPR이 이론식과 거의 일치 (전체 55개 설정 평균 오차 "
     f"{(bloom.fpr - bloom.fpr_theory).abs().mean() * 100:.2f}%p)", []),
    ("<b>m 증가 → FPR 지수적 감소</b>",
     [f"최적 k 기준 m/n = 8: {pct(b8.fpr.min())} → 16: {pct(bloom[bloom.bits_per_elem == 16].fpr.min(), 3)}",
      "원소당 1비트 추가할 때마다 FPR이 약 0.62배 (ln2² 지수)"]),
    ("<b>k는 U자형</b>: 너무 적으면 판별력 부족, 너무 많으면 비트 배열이 빨리 1로 채워짐",
     [f"m/n = 4: k=3에서 최소 {pct(bget(4, 3).fpr)}, k=12에서 {pct(bget(4, 12).fpr)} (3.6배 악화)",
      f"m/n = 8: 최소 k={int(b8.loc[b8.fpr.idxmin()].k)} ({pct(b8.fpr.min())}), 이론 최적 5.5와 일치",
      f"삽입 시간은 k에 비례: k=1 {bget(8, 1).insert_sec:.2f}s → k=12 {bget(8, 12).insert_sec:.2f}s"])])

h2("6-3. [가산점] Count-Min Sketch: width w, depth d")
img("03_cms")
bl([("<b>d=1이면 w 2배 → 오차 정확히 약 1/2</b> (오차 한계 εN = eN/w와 일치)",
     ["d=1: " + " → ".join(f"w={w} {cget(w, 1).mean_abs_err:,.0f}건" for w in [512, 1024, 2048, 4096]),
      "d≥2에서는 더 빠르게 감소 (d=4: " + " → ".join(f"{cget(w, 4).mean_abs_err:,.0f}" for w in [512, 1024, 2048]) +
      "건) — 충돌이 줄수록 d개 행 중 '충돌 없는 행'이 나올 확률이 커져 최솟값 효과가 강해짐"]),
    ("<b>d는 w가 충분할 때만 효과적</b>",
     [f"w=2048: d=1 {cget(2048, 1).mean_abs_err:.0f}건 → d=6 {cget(2048, 6).mean_abs_err:.0f}건 (1/{cget(2048, 1).mean_abs_err / cget(2048, 6).mean_abs_err:.0f})",
      f"w=32: d=1 {cget(32, 1).mean_abs_err:,.0f}건 → d=6 {cget(32, 6).mean_abs_err:,.0f}건 (21% 감소에 그침, 모든 행이 포화)"]),
    ("<b>고정 메모리(2048칸 = 8KB)에서 d를 늘리면 오히려 악화</b>",
     ["d = " + ", ".join(f"{int(r.d)}: {r.mean_abs_err:,.0f}" for r in fixed.itertuples()) + " (평균 절대오차, 건)",
      f"처리 시간도 {fixed.update_sec.iloc[0]:.1f}s → {fixed.update_sec.iloc[-1]:.1f}s",
      "가운데 그래프: 메모리가 작을 때는 d=1이, 16KB 이상에서는 d≥4가 우세 → 최적 d가 예산에 따라 달라짐"])])
img("04_cms_headtail", W * 0.62)
bl([("<b>인기 항목은 정확, 비인기 항목은 크게 과대추정</b>",
     [f"w=1024, d=4: 상위 100편 상대오차 {pct(cget(1024, 4).head_rel_err, 1)} vs 하위 50% {pct(cget(1024, 4).tail_rel_err, 0)}",
      "충돌로 더해지는 잡음(≒N/w)은 항목과 무관하게 같으므로, 실제 빈도가 작을수록 상대오차가 폭증",
      "→ CMS는 <b>heavy hitter(인기 항목) 탐지용</b>이지, 희귀 항목 카운트용이 아님"]),
    (f"Top-10 인기 영화 재현율: w=2048, d≥5에서 1.0 / 기본 설정(272×5)은 {cmain.top10_recall:.1f}",
     ["상위 영화끼리 평점 수 차이가 수백 건 수준이라 오차가 이보다 커지면 순위가 뒤바뀜"])])

h2("6-4. [가산점] HyperLogLog: 레지스터 수 m = 2^p")
img("05_hll")
bl([("<b>오차가 이론 1.04/√m 곡선을 따름</b> (5 seeds 평균 |상대오차|)",
     ["p=4 (16B): " + ", ".join(f"{t} {pct(hget(t, 4).mean_abs_rel_err, 1)}" for t in ["users", "movies", "user_days"]),
      "p=12 (4KB): " + ", ".join(f"{t} {pct(hget(t, 12).mean_abs_rel_err, 2)}" for t in ["users", "movies", "user_days"]),
      "p=16 (64KB): " + ", ".join(f"{t} {pct(hget(t, 16).mean_abs_rel_err, 2)}" for t in ["users", "movies", "user_days"])]),
    ("<b>메모리 4배 → 오차 1/2</b>: 정확도 향상 속도가 느림 (√m)", []),
    ("오른쪽: 스트림 진행 중 5만 건마다 질의해도 정확값을 최대 2.3% 이내로 추적 (4KB 고정)", []),
    ("p=16에서 m(65,536)이 실제 고유 수(3,706~22,814)보다 큼 → 대부분 Linear Counting 구간", [])])

# ── 7. 메모리 ──
h1("7. 메모리 사용량 비교 결과")
img("06_main")
rows = []
for alg, task, ex in [("Bloom Filter", "(user,movie) 포함 여부", bset), ("Count-Min Sketch", "영화별 평점 수", cdict),
                      ("HyperLogLog", "고유 사용자-일 수", hset)]:
    s = M.loc[(alg, task)]
    rows.append([alg, kb(s.mem_bytes), kb(ex.mem_bytes), f"1/{ex.mem_bytes / s.mem_bytes:,.0f}"])
table(rows, ["알고리즘", "스케치 (tracemalloc)", "정확값 자료구조", "절감 비율"], [3.6 * cm, 4 * cm, 4 * cm, 3 * cm])
bl([("<b>스케치 메모리는 데이터 크기와 무관하게 고정</b>",
     ["HLL 4KB로 고유 수가 2만이든 10억이든 같은 메모리 (set은 원소 수에 비례 증가)",
      f"Bloom은 n에 비례하지만 원소당 10비트 ≒ 1.25B, set은 원소당 약 {bset.mem_bytes / N:.0f}B (bytes 객체 + 해시 테이블)"]),
    ("<b>고유 키가 적으면 스케치의 이점이 사라짐</b>",
     [f"영화는 {int(st.movies):,}편뿐이라 정확한 dict도 {kb(cdict.mem_bytes)}",
      f"CMS를 dict 수준으로 정확하게(w=8192, d=6) 만들면 {kb(cget(8192, 6).mem_bytes)} → 절감 효과 거의 없음",
      "CMS는 고유 키가 수백만 이상(URL, IP, 검색어)일 때 진가를 발휘"])])

# ── 8. 시간 ──
h1("8. 처리 시간 비교 결과")
table([[r.algorithm, r.task, f"{r.total_sec:.2f}", f"{r.algo_sec:.2f}", f"{r.throughput / 1e3:,.0f}"]
       for r in mc.itertuples()],
      ["방법", "작업", "전체 시간(s)", "알고리즘 시간(s)", "처리량(천 건/s)"], [3.3 * cm, 4 * cm, 2.6 * cm, 3 * cm, 3.3 * cm])
bl([(f"<b>모든 방법이 100만 건을 1~2초에 처리</b> (초당 {mc[mc.kind == 'sketch'].throughput.min() / 1e3:,.0f}천~"
     f"{mc[mc.kind == 'sketch'].throughput.max() / 1e3:,.0f}천 건)", []),
    ("<b>이 실험에서는 정확값(set/dict)이 스케치보다 2~5배 빠름</b>",
     ["set/dict는 C로 구현된 내장 자료구조, 스케치는 순수 Python 루프",
      "스케치는 레코드마다 BLAKE2b 해시 + k(또는 d)번의 인덱스 계산 → Python 인터프리터 비용이 지배적",
      "C/Java 구현(Redis, Guava 등)에서는 스케치가 캐시에 들어가 정확값보다 빠른 경우가 일반적"]),
    ("<b>파라미터와 시간</b>",
     ["Bloom: 시간 ∝ k / CMS: 시간 ∝ d / HLL: p와 무관 (레지스터 1개만 갱신, O(1))",
      "HyperLogLog가 스케치 중 가장 빠름 (해시 1회 + 비교 1회)"])])

# ── 9. 장단점 ──
h1("9. 알고리즘별 장단점 분석")
table([["Bloom Filter", "거짓 음성 0 → '없음'은 확실<br/>FPR이 메모리에 지수적으로 감소<br/>이론식으로 FPR 사전 설계 가능",
        "삭제 불가 (Counting BF 필요)<br/>n을 미리 알아야 m 설계 가능<br/>원소를 꺼내거나 셀 수 없음",
        "중복 제거, 캐시 앞단 필터,<br/>악성 URL 차단 목록"],
       ["Count-Min Sketch", "임의 키의 빈도를 고정 메모리로<br/>과대추정만 (상한 보장)<br/>스케치끼리 더해 병합 가능",
        "희귀 항목 상대오차 매우 큼<br/>치우친 분포·잡음에 민감<br/>w·d 두 파라미터 튜닝 필요",
        "Top-K 인기 항목, 트래픽 급증<br/>IP·검색어 heavy hitter 탐지"],
       ["HyperLogLog", "수 KB로 수십억 고유 수 추정<br/>오차가 카디널리티와 무관(≒1.04/√m)<br/>레지스터 max로 병합 → 분산 처리 용이",
        "고유 '개수'만 알 수 있음 (원소 목록 X)<br/>교집합 추정은 부정확<br/>오차 절반에 메모리 4배",
        "DAU/MAU, 고유 방문자(UV),<br/>고유 IP·검색어 수"]],
      ["알고리즘", "장점", "단점", "적합한 용도"], [2.6 * cm, 5.2 * cm, 4.9 * cm, 3.5 * cm])

# ── 10. 최종 분석 질문 ──
h1("10. 최종 분석 질문 (과제 11항)")
qa("Q1. 정확도와 메모리 사이에는 어떤 trade-off가 있었는가?",
   "세 알고리즘 모두 '메모리를 더 쓰면 오차가 준다'는 같은 방향이지만, 줄어드는 속도가 알고리즘마다 크게 달랐다.",
   [("<b>Bloom Filter — 지수적</b>: 최적 k에서 FPR ≒ 0.6185<sup>m/n</sup>",
     [f"메모리 2배(m/n 8→16)로 FPR {pct(b8.fpr.min())} → {pct(bloom[bloom.bits_per_elem == 16].fpr.min(), 3)} (약 1/{b8.fpr.min() / bloom[bloom.bits_per_elem == 16].fpr.min():.0f})",
      "가장 '싸게' 정확도를 살 수 있는 구조"]),
    ("<b>Count-Min Sketch — 반비례</b>: 오차 ∝ 1/w",
     ["메모리 2배 → 오차 1/2. 단 희귀 항목은 메모리를 늘려도 상대오차가 수십~수백 %"]),
    ("<b>HyperLogLog — 제곱근</b>: 오차 ∝ 1/√m",
     [f"4KB에서 이미 오차 약 1%, 하지만 이를 0.25%로 줄이려면 64KB (16배)"]),
    ("<b>정확값 대비</b>",
     [f"Bloom: 메모리 1/{bset.mem_bytes / bf_row.mem_bytes:.0f}의 대가로 FPR {pct(bf_row.value)}",
      f"HLL: 메모리 1/{hset.mem_bytes / hl_row.mem_bytes:.0f}의 대가로 오차 {pct(abs(hl_row.value))}",
      f"CMS: 메모리 1/{cdict.mem_bytes / cm_row.mem_bytes:.0f}의 대가로 인기 영화 오차 {pct(cmain.head_rel_err, 0)} → 이 데이터에서는 가장 불리한 거래"])])
qa("Q2. 파라미터 증가가 항상 성능 향상으로 이어졌는가?",
   "아니다. '메모리 크기' 파라미터(m, w, p)는 정확도를 높였지만, '해시 개수' 파라미터(k, d)는 최적점이 있었고 시간 비용은 항상 늘었다.",
   [("<b>Bloom k 증가 → U자형</b>",
     [f"m/n=4에서 k=3 → 12로 늘리자 FPR {pct(bget(4, 3).fpr)} → {pct(bget(4, 12).fpr)}, 100만 건 삽입 시간 {bget(4, 3).insert_sec:.2f}s → {bget(4, 12).insert_sec:.2f}s",
      "k가 크면 원소당 더 많은 비트를 켜서 배열이 빨리 포화"]),
    ("<b>CMS d 증가 (고정 메모리)</b> → 오히려 악화",
     [f"8KB에서 d=1 → 32: 평균 절대오차 {fixed.mean_abs_err.iloc[0]:,.0f} → {fixed.mean_abs_err.iloc[-1]:,.0f}건, 시간 {fixed.update_sec.iloc[-1] / fixed.update_sec.iloc[0]:.1f}배",
      "d를 늘리면 행마다 w가 줄어 충돌이 급증 — 최소값을 여러 번 취하는 이득보다 손해가 큼"]),
    ("<b>크기 파라미터도 수확 체감</b>",
     [f"HLL p=12 → 16: 메모리 16배, 오차는 {pct(hget('user_days', 12).mean_abs_rel_err)} → {pct(hget('user_days', 16).mean_abs_rel_err)}",
      f"CMS w가 고유 키 수(3,706)를 넘으면 정확값 dict와 메모리가 비슷해져 스케치를 쓸 이유가 사라짐"]),
    "결론: 이론식(최적 k = (m/n)·ln2, w = e/ε, d = ln(1/δ), 오차 1.04/√m)으로 목표 정확도에 필요한 최소값을 정하는 것이 맞다"])
qa("Q3. 어떤 알고리즘이 가장 실용적이라고 판단되는가?",
   "HyperLogLog. 가장 적은 메모리로 가장 안정적인 정확도를 냈고, 튜닝할 파라미터가 하나뿐이다.",
   [f"4KB 고정 메모리로 세 가지 대상(6천 ~ 2만 고유값) 모두 오차 약 1% (set 대비 메모리 1/{hset.mem_bytes / hl_row.mem_bytes:.0f})",
    "오차가 데이터 분포·카디널리티와 무관하게 1.04/√m으로 예측 가능 (CMS처럼 긴 꼬리 분포에 흔들리지 않음)",
    "스케치 중 처리 속도가 가장 빠르고(O(1) 갱신), 레지스터별 max로 병합 가능 → 서버·일자별로 나눠 계산 후 합산 가능",
    "Bloom Filter도 실용성이 높음 (이론과 실측 FPR이 거의 정확히 일치해 설계가 쉬움). CMS는 heavy hitter 같은 좁은 용도에 한정"])
qa("Q4. 실제 서비스 로그 분석에 적용한다면 어떤 알고리즘을 선택할 것인가?",
   "질문 유형별로 고르되, 하나만 고른다면 HyperLogLog를 기본으로 하고 Top-K에는 CMS를 함께 쓴다.",
   [("<b>'몇 명이 왔나?' (DAU, UV, 고유 IP 수) → HyperLogLog</b>",
     ["일자·페이지·지역별로 수천 개 카운터를 둬도 개당 수 KB, 일별 HLL을 병합해 주간·월간 UV 계산 (Redis PFADD/PFCOUNT)"]),
    ("<b>'본 적 있나?' (중복 이벤트 제거, 크롤러 URL, 차단 목록) → Bloom Filter</b>",
     ["거짓 음성이 없으므로 'Bloom에 없음 → DB 조회 생략'처럼 비싼 조회 앞의 필터로 안전"]),
    ("<b>'무엇이 가장 많나?' (인기 상품, 트래픽 급증 IP, DDoS 탐지) → Count-Min Sketch + Top-K 힙</b>",
     ["인기 항목 오차는 작으므로 heavy hitter 용도로만 사용, 희귀 항목의 정확한 수는 별도 배치 집계"]),
    "공통: 로그 규모가 작으면(고유 키 수만 개) 정확한 집계가 더 단순하고 정확함 — 스케치는 고유 키가 메모리를 넘을 때 선택"])

# ── 11. 결론 ──
h1("11. 결론")
bl([("<b>구현</b>: 3종 모두 직접 구현, 실측 오차가 이론식(FPR 공식, εN 한계, 1.04/√m)과 일치함을 확인", []),
    (f"<b>메모리</b>: 정확값 대비 1/{cdict.mem_bytes / cm_row.mem_bytes:.0f} ~ 1/{hset.mem_bytes / hl_row.mem_bytes:.0f}. Bloom·HLL은 오차 1% 내외, CMS는 인기 항목에서만 신뢰 가능", []),
    ("<b>파라미터</b>: 크기(m, w, p)는 수확 체감, 해시 개수(k, d)는 최적점 존재 → 이론식 기반 설계가 핵심", []),
    ("<b>한계</b>",
     ["순수 Python 구현이라 절대 속도는 C 내장 자료구조(set/dict)보다 느림",
      "ratings.dat은 사용자 순으로 정렬된 파일 → 실제 시간 순 스트림과 순서가 다름 (세 알고리즘 결과는 순서와 무관)",
      "영화 수가 3,706개로 적어 CMS의 메모리 이점이 작게 나타남",
      "HLL 파라미터 실험은 seed별로 같은 해시값을 p가 다른 HLL에 공유 (각 HLL 계산 자체는 독립 실행과 동일)"])])
keep()

SimpleDocTemplate(str(ROOT / "report4.pdf"), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                  topMargin=1.6 * cm, bottomMargin=1.6 * cm, title="과제4 스트리밍 알고리즘 비교").build(story)
print("report4.pdf written")
