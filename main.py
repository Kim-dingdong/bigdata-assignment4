"""[과제4] 스트리밍 알고리즘 3종(Bloom Filter, Count-Min Sketch, HyperLogLog) 구현 및 비교 실험.

데이터: MovieLens 1M ratings.dat (UserID::MovieID::Rating::Timestamp, 1,000,209줄)
모든 알고리즘은 파일을 한 줄씩 읽는 스트림 위에서 동작한다 (전체 데이터를 메모리에 올리지 않음).
실행: python main.py  →  results/*.csv, figures/*.png
"""
import math
import random
import time
import tracemalloc
from array import array
from collections import Counter
from hashlib import blake2b
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["font.family"] = ["DejaVu Sans", "Malgun Gothic"]  # 로그축 마이너스 기호는 DejaVu, 한글은 Malgun 대체
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "ml-1m" / "ratings.dat"
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
MASK64 = (1 << 64) - 1


# ─────────────────────────── 공통: 스트림 & 해시 ───────────────────────────
def download():
    """ml-1m.zip 내려받아 data/에 압축 해제 (grouplens 인증서 체인 문제로 certifi 번들 사용)."""
    import io, ssl, urllib.request, zipfile, certifi  # noqa: E401
    ctx = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen("https://files.grouplens.org/datasets/movielens/ml-1m.zip", context=ctx) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(ROOT / "data")


def stream(path=DATA):
    """한 줄씩 읽어 (user, movie, rating, ts) bytes 튜플을 내보내는 제너레이터."""
    with open(path, "rb") as f:
        for line in f:
            yield line.rstrip().split(b"::")


def h64(key: bytes, salt: bytes) -> int:
    """seed(salt)별로 독립적인 64비트 해시 (BLAKE2b)."""
    return int.from_bytes(blake2b(key, digest_size=8, salt=salt).digest(), "little")


def make_salt(seed: int) -> bytes:
    return seed.to_bytes(16, "little")


# ─────────────────────────── 알고리즘 1: Bloom Filter ───────────────────────────
class BloomFilter:
    """m비트 배열 + k개 해시. Kirsch–Mitzenmacher 이중 해싱: g_i(x) = h1 + i·h2 (mod m)."""

    def __init__(self, m: int, k: int, seed: int = 0):
        self.m, self.k, self.salt = m, k, make_salt(seed)
        self.bits = bytearray((m + 7) // 8)

    def _idx(self, key):
        h = h64(key, self.salt)
        a, b = h & 0xFFFFFFFF, (h >> 32) | 1
        return [(a + i * b) % self.m for i in range(self.k)]

    def add(self, key):
        for i in self._idx(key):
            self.bits[i >> 3] |= 1 << (i & 7)

    def __contains__(self, key):
        return all(self.bits[i >> 3] >> (i & 7) & 1 for i in self._idx(key))

    @property
    def nbytes(self):
        return len(self.bits)


def bloom_theory_fpr(m, k, n):
    return (1 - math.exp(-k * n / m)) ** k


# ─────────────────────────── 알고리즘 2: Count-Min Sketch ───────────────────────────
P61 = (1 << 61) - 1  # 메르센 소수


class CountMinSketch:
    """d×w 카운터 행렬. 키를 BLAKE2b로 64비트 x로 만든 뒤 행마다 2-universal 해시
    h_j(x) = ((a_j·x + b_j) mod p) mod w.  (작은 정수 ID에 바로 적용하면 w=2^k일 때 거의 순열이 되어
    충돌이 무작위가 아니게 됨 → 먼저 섞어 줌)
    update: 각 행의 h_j(x) 칸 += c / query: d개 칸의 최솟값 (항상 과대추정, 오차 ≤ εN w.p. 1-δ)."""

    def __init__(self, w: int, d: int, seed: int = 0):
        rng = random.Random(seed)
        self.w, self.d, self.salt = w, d, make_salt(seed)
        self.ab = [(rng.randrange(1, P61), rng.randrange(P61)) for _ in range(d)]
        self.rows = [array("I", bytes(4 * w)) for _ in range(d)]  # uint32 카운터

    def add(self, key: bytes, c: int = 1):
        x, w = h64(key, self.salt), self.w
        for (a, b), row in zip(self.ab, self.rows):
            row[(a * x + b) % P61 % w] += c

    def query(self, key: bytes) -> int:
        x, w = h64(key, self.salt), self.w
        return min(row[(a * x + b) % P61 % w] for (a, b), row in zip(self.ab, self.rows))

    @property
    def nbytes(self):
        return self.w * self.d * 4


# ─────────────────────────── 알고리즘 3: HyperLogLog ───────────────────────────
class HyperLogLog:
    """m = 2^p 레지스터. 64비트 해시의 상위 p비트 → 버킷, 나머지 비트의 선행 0 개수+1(ρ)의 최댓값 저장.
    추정: E = α_m·m² / Σ2^(-M_j), E ≤ 2.5m 이고 빈 레지스터가 있으면 Linear Counting으로 보정."""

    def __init__(self, p: int, seed: int = 0):
        self.p, self.m, self.salt = p, 1 << p, make_salt(seed)
        self.reg = bytearray(self.m)
        self.alpha = {16: 0.673, 32: 0.697, 64: 0.709}.get(self.m, 0.7213 / (1 + 1.079 / self.m))

    def add_hash(self, h: int):
        p = self.p
        j = h >> (64 - p)
        rest = (h << p) & MASK64
        rho = 64 - rest.bit_length() + 1 if rest else 64 - p + 1
        if rho > self.reg[j]:
            self.reg[j] = rho

    def add(self, key: bytes):
        self.add_hash(h64(key, self.salt))

    def count(self) -> float:
        m = self.m
        e = self.alpha * m * m / sum(2.0 ** -r for r in self.reg)
        zeros = self.reg.count(0)
        if e <= 2.5 * m and zeros:
            return m * math.log(m / zeros)  # small-range correction
        return e

    @property
    def nbytes(self):
        return self.m  # 레지스터 1바이트 (6비트 패킹 시 0.75m 바이트까지 축소 가능)


# ─────────────────────────── 자가 검증 ───────────────────────────
def selfcheck():
    rng = random.Random(0)
    keys = [str(rng.random()).encode() for _ in range(20000)]
    bf = BloomFilter(20000 * 10, 7)
    for k in keys:
        bf.add(k)
    assert all(k in bf for k in keys), "Bloom: false negative"
    neg = [str(rng.random() + 2).encode() for _ in range(20000)]
    assert sum(k in bf for k in neg) / len(neg) < 0.02, "Bloom: FPR too high"
    cms, cnt = CountMinSketch(200, 4), Counter()
    for _ in range(50000):
        x = int(rng.paretovariate(1.2))
        cms.add(str(x).encode())
        cnt[x] += 1
    assert all(cms.query(str(x).encode()) >= c for x, c in cnt.items()), "CMS: underestimate"
    hll = HyperLogLog(12)
    for k in keys:
        hll.add(k)
    assert abs(hll.count() / len(keys) - 1) < 0.05, "HLL: error too large"
    print("selfcheck ok")


# ─────────────────────────── 실험 유틸 ───────────────────────────
def timed_pass(update):
    """스트림을 처음부터 끝까지 한 번 돌며 update(rec) 호출. (경과 시간, 레코드 수) 반환."""
    t, n = time.perf_counter(), 0
    for rec in stream():
        update(rec)
        n += 1
    return time.perf_counter() - t, n


def mem_pass(build):
    """tracemalloc으로 build()가 만든 자료구조의 실제 메모리(유지 바이트)를 측정."""
    tracemalloc.start()
    obj = build()
    cur, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del obj
    return cur


def pair_key(r):
    return r[0] + b":" + r[1]


def userday_key(r):
    return r[0] + b"@" + str(int(r[3]) // 86400).encode()


# ─────────────────────────── 0. 데이터 통계 & Ground Truth ───────────────────────────
def ground_truth():
    pairs, users, movies, userdays = set(), set(), Counter(), set()
    for r in stream():
        pairs.add(pair_key(r))
        users.add(r[0])
        movies[int(r[1])] += 1
        userdays.add(userday_key(r))
    return pairs, users, movies, userdays


def plot_data(movies, users_cnt):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    f = sorted(movies.values(), reverse=True)
    ax[0].loglog(range(1, len(f) + 1), f, lw=1.6)
    ax[0].set(title="영화별 평점 수 (순위-빈도, log-log)", xlabel="영화 순위", ylabel="평점 수")
    ax[1].hist(list(users_cnt.values()), bins=60, log=True, color="#4c72b0")
    ax[1].set(title="사용자별 평점 수 분포", xlabel="사용자 1명의 평점 수", ylabel="사용자 수 (log)")
    fig.tight_layout()
    fig.savefig(FIG / "01_data.png", dpi=150)
    plt.close(fig)


# ─────────────────────────── 1. Bloom Filter 실험 ───────────────────────────
def run_bloom(pairs, movies, n):
    rng = random.Random(42)
    movie_ids = list(movies)
    negatives = []
    while len(negatives) < 100_000:  # 실제로 평가하지 않은 (user, movie) 쌍 = 음성 질의
        key = f"{rng.randint(1, 6040)}:{rng.choice(movie_ids)}".encode()
        if key not in pairs:
            negatives.append(key)

    rows = []
    for bpe in [2, 4, 6, 8, 10, 12, 16]:          # bits per element (m/n)
        for k in [1, 2, 3, 4, 5, 6, 7, 8, 10, 12]:
            if bpe in (6, 10, 12) and k not in (1, 2, 4, 7, 10):
                continue  # ponytail: 중간 bpe는 일부 k만, 전체 격자는 실행시간만 늘고 추세는 동일
            bf = BloomFilter(bpe * n, k)
            t_ins, _ = timed_pass(lambda r: bf.add(pair_key(r)))
            t = time.perf_counter()
            fp = sum(key in bf for key in negatives)
            t_q = time.perf_counter() - t
            rows.append(dict(bits_per_elem=bpe, k=k, m_bits=bf.m, mem_bytes=bf.nbytes,
                             fpr=fp / len(negatives), fpr_theory=bloom_theory_fpr(bf.m, k, n),
                             insert_sec=t_ins, query_us=t_q / len(negatives) * 1e6))
            print(f"  bloom bpe={bpe:2d} k={k:2d} fpr={rows[-1]['fpr']:.5f} t={t_ins:.1f}s")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "bloom_sweep.csv", index=False)

    # 거짓 음성 검사 (기본 설정): 삽입한 100만 쌍 전부 질의
    bf = BloomFilter(10 * n, 7)
    for r in stream():
        bf.add(pair_key(r))
    fn = sum(key not in bf for key in pairs)
    return df, negatives, fn


def plot_bloom(df, n):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    for k in [1, 2, 4, 7, 10]:
        s = df[df.k == k]
        ax[0].semilogy(s.bits_per_elem, s.fpr.clip(lower=1e-6), "o-", label=f"k={k}")
    xs = [2, 4, 6, 8, 10, 12, 16]
    ax[0].semilogy(xs, [bloom_theory_fpr(b * n, max(1, round(b * math.log(2))), n) for b in xs],
                   "k--", lw=1, label="이론(최적 k)")
    ax[0].set(title="Bloom: 비트 수 증가 → FPR 지수적 감소", xlabel="원소당 비트 수 (m/n)", ylabel="False Positive Rate (log)")
    ax[0].legend(fontsize=8, ncol=2)
    ax1b = ax[1].twinx()
    for bpe, c in [(4, "#c44e52"), (8, "#4c72b0"), (16, "#55a868")]:
        s = df[df.bits_per_elem == bpe]
        ax[1].semilogy(s.k, s.fpr.clip(lower=1e-6), "o-", color=c, label=f"m/n={bpe} FPR")
        kopt = bpe * math.log(2)
        ax[1].axvline(kopt, color=c, ls=":", lw=1)
    s = df[df.bits_per_elem == 8]
    ax1b.plot(s.k, s.insert_sec, "s--", color="gray", label="삽입 시간(m/n=8)")
    ax1b.set_ylabel("100만 건 삽입 시간 (초)")
    ax[1].set(title="Bloom: k는 최적점(점선 = (m/n)·ln2)이 존재", xlabel="해시 함수 개수 k", ylabel="FPR (log)")
    h1, l1 = ax[1].get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, fontsize=8, loc="upper center")
    fig.tight_layout()
    fig.savefig(FIG / "02_bloom.png", dpi=150)
    plt.close(fig)


# ─────────────────────────── 2. Count-Min Sketch 실험 ───────────────────────────
def cms_metrics(cms, movies, n):
    true_top = [x for x, _ in movies.most_common(100)]
    est = {x: cms.query(str(x).encode()) for x in movies}
    err = {x: est[x] - c for x, c in movies.items()}
    rel = {x: err[x] / c for x, c in movies.items()}
    order = sorted(movies, key=movies.get)
    tail = order[: len(order) // 2]  # 빈도 하위 50% 영화
    est_top10 = sorted(est, key=est.get, reverse=True)[:10]
    eps = math.e / cms.w
    return dict(mean_abs_err=sum(err.values()) / len(err), max_abs_err=max(err.values()),
                mean_rel_err=sum(rel.values()) / len(rel),
                head_rel_err=sum(rel[x] for x in true_top) / 100,
                tail_rel_err=sum(rel[x] for x in tail) / len(tail),
                top10_recall=len(set(est_top10) & set(true_top[:10])) / 10,
                within_eps_bound=sum(e <= eps * n for e in err.values()) / len(err),
                underestimates=sum(e < 0 for e in err.values()))


def run_cms(movies, n):
    rows = []
    configs = [(w, d) for w in [32, 64, 128, 256, 512, 1024, 2048, 4096, 8192] for d in [1, 2, 3, 4, 5, 6]]
    configs += [(w, 2048 // w) for w in [128, 256]] + [(64, 32), (128, 8)]  # 고정 메모리(2048 칸) 비교용
    for w, d in dict.fromkeys(configs):
        cms = CountMinSketch(w, d, seed=1)
        t, _ = timed_pass(lambda r: cms.add(r[1]))
        rows.append(dict(w=w, d=d, counters=w * d, mem_bytes=cms.nbytes, update_sec=t, **cms_metrics(cms, movies, n)))
        print(f"  cms w={w:4d} d={d:2d} mae={rows[-1]['mean_abs_err']:.1f} t={t:.1f}s")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "cms_sweep.csv", index=False)
    return df


def plot_cms(df):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
    g = df[df.d <= 6].pivot(index="d", columns="w", values="mean_rel_err")
    im = ax[0].imshow(g.clip(lower=1e-3).values, cmap="viridis_r", aspect="auto", norm=matplotlib.colors.LogNorm())
    ax[0].set_xticks(range(len(g.columns)), g.columns, rotation=45)
    ax[0].set_yticks(range(len(g.index)), g.index)
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            v = g.values[i, j]
            ax[0].text(j, i, f"{v:.2f}" if v < 10 else f"{v:.0f}", ha="center", va="center", fontsize=7,
                       color="white" if v > 1 else "black")
    ax[0].set(title="평균 상대오차 (width × depth)", xlabel="width w", ylabel="depth d")
    fig.colorbar(im, ax=ax[0])
    for d in [1, 2, 4, 6]:
        s = df[df.d == d].sort_values("mem_bytes")
        ax[1].loglog(s.mem_bytes / 1024, s.mean_abs_err, "o-", label=f"d={d}")
    ax[1].set_yscale("symlog", linthresh=1)  # 오차 0(w > 고유 영화 수)까지 표시
    ax[1].set(title="메모리 vs 평균 절대오차", xlabel="스케치 크기 (KB)", ylabel="평균 절대오차 (건, symlog)")
    ax[1].legend(fontsize=8)
    s = df[df.counters == 2048].sort_values("d")
    ax[2].plot(s.d, s.mean_abs_err, "o-", label="평균 절대오차")
    ax[2].set_xscale("log", base=2)
    ax2 = ax[2].twinx()
    ax2.plot(s.d, s.update_sec, "s--", color="gray", label="갱신 시간(초)")
    ax[2].set(title="고정 메모리(2048칸=8KB)에서 d 증가", xlabel="depth d (w = 2048/d)", ylabel="평균 절대오차")
    ax2.set_ylabel("100만 건 처리 시간 (초)")
    h1, l1 = ax[2].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[2].legend(h1 + h2, l1 + l2, fontsize=8, loc="upper center")
    fig.tight_layout()
    fig.savefig(FIG / "03_cms.png", dpi=150)
    plt.close(fig)


def plot_cms_headtail(df):
    s = df[(df.d == 4) & (df.w <= 4096)].sort_values("w")  # w=8192는 오차 0 → log축 생략
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.loglog(s.w, s.head_rel_err, "o-", label="인기 상위 100편")
    ax.loglog(s.w, s.tail_rel_err, "o-", label="빈도 하위 50% 영화")
    ax.loglog(s.w, s.mean_rel_err, "o--", color="gray", label="전체 평균")
    ax.set(title="CMS 상대오차: 인기(head) vs 비인기(tail) 항목 (d=4)", xlabel="width w", ylabel="평균 상대오차 (log)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "04_cms_headtail.png", dpi=150)
    plt.close(fig)


# ─────────────────────────── 3. HyperLogLog 실험 ───────────────────────────
TARGETS = {"users": lambda r: r[0], "movies": lambda r: r[1], "user_days": userday_key}


def run_hll(truth):
    """seed마다 스트림 1회. 같은 해시값을 p가 다른 HLL들에 동시에 넣어(add_hash) 패스 수를 줄임."""
    ps, rows = [4, 6, 8, 10, 12, 14, 16], []
    for seed in range(5):
        salt = make_salt(100 + seed)
        hlls = {t: [HyperLogLog(p) for p in ps] for t in TARGETS}
        for r in stream():
            for t, keyf in TARGETS.items():
                h = h64(keyf(r), salt)
                for hll in hlls[t]:
                    hll.add_hash(h)
        for t in TARGETS:
            for p, hll in zip(ps, hlls[t]):
                est = hll.count()
                rows.append(dict(target=t, seed=seed, p=p, m=hll.m, mem_bytes=hll.nbytes, true=truth[t],
                                 estimate=est, rel_err=(est - truth[t]) / truth[t]))
        print(f"  hll seed {seed} done")
    raw = pd.DataFrame(rows)
    df = raw.groupby(["target", "p", "m", "mem_bytes", "true"]).agg(
        mean_abs_rel_err=("rel_err", lambda e: e.abs().mean()), std_rel_err=("rel_err", "std"),
        mean_estimate=("estimate", "mean")).reset_index()
    df["theory_std"] = 1.04 / df.m ** 0.5
    raw.to_csv(RES / "hll_raw.csv", index=False)
    df.to_csv(RES / "hll_sweep.csv", index=False)
    return df


def plot_hll(df, trace):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    name = {"users": "사용자 (6,040)", "movies": "영화 (3,706)", "user_days": "사용자-일 (DAU 합)"}
    for t in TARGETS:
        s = df[df.target == t]
        ax[0].loglog(s.m, s.mean_abs_rel_err, "o-", label=name[t].split(" (")[0] + f" ({int(s.true.iloc[0]):,})")
    s = df[df.target == "users"]
    ax[0].loglog(s.m, s.theory_std, "k--", lw=1, label="이론 1.04/√m")
    ax[0].set(title="HLL: 레지스터 수 vs 상대오차 (5 seeds 평균)", xlabel="레지스터 수 m = 2^p (= 바이트)",
              ylabel="평균 |상대오차| (log)")
    ax[0].legend(fontsize=8)
    tr = pd.DataFrame(trace, columns=["n", "true", "est"])
    ax[1].plot(tr.n / 1e3, tr.true, "k-", lw=2, label="정확값 (set)")
    ax[1].plot(tr.n / 1e3, tr.est, "o--", color="#dd8452", ms=3, label="HLL p=12 (4KB)")
    ax[1].set(title="스트림 진행에 따른 고유 사용자-일 추정", xlabel="처리한 레코드 수 (천)", ylabel="고유 개수")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "05_hll.png", dpi=150)
    plt.close(fig)


# ─────────────────────────── 4. 기본 설정 종합 비교 (정확도·메모리·시간) ───────────────────────────
def run_main(pairs, movies, userdays, negatives, n):
    out, trace = [], []
    t_base, _ = timed_pass(lambda r: None)  # 파일 읽기 + 파싱만

    def row(alg, task, kind, sec, mem, acc_name, acc):
        out.append(dict(algorithm=alg, task=task, kind=kind, total_sec=sec, algo_sec=max(sec - t_base, 0),
                        throughput=n / sec, mem_bytes=mem, metric=acc_name, value=acc))

    # Bloom (m/n=10, k=7)
    bf = BloomFilter(10 * n, 7)
    sec, _ = timed_pass(lambda r: bf.add(pair_key(r)))
    row("Bloom Filter", "(user,movie) 포함 여부", "sketch", sec, mem_pass(lambda: BloomFilter(10 * n, 7)),
        "FPR", sum(k in bf for k in negatives) / len(negatives))
    s = set()
    sec, _ = timed_pass(lambda r: s.add(pair_key(r)))
    row("Python set", "(user,movie) 포함 여부", "exact", sec, mem_pass(lambda: {pair_key(r) for r in stream()}), "FPR", 0.0)

    # CMS (ε=0.01 → w=⌈e/ε⌉=272, δ=0.01 → d=⌈ln(1/δ)⌉=5)
    cms = CountMinSketch(272, 5, seed=1)
    sec, _ = timed_pass(lambda r: cms.add(r[1]))
    m = cms_metrics(cms, movies, n)
    pd.Series(m).to_csv(RES / "cms_main.csv", header=["value"])
    row("Count-Min Sketch", "영화별 평점 수", "sketch", sec, mem_pass(lambda: CountMinSketch(272, 5)),
        "평균 상대오차", m["mean_rel_err"])
    c = Counter()

    def inc(r):
        c[int(r[1])] += 1
    sec, _ = timed_pass(inc)

    def build_counter():
        cc = Counter()
        for r in stream():
            cc[int(r[1])] += 1
        return cc
    row("dict(Counter)", "영화별 평점 수", "exact", sec, mem_pass(build_counter), "평균 상대오차", 0.0)

    # HLL (p=12) — 고유 사용자-일 수, 5만 건마다 추정값 기록
    hll, seen, i = HyperLogLog(12, seed=7), set(), 0
    t = time.perf_counter()
    for r in stream():
        hll.add(userday_key(r))
        i += 1
    sec = time.perf_counter() - t
    hll2 = HyperLogLog(12, seed=7)
    for j, r in enumerate(stream(), 1):  # 추적용 별도 패스 (시간 측정과 분리)
        seen.add(userday_key(r))
        hll2.add(userday_key(r))
        if j % 50_000 == 0 or j == n:
            trace.append((j, len(seen), hll2.count()))
    row("HyperLogLog", "고유 사용자-일 수", "sketch", sec, mem_pass(lambda: HyperLogLog(12)),
        "상대오차", hll.count() / len(userdays) - 1)
    s2 = set()
    sec, _ = timed_pass(lambda r: s2.add(userday_key(r)))
    row("Python set", "고유 사용자-일 수", "exact", sec, mem_pass(lambda: {userday_key(r) for r in stream()}), "상대오차", 0.0)

    df = pd.DataFrame(out)
    df.loc[len(df)] = dict(algorithm="(기준) 읽기+파싱", task="-", kind="base", total_sec=t_base, algo_sec=0,
                           throughput=n / t_base, mem_bytes=0, metric="-", value=0)
    df.to_csv(RES / "main_compare.csv", index=False)
    return df, trace


def plot_main(df):
    d = df[df.kind != "base"].copy()
    d["label"] = d.algorithm + "\n" + d.task.str.replace(" 포함 여부", "").str.replace("영화별 ", "").str.replace("고유 ", "")
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
    col = ["#4c72b0" if k == "sketch" else "#c44e52" for k in d.kind]
    ax[0].barh(d.label, d.mem_bytes / 1024, color=col)
    ax[0].set_xscale("log")
    for y, v in enumerate(d.mem_bytes / 1024):
        ax[0].text(v, y, f" {v:,.1f} KB", va="center", fontsize=8)
    ax[0].set(title="실제 메모리 사용량 (tracemalloc, log)", xlabel="KB", xlim=(1, 2e6))
    ax[0].invert_yaxis()
    ax[1].barh(d.label, d.throughput / 1e3, color=col)
    for y, v in enumerate(d.throughput / 1e3):
        ax[1].text(v, y, f" {v:,.0f}", va="center", fontsize=8)
    base = df[df.kind == "base"].throughput.iloc[0] / 1e3
    ax[1].axvline(base, color="k", ls=":", lw=1)
    ax[1].text(base, len(d) - 0.7, "읽기+파싱만 ", fontsize=8, ha="right")
    ax[1].set(title="초당 처리량 (천 건/초, 파일 읽기 포함)", xlabel="천 records/sec")
    ax[1].invert_yaxis()
    ax[1].set_xlim(0, base * 1.25)
    fig.tight_layout()
    fig.savefig(FIG / "06_main.png", dpi=150)
    plt.close(fig)


# ─────────────────────────── main ───────────────────────────
if __name__ == "__main__":
    if not DATA.exists():
        download()
    selfcheck()
    t0 = time.perf_counter()
    pairs, users, movies, userdays = ground_truth()
    n = sum(movies.values())
    users_cnt = Counter(r[0] for r in stream())
    plot_data(movies, users_cnt)
    stats = dict(records=n, users=len(users), movies=len(movies), user_movie_pairs=len(pairs), user_days=len(userdays),
                 top1_movie_count=movies.most_common(1)[0][1], median_movie_count=sorted(movies.values())[len(movies) // 2],
                 movies_le_10=sum(c <= 10 for c in movies.values()), file_mb=DATA.stat().st_size / 2**20)
    print(stats)

    print("[1] Bloom Filter sweep")
    bloom, negatives, fn = run_bloom(pairs, movies, n)
    stats["bloom_false_negatives"] = fn
    plot_bloom(bloom, n)
    print("[2] Count-Min Sketch sweep")
    plot_cms(cms := run_cms(movies, n))
    plot_cms_headtail(cms)
    print("[3] HyperLogLog sweep")
    hll = run_hll({"users": len(users), "movies": len(movies), "user_days": len(userdays)})
    print("[4] main comparison")
    main_df, trace = run_main(pairs, movies, userdays, negatives, n)
    plot_hll(hll, trace)
    plot_main(main_df)
    stats["total_runtime_sec"] = time.perf_counter() - t0
    pd.Series(stats).to_csv(RES / "data_stats.csv", header=["value"])
    print(main_df.to_string())
    print(f"done in {stats['total_runtime_sec']:.0f}s")
