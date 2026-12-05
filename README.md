# [과제4] 스트리밍 알고리즘 비교 실험

빅데이터분석 01분반 · 2026-2

```bash
pip install -r requirements.txt   # Python 3.12
python main.py                    # 데이터 자동 다운로드 + 실험 → figures/, results/ (약 4분)
python make_report.py             # report4.pdf 생성 (Windows 맑은 고딕 폰트 사용)
```

- 데이터: MovieLens 1M `ratings.dat` (1,000,209건), 없으면 `main.py`가 `data/`에 자동 다운로드
- 직접 구현 (순수 Python, `main.py`)
  - `BloomFilter`: bytearray 비트 배열 + BLAKE2b 이중 해싱 → (user, movie) 포함 여부
  - `CountMinSketch`: d×w uint32 카운터 + 2-universal 해시 → 영화별 평점 수
  - `HyperLogLog`: 2^p 레지스터 + Linear Counting 보정 → 고유 사용자/영화/사용자-일 수
- Ground Truth: Python set / dict
- 측정: 정확도(FPR, 절대·상대오차, Top-10 재현율), 메모리(tracemalloc), 시간(perf_counter, 처리량)
- 파라미터 실험: Bloom (m/n, k), CMS (w, d, 고정 메모리에서 d), HLL p × 5 seeds
