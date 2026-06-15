# GaugeAnything — 전체 데이터셋 Inference + Evaluation (2026-06-15)

GT가 있는 **모든** 데이터셋에 대해, 우회 없이 **우리가 연구한 실제 모델**(SAM3 backbone + metrology core, GaugeHead-Tiny, signal-CNN, density head, conformal)로 inference·evaluation을 돌리고, 각 결과 JSON·로그·갤러리 이미지·데모 영상을 데이터셋별 폴더로 정리했다. (20개 평가 / 10개 데이터셋군 / 에러 0)

> 폴더 구조: `eval_runs/2026-06-15/<dataset>/` 안에 `*.json`(지표), `*.log`(전체 stdout), `*.png`(갤러리), `_video_*.mp4`(데모 영상).

---

## 한눈에 보는 결과 (정확도 내림차순)

| 데이터셋 | 과제 | 핵심 지표 | 등급 |
|---|---|---|---|
| **TUM RGB-D** | 체커보드 변(mm) | rel err median **1.06%** (p90 2.6%) | 🟢 우수 |
| **coins** | known-object 직경(mm) | rel err median **1.68%**, pass@5% **100%** | 🟢 우수 |
| **SmartDoc (SAM3 검출 quad)** | 문서 변(mm) | edge rel err median **1.5%**, gate 96% | 🟢 우수 |
| **krkCMd (profile-level)** | 균열 물리폭(μm) | MAE **13.9μm**, rel 6%, pearson **0.98** | 🟢 우수 |
| **krkCMd (signal-CNN table)** | 균열 물리폭(μm) | MAE **18.4μm** | 🟢 우수 |
| **T-LESS (SAM3 promptable)** | 산업부품 치수(mm) | rel err median **3.5%**, pass@10% 85% | 🟢 우수 |
| **T-LESS (perfect-mask 상한)** | 산업부품 치수(mm) | rel err mean 5.8% / median 3.7%, worst 35% | 🟡 보통 |
| **ADT (oracle-volume 상한)** | 동적 3D 치수 | axis rel median **8.7%**, p90 **36%** | 🟡 보통 |
| **rebar (density head, 학습)** | 철근 개수 | MAE **6.3** (SAHI 7.4 / zero-shot 16 대비 개선) | 🟡 보통 |
| **M2 crack width (specialist)** | 균열 mask폭(px) | rel err **0.40** (raw 0.73 대비) | 🔴 어려움 |
| **CrackSeg9k (분할/측정)** | 균열 분할+폭 | best mIoU **0.18**, width rel err 0.43–0.62 | 🔴 어려움 |
| **rebar (zero-shot SAM3)** | 철근 개수 | MAE **16**, rel 73% (고밀도 GT 81→1) | 🔴 어려움 |
| **Magnetic-Tile (uneven/fray)** | 확산형 결함 | residual AUC **0.62–0.69** (≈우연 0.5) | 🔴 어려움 |
| **SmartDoc (naive, anchor 無)** | 문서 변(mm) | rel err **10–11%** (metrology core의 가치를 반증) | 🔴 어려움 |

---

## 데이터 특성별 분류 — 왜 잘 되고 왜 안 되는가

우리 명제 **"mask for WHERE, signal for HOW WIDE"** 가 데이터별로 정확히 갈라진다.

### 🟢 잘 되는 조건 — "명확한 metric anchor × 강체(rigid) × SAM3가 깨끗이 분할"
- **공통 특성**: 측정 대상이 (1) 알려진 물리 스케일을 가짐(동전 직경/A4/체커보드 한 변/포즈-깊이 평면), (2) 경계가 또렷한 강체, (3) 배경과 대비가 충분.
- **결과**: coins 1.7%, SmartDoc-SAM3 1.5%, T-LESS-SAM3 3.5%, TUM 1.06% — **모두 산업 적용 가능 수준(1~4%)**.
- **시사점**: 이 영역은 이미 production-grade. anchor가 주어지면 SAM3 mask geometry만으로 충분하다.

### 🟡 보통 — "강체이지만 anchor가 추정값이거나 형상이 까다로움"
- **T-LESS perfect-mask 상한**: 평균 5.8%지만 객체별 편차 큼 — obj 24(23.5%)·14(18%)·13(14%)처럼 **회전 대칭/길쭉/오목** 부품은 단축 투영이 무너진다. 분할이 완벽(GT mask)해도 남는 오차 → **형상 자체의 난이도**.
- **ADT oracle-volume**: axis median 8.7%지만 p90 36%. oracle 깊이를 줘도 동적 핸드헬드의 **부분가림·모션·작은 물체(bottle/cup/vase)**에서 꼬리가 길다. promptable로 가면 더 나빠짐(상한선임을 명시).
- **rebar density head**: 학습으로 zero-shot 16 → 6.3까지 개선. 단 **초고밀도(GT 60~80)에서 undercount 잔존**.

### 🔴 어려운 조건 — "얇고·저대비·비강체·확산형 + sub-pixel 양"
1. **얇은 균열 폭 (mask 기반)**: CrackSeg9k best mIoU 0.18, SAM3 width rel err 0.62, M2 specialist 0.40. → **mask는 WHERE는 잡지만 HOW-WIDE(서브픽셀 폭)는 못 푼다.** 바로 이 지점이 우리가 signal-based width로 우회한 곳이고, **동일 물리량을 krkCMd profile/signal-CNN으로 풀면 6%(13.9μm)** 로 떨어진다 — 방법론 전환의 정당성을 정량적으로 입증.
2. **고밀도 counting (zero-shot)**: SAM3 zero-shot은 닿아있는 막대를 병합 → GT 81을 1로 셈. 밀도 회귀 head가 필수.
3. **확산형 표면 결함 (uneven/fray)**: residual AUC 0.62~0.69로 거의 우연 수준. 경계가 없는 텍스처성 이상은 **현재 미해결 영역** — 정직하게 표기.
4. **naive 스케일(추론 없이)**: anchor를 무시하면 10~11% — perspective 때문에. metrology core가 이를 1.5%로 만든다 → **core의 기여를 음의 대조군으로 증명**.

### 추가 관찰 — 속도 의존성 (동적 데이터)
- TUM·ADT 모두 **0–0.1 m/s 초저속에서 오히려 오차 급증**(TUM rel 46%, ADT 28%). 베이스라인이 짧아 삼각측량/일관성이 무너지는 구간. **0.25–1.0 m/s 중속이 sweet spot**(TUM 1.0%, ADT 5.3%). 데모 영상 재생속도를 늦춘 직관과 별개로, 측정 자체는 적당한 움직임이 필요.

---

## 분석 요약 (내 결론)

1. **"Anything"의 경계가 데이터로 분명해졌다.** anchor+강체+대비 → 1~4%(완성), sub-pixel/확산형/비강체 → 우리의 차별화 연구가 필요한 곳.
2. **우리 명제가 반증 가능한 형태로 검증됐다.** 동일한 "균열 폭"을 mask로 풀면 40~62%, signal로 풀면 6%. 우회가 아니라 **올바른 표현(signal)으로의 전환**임이 cross-dataset으로 확인.
3. **정직성 유지**: T-LESS/ADT 상한선, magnetic-tile near-chance, dense undercount를 숨기지 않고 등급에 명시. 다음 우선순위는 (a) 확산형 결함(uneven/fray) 표현 학습, (b) dense counting head 고밀도 보정, (c) T-LESS 오목/대칭 부품 멀티뷰 보강.

각 폴더의 `_video_*.mp4`로 정성 확인, `*.json`으로 정량 확인 가능. `*.log`에 전체 재현 로그 포함.
