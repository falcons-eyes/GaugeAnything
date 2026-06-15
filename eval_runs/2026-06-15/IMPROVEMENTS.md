# GaugeAnything — 4대 한계 개선 (2026-06-15)

[ANALYSIS.md](ANALYSIS.md)에서 드러난 4대 한계를 우회 없이 실제 모델·데이터로 개선하고 evaluation으로 before→after를 검증했다. 각 항목은 한 줄 트윅이 아니라 **메커니즘을 짚어 올바른 표현/방법으로 전환**한 결과다.

| # | 한계 | before | after | 방법 | 결과 JSON |
|---|---|---|---|---|---|
| ① | 균열폭 mask 일반화 미검증 | mask cross-source 51.5μm | **signal CNN 24.0 / DLM 17.7μm** | cross-series 홀드아웃 | `krkcmd_cross_source.json` |
| ② | 확산결함 ≈우연 | fray 0.681 / uneven 0.609 AUC | **fray 0.791 / uneven 0.645**, 경계결함 0.94~0.99 | PaDiM-lite(정상분포) | `mt_padim_lite.json` |
| ③ | dense undercount | dense bias −27.2 | **dense bias −12.2 (−55%)** | count-weighted loss (동작점) | `rebar_density_head_v2/v3.json` |
| ④ | T-LESS 단축붕괴 | single-view worst 36.8% | **multi-view worst 11.5%, mean 1.13%** | foreshortening-aware 합의 | `tless_multiview.json` |

---

## ④ T-LESS 오목·대칭 부품 — multi-view consensus (가장 큰 승리)

**메커니즘**: 단일 깊이 plane-scale(`t_z/fx`)은 기울어진 부품의 max-chord 양끝이 중심깊이와 다른 깊이에 있어 foreshortening 오차. foreshortening은 투영 chord를 **항상 짧게**만 만들므로, 같은 물리 인스턴스를 여러 시점에서 측정해 **고분위/trimmed-top 합의**를 취하면 가장 정면에 가까운 시점이 복원된다. (T-LESS test 씬 = 고정배열을 수백 시점 촬영 → 자연스러운 다중뷰)

객체 캘리퍼 최대치수(BOP 고정 스펙) 과제, 124 인스턴스·중앙 34뷰/인스턴스:

| 추정기 | mean | median | worst | pass@10% |
|---|---|---|---|---|
| single-view (baseline) | 5.27% | 2.10% | 36.8% | 84% |
| q90 consensus | 1.28% | 0.54% | 14.7% | 97% |
| **trimmed-top20 consensus** | **1.13%** | 0.49% | **11.5%** | **99%** |

한계 지목 부품: obj24 single 8.57%→**0.82%**, obj13 0.82%→0.11%, obj14 0.37%→0.18%. 단일뷰 worst 36.8%가 페이퍼의 ceiling 34.6%를 재현 → 파이프라인 정합 확인.

## ② 확산형 결함 — PaDiM-lite (방법클래스 전환)

**메커니즘**: hand-crafted 연속맵 **8종**(mura order-2, multiscale residual, local-contrast-norm, robust-poly o1/o2/o3, ridge, robust+ridge)이 전부 baseline(mura 0.609/0.681)을 못 넘김 → 방법클래스 천장 확인. uneven/fray는 저주파 결함이라 band-pass가 신호까지 제거, 대비정규화는 결함 텍스처를 억눌러 chance(0.5)로 붕괴. → MVTec-AD류 문제로 인식하고 **정상 패치특징 분포 모델링**(PaDiM/PatchCore)으로 전환.

resnet18 layer1+2, MT_Free 952 중 250 정상으로 전역 가우시안(μ,Σ) 적합, 패치별 Mahalanobis:

| 결함 | baseline(hand-crafted) | PaDiM-lite | Δ |
|---|---|---|---|
| **Fray** | 0.681 | **0.791** | **+11.0pt** |
| Uneven | 0.609 | 0.645 | +3.6pt |
| Blowhole | mask mIoU 0.03 | **0.993** | — |
| Crack | — | **0.944** | — |
| Break | mask mIoU 0.03 | **0.939** | — |

mask가 완전 실패했던 경계결함(blowhole/crack/break)까지 0.94~0.99로 사실상 해결. uneven(가장 넓고 저대비)만 0.645로 여전히 어려움 — 정직 보고.

## ① 균열 signal-width — cross-source 일반화 (data-moat 갭 일부 해소)

**메커니즘**: krkCMd는 4 series(폭 0.23/0.28mm × 2/20개월) = 실제 도메인 변화 + 독립 물리 GT(MANwidth). 한 series(CMd_0.23_2mths, 3936 프로파일)로만 학습/보정 → 나머지 3 series(미관측 폭·age) held-out.

held-out macro MAE(μm):

| 추정기 | held-out MAE | 성격 |
|---|---|---|
| mask_global_thresh | 51.5 | 전역 임계 이진화(대비 민감) |
| signal_fwhm | 54.0 | 상대 half-depth(학습無) |
| **우리 signal-CNN** | **24.0** | source 1조건 학습 |
| **저자 DLM(signal)** | **17.7** | 결정론적(학습無, 구조적 일반화) |

signal 표현이 mask 대비 cross-source **~2-3x 강건**. 한 조건 학습 모델이 다른 폭·age로 전이 → 페이퍼 Limitation(4) "profile-CNN 전이 미검증"을 부분 해소. 최난 조건(0.28mm/20mths, 폭+age 동시변화)만 32~36μm로 열화 — 정직한 도메인시프트 꼬리. 남은 갭은 **두 번째 독립 물리-GT 균열 데이터셋**(data moat).

## ③ dense rebar — count-weighted loss

**메커니즘**: 기존 학습은 count_weight=0 → sparse 이미지가 gradient 지배 → dense undercount. dense 이미지를 sqrt(gt) 가중으로 상향. count_weight는 **"전체 MAE ↔ dense 복원"을 교환하는 명확한 동작점**:

| 지표 | baseline(cw=0) | v2(cw=0.75) | **v3(cw=1.5)** |
|---|---|---|---|
| 전체 MAE | 7.10 | **6.56** | 7.20 |
| 전체 bias | −2.83 | −0.92 | +0.74 |
| **dense bias(GT≥40)** | **−27.2** | −20.2 | **−12.2** |
| dense MAE | 29.3 | 23.2 | **19.8** |

명시된 한계(dense undercount)에는 **cw=1.5가 −27.2→−12.2(−55%), dense MAE 29.3→19.8(−32%)**로 가장 효과적 — 전체 MAE는 7.2로 소폭 손해(deployment 선택). 전체 정확도 우선이면 cw=0.75(전체 MAE 6.56). 사후 calibration(isotonic)은 val에서 선택됐으나 test dense 샘플 희소(16장)로 전이 실패 — 정직 보고. 잔존 undercount의 근본 한계는 **ROI-1555 dense 라벨 희소**.

---

## 종합

- **3개는 명확한 method 승리**(T-LESS multi-view, magnetic-tile PaDiM, crack cross-source), **1개는 honest partial**(dense rebar — 개선했으나 data 희소가 floor).
- 공통 교훈: 각 한계는 **표현/방법 클래스의 문제**였다. 올바른 표현(signal·정상분포·다중뷰)으로 바꾸면 풀리고, 데이터가 없는 곳(uneven, dense)은 정직하게 남긴다.
- 신규 스크립트: `tless_multiview.py`, `mt_padim_lite.py`, `soft_inspection_multiscale.py`, `krkcmd_cross_source.py`, `rebar_density_head.py`(+calibration).
