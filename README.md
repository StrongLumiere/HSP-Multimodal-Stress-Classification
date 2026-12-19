# WardCare AI · ECG와 PPG로 추정하는 스트레스 지수

헬스케어 표준프로그래밍(HSP) 기말 프로젝트의 **생체신호 모델 학습** 부분입니다. 60초 동안 측정한 심전도(ECG)와 손목 맥파(PPG)에서 7개 특징을 추출해 같은 구간의 **Baevsky Stress Index(SI)**를 추정합니다.

WESAD 참여자 15명의 683개 구간에서 센서 조합과 회귀 모델을 비교했습니다. 최종 모델은 **ECG + PPG Random Forest**입니다. 각 참여자를 학습에서 한 번씩 제외해 평가한 결과, **MAE 6.2871 · RMSE 11.3980 · R² 0.6531**을 기록했습니다.

[학습된 모델](./ecg_ppg_rf_pipeline.joblib) · [16개 실험 전체 결과](./wesad_si_loso_summary.csv) · [예측 예제](#예측-예제)

> **이 모델은 연속형 SI를 추정하는 회귀 모델입니다.** 예측값을 스트레스 확률이나 진단 기준으로 해석할 수 없습니다. WardCare AI의 가상 병동에서는 점수가 낮거나 신호가 누락돼도 환자의 직접 요청이 계속 표시되도록 설계했습니다.

## 어떤 센서 조합을 선택했나

ECG에 PPG를 추가하자 Random Forest의 RMSE(평균제곱오차의 제곱근)가 19.5680에서 11.3980으로 줄었습니다. 여기에 피부전도(EDA)를 추가하면 평균 절대 오차(MAE)는 0.0105 낮아졌지만, 큰 오차에 더 민감한 RMSE는 0.6387 높아졌습니다. **RMSE가 가장 낮고 결정계수(R²)가 가장 높은** 두 센서 조합을 선택했습니다.

| 센서 | 회귀 모델 | 특징 수 | MAE ↓ | RMSE ↓ | R² ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| ECG | Random Forest | 3 | 12.5429 | 19.5680 | -0.0226 |
| ECG + EDA | Random Forest | 6 | 12.6960 | 19.1201 | 0.0237 |
| ECG + PPG | Ridge | 7 | 8.5223 | 13.6946 | 0.4992 |
| ECG + PPG¹ | Ridge | 6 | 8.3711 | 13.4758 | 0.5150 |
| **ECG + PPG** | Random Forest | 7 | 6.2871 | **11.3980** | **0.6531** |
| ECG + PPG¹ | Random Forest | 6 | 6.3546 | 11.4661 | 0.6489 |
| ECG + PPG + EDA | Random Forest | 10 | **6.2766** | 12.0367 | 0.6131 |

¹ `_pruned` 조건에서는 각 학습 폴드에서 특징 간 절대 상관계수가 0.80 이상인 쌍을 찾아 중복을 줄였습니다. ECG + PPG에서 `ecg_std`를 빼면 Ridge의 MAE는 8.5223에서 8.3711로 낮아졌지만, Random Forest의 MAE는 6.2871에서 6.3546으로 높아졌습니다. 최종 모델에는 7개 특징을 모두 남겼습니다.

### 검증 방법과 해석 범위

[전체 성능표](./wesad_si_loso_summary.csv)는 센서 조합 4가지에 회귀 모델 2종과 특징 제거 여부를 적용한 16개 조건을 담고 있습니다. 위 표에는 그중 7개를 추렸습니다.

- **데이터 구성** · 세 신호의 공통 시간대를 겹치지 않는 60초 구간으로 나눴습니다. 1,442개 중 전환·제외 라벨 536개와 혼합·유효하지 않은 라벨 223개를 제외했습니다. 신호 결측이나 SI 계산 실패 시에는 해당 구간을 제외하며 0으로 채우지 않습니다.
- **피험자 단위 검증** · 한 번에 14명으로 학습하고 남은 1명으로 평가하는 LOSO(Leave-One-Subject-Out)를 15회 반복했습니다. 표준화는 매번 학습 데이터로만 수행했습니다. 참여자 ID, 실험 조건 라벨, 설문 응답은 모델 입력에서 제외했습니다.
- **오차 집계** · 표는 각 참여자가 검증 대상일 때 얻은 예측 683건을 모아 계산한 결과입니다. CSV에서 이 지표에는 `OOF_`가 붙습니다. 참여자별 MAE에 같은 가중치를 주면 최종 조합의 평균은 6.2622, 표준편차는 2.2991입니다. 모델을 선택한 뒤 683개 구간 전체로 다시 학습해 배포했습니다.

**PPG의 기여를 해석할 때 주의할 점이 있습니다.** 입력 특징인 심박수와 RMSSD, 그리고 정답 SI 모두 같은 구간의 맥파에서 구한 박동 간격을 사용합니다. 따라서 이 결과는 맥파 기반 지수를 얼마나 잘 근사하는지 보여 줍니다. 심리적 스트레스나 임상 상태에 대한 독립적인 검증은 수행하지 않았습니다. PPG 단독 실험도 없어 ECG를 더했을 때의 효과는 이 표만으로 판단할 수 없습니다.

## 입력과 계산 과정

모델에 넣는 데이터는 **한 행이 60초 구간 하나인 pandas DataFrame**입니다. 아래 일곱 열을 표준화 전 값으로 넣습니다. 원시 파형을 특징으로 변환하는 단계는 저장된 모델에 포함되지 않습니다.

| 신호 | 입력 열 | 계산 방법 |
| --- | --- | --- |
| 가슴 ECG · 700 Hz | `ecg_mean`, `ecg_std` | 신호의 평균과 표준편차 |
| 가슴 ECG · 700 Hz | `ecg_diff_std` | 인접 샘플 간 차이의 표준편차 |
| 손목 PPG · 64 Hz | `bvp_mean`, `bvp_std` | WESAD의 BVP 신호 평균과 표준편차 |
| 손목 PPG · 64 Hz | `bvp_hr_bpm` | 60을 평균 박동 간격(초)으로 나눈 값 |
| 손목 PPG · 64 Hz | `bvp_rmssd_ms` | 연속한 박동 간격의 차이를 제곱해 평균한 뒤 제곱근을 취한 값(ms) |

`ColumnTransformer`가 ECG와 PPG 열을 나누어 각각 `StandardScaler`를 적용합니다. 두 그룹을 합친 뒤 `RandomForestRegressor`가 SI를 추정합니다. 트리는 300개, 잎 노드의 최소 표본 수는 2개이며 난수 시드는 42입니다.

비교 실험에서는 손목 EDA(4 Hz)의 평균, 표준편차, 초당 변화 기울기를 추가했습니다. 배포 모델은 EDA 없이 동작합니다.

<details>
<summary>맥파로 기준 SI를 계산하는 방법</summary>

손목 BVP에서 최소 25샘플 간격으로 피크를 찾고, 인접 피크의 샘플 차이를 64로 나눠 박동 간격(IBI)을 초 단위로 구했습니다. SI 계산에는 0.3–2.0초 범위의 IBI가 10개 이상 필요하며, 최댓값과 최솟값이 같으면 해당 구간을 제외했습니다.

`SI = AMo / (2 × Mo × MxDMn)`

- `AMo`는 최소 IBI에서 시작하는 50 ms 폭의 히스토그램에서 가장 많은 IBI가 속한 구간의 비율(%)입니다.
- `Mo`는 해당 구간 양쪽 경계의 중점(초)입니다.
- `MxDMn`은 유효 IBI의 최댓값과 최솟값 차이(초)입니다.

</details>

## 예측 예제

[모델 파일](./ecg_ppg_rf_pipeline.joblib)을 내려받고 같은 폴더에서 실행합니다. 아래 값은 입출력을 확인하기 위한 가상 데이터입니다. [joblib은 로드 시 코드를 실행할 수 있으므로](https://scikit-learn.org/stable/model_persistence.html) 출처를 신뢰하는 파일만 사용하세요.

```bash
python -m pip install scikit-learn==1.6.1 joblib==1.6.0 pandas==2.3.3 numpy==2.2.6 scipy==1.15.3
```

```python
import joblib
import pandas as pd

model = joblib.load("ecg_ppg_rf_pipeline.joblib")
sample = pd.DataFrame([{
    "ecg_mean": 0.01,
    "ecg_std": 0.12,
    "ecg_diff_std": 0.02,
    "bvp_mean": 0.0,
    "bvp_std": 30.0,
    "bvp_hr_bpm": 75.0,
    "bvp_rmssd_ms": 45.0,
}])
print(f"SI = {model.predict(sample)[0]:.4f}")
```

Python 3.11.9와 위 패키지 버전에서 확인한 출력은 `SI = 67.7690`입니다. 학습 당시 Python 버전은 3.13.18입니다.

## 데이터와 출처

이 저장소는 학습된 파이프라인과 집계 성능표를 제공합니다. 원시 생체신호, 참여자별 예측 기록, 학습 노트북, 병동 대시보드는 포함하지 않습니다.

- Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., & Van Laerhoven, K. (2018). [Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection](https://doi.org/10.1145/3242969.3242985). ICMI.
- [WESAD 원자료 및 이용 조건](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html) · 연구진은 출처를 밝히는 비상업적 과학 연구에 데이터 사용을 허용합니다.
- [UCI WESAD 데이터 설명](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection) · 센서 구성과 샘플링 주파수를 확인할 수 있습니다.
