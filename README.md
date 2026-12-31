# AI Mini Projects

머신러닝과 딥러닝 실습을 위한 미니 프로젝트 모음입니다.

## 프로젝트

- `mini-project-01/`
  - 공유자전거 대여 수요 예측 — 회귀
  - 온라인 쇼핑 구매 여부 예측 — 분류
- `mini-project-02/`
  - CV 객체 탐지 — YOLO
  - NLP 문서 검색 — KLUE-MRC 기반 TF-IDF·BERT·Sentence-BERT 성능 비교
- `mini-project-03/`
  - 은행 고객 문의 자동 분류 — Qwen2.5-0.5B LoRA 파인튜닝

## 실행 환경

미니프로젝트 1·2는 Python 3.11과 `uv`를 사용합니다. 미니프로젝트 3은 별도의 GPU 서버에서 실행하며, 환경은 아래 안내에 적었습니다.

```powershell
uv sync
```

VS Code에서 프로젝트의 `.venv` Python 커널을 선택한 뒤 Notebook을 순서대로 실행합니다.

## NLP 프로젝트 안내

`mini-project-02/code/NLP_BERT_MiniProject_Student.ipynb`는 KLUE-MRC의 질문–문단 데이터를 이용해 문서 검색기를 구현하고, TF-IDF·KLUE BERT·한국어 Sentence-BERT의 Validation 성능을 비교합니다. 최종 검색 방식을 선택한 뒤 보류한 Test 데이터와 오류 사례를 평가합니다. GPT 답변 생성이나 BERT 재학습을 다루는 프로젝트는 아닙니다.

첫 실행 시 데이터와 모델 가중치를 내려받으며, 생성 파일과 임베딩 캐시는 노트북이 정한 작업 폴더의 `data/`, `weights/`, `outputs/` 아래에 저장됩니다. BERT 임베딩 캐시는 현재 임베딩 함수로 앞 입력 4개의 결과를 확인해 일치할 때만 재사용합니다. 함수 결과가 달라졌으면 캐시를 다시 계산합니다.

## SLM 파인튜닝 프로젝트 안내

`mini-project-03/`은 영어로 접수된 은행 고객 문의를 보안 사고, 카드, 금융 거래, 계정 중 한 부서로 배정하는 모델을 개발합니다. Banking77을 네 업무 그룹으로 재구성한 데이터로 Qwen2.5-0.5B-Instruct를 LoRA로 두 차례 학습했습니다. 2차에서는 1차가 놓친 보안 문의를 분석해 학습 레이블 4건을 교정하고 교정한 문항 9건을 추가했습니다.

| 평가 | 보안 누락률 | 일반 문의의 보안 오분류율 | 일반 문의 정확도 |
|---|---:|---:|---:|
| 업무 기준 | 6% 이하 | 1.2% 이하 | 97% 이상 |
| 원본 모델 (검증) | 8.33% | 72.06% | 18.29% |
| 1차 R1_e3 (검증) | 7.64% | 0.87% | 97.23% |
| 2차 R2_e3 (검증) | 4.86% | 0.71% | 97.50% |
| 2차 R2_e3 (독립 테스트) | 3.24% | 1.23% | 96.66% |

최종 후보 R2_e3은 검증에서 모든 기준을 충족했지만, 독립 테스트에서 보안 오분류율과 일반 문의 정확도가 기준에 조금 못 미쳐 **도입을 보류**했습니다. 학습 중 최대 GPU 할당량은 9.349GiB로 제약 조건인 13GiB 이하를 지켰습니다.

- [실습 노트북](mini-project-03/code/SLM_Qwen_MiniProject.ipynb)
- [데이터 분석](mini-project-03/docs/01_slm_data_analysis.md): 분포, 검수, 1·2차 학습 데이터 구성
- [모델 분석](mini-project-03/docs/01_slm_model_analysis.md): 원본·1차·2차 비교, 오류 분석, 독립 테스트
- [ADR](mini-project-03/docs/ADR.md): 핵심 의사결정 네 가지와 근거
- [실험 기록](mini-project-03/results/practice/): 설정, 예측, 지표와 비교 표

실험은 Linux GPU 서버(RTX 4090 24GB, Python 3.12)에서 진행했습니다. 노트북을 다시 실행하려면 과정에서 배포한 공통 코드(`code/_shared/`), 데이터(`data/`)와 `setup.sh`가 필요합니다. 이 파일들과 모델 가중치는 저장소에 포함하지 않았습니다.
