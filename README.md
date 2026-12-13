# 3D 관절 좌표를 이용한 하체 운동 3종 분류

옆으로 다리 들기, 맨몸 스쿼트, 전방 런지 분류. 얼굴과 상체를 제외한 하체 10개 관절을 사용했다. 최종 모델은 학습할 때만 각 구간을 50% 확률로 같은 장면의 좌우 반전본과 교체했다.

## 설치와 예측

실험 환경은 Python 3.9.25, PyTorch 2.8.0, CPU. 압축을 풀고 `README.md`와 `requirements.txt`가 있는 폴더에서 실행한다. 관절 좌표와 가중치가 포함돼 있어 원본 영상은 필요 없다.

```console
python -m pip install -r requirements.txt
python experiments/flip50/compare.py
```

## 결과

영상별로 각 구간의 예측 확률을 평균해 가장 높은 동작을 선택했다. 구간은 30프레임씩 15프레임 간격으로 추출해 절반씩 겹친다.

| 모델 (시드 42) | 기존 7편 | 구간 | 추가 6편 | 구간 |
|---|---:|---:|---:|---:|
| 전신 기준 MLP (`baseline`) | 2/7 | 17/63 | 3/6 | 11/22 |
| 하체 MLP (`control`) | 4/7 | 27/63 | 4/6 | 11/22 |
| 하체 MLP + 반전 학습 (`flip50`) | 7/7 | 59/63 | 6/6 | 22/22 |

기존 하체 모델은 직접 촬영한 측면, 사선 스쿼트를 모두 옆으로 다리 들기로 분류했다. 반전 학습 후 측면은 10/10구간, 사선은 8/10구간 정답이었다. 추가 평가에서 왼쪽을 향한 스쿼트는 0/3에서 3/3구간으로 개선됐다.

- 기존 7편의 [동작별 결과](experiments/flip50/results/test_summary.csv), [혼동 행렬](experiments/flip50/results/test_confusion.csv), [하체 모델의 구간별 예측](experiments/flip50/results/test_windows.csv)
- 추가 6편의 [동작별 결과](experiments/flip50/results/holdout/summary.csv), [혼동 행렬](experiments/flip50/results/holdout/confusion.csv), [영상별 예측](experiments/flip50/results/holdout/videos.csv), [구간별 예측](experiments/flip50/results/holdout/windows.csv)

혼동 행렬은 행이 실제 동작, 열이 예측 동작이다. `video`는 영상, `window`는 구간을 뜻한다. `side`는 옆으로 다리 들기, `squat`는 맨몸 스쿼트, `lunge`는 전방 런지다.

## 관절 동작 데모

```console
python scripts/view_motion.py personal_squat_oblique
```

왼쪽은 3D 관절, 오른쪽은 현재 프레임에서 중심이 가장 가까운 구간의 예측 확률이다. 영상 전체 예측은 위쪽에, 틀린 구간은 빨간색으로 표시된다. 다음 예시를 실행하려면 재생 창을 닫는다.

```console
python scripts/view_motion.py wh_squat --model legs
python scripts/view_motion.py wh_squat
python scripts/view_motion.py personal_squat_oblique --frame 75 --save window5.png
```

`wh_squat`는 추가 평가에 쓴 왼쪽 방향 스쿼트다. `--model legs`는 기존 하체 모델, `--model baseline`은 전신 기준 모델이며 생략하면 최종 모델이다. `--list`로 영상 이름을 확인할 수 있다. `--save`는 창을 띄우지 않고 지정한 프레임을 PNG로 저장한다.

## 학습

### 좌우 반전과 몸 기준 정렬

```console
python experiments/flip50/compare.py --train
python experiments/flip50/compare_body.py
```

첫 명령은 학습 9편과 검증 3편의 좌표로 두 하체 모델을 시드 42, 43, 44에서 다시 학습한다. 시드 42로 학습한 가중치와 저장된 가중치를 대조한 후 저장된 모델로 두 평가 세트를 각각 예측한다. 두 번째 명령은 첫 5프레임의 어깨와 골반을 기준으로 방향을 맞추고 반전 학습 유무에 따라 검증 결과를 비교한다.

| 검증 구간 정답 수 (원본 / 반전본, 각각 28구간) | 시드 42 | 시드 43 | 시드 44 |
|---|---:|---:|---:|
| 기존 하체 MLP | 28 / 4 | 28 / 4 | 28 / 4 |
| 반전 학습 | 28 / 28 | 28 / 28 | 28 / 26 |
| 몸 기준 정렬 | 25 / 9 | 25 / 18 | 24 / 10 |
| 몸 기준 정렬 + 반전 학습 | 24 / 26 | 25 / 26 | 24 / 22 |

[반전 학습 비교](experiments/flip50/results/validation_seeds.csv) / [몸 기준 정렬 비교](experiments/flip50/results/body_alignment.csv)

### 전처리부터 입력 비교까지

```console
python scripts/p1_2_post_processing.py
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py --variant baseline
python scripts/p3_train_mlp.py --variant legs
python scripts/p3_train_mlp.py --variant legs_knees
python scripts/p4_predict.py
python scripts/validation_report.py
python scripts/check_squat_mirror.py
```

전처리, 구간 생성, 모델별 학습, 기존 7편 예측, 검증 결과 정리, 직접 촬영 영상 반전 비교 순서다. `legs_knees`는 하체 좌표에 무릎 굽힘을 추가한 모델이다. 초기화에 따른 차이는 전신과 하체 학습 명령에 `--seed 43`, `--seed 44`를 각각 붙여 확인한다.

시드 42로 다시 학습하면 `checkpoints/baseline.pt`와 `checkpoints/final.pt`가 갱신된다. 이때 `final.pt`와 `results/test/`의 `final`은 반전 학습 전 하체 모델이다. **최종 모델 가중치는 `experiments/flip50/flip50_seed42.pt`에 있다.**

[입력 비교 기록](results/실험기록.md) / [검증 결과](results/validation_comparison.csv) / [직접 촬영 원본과 반전본 비교](results/mirror_check/videos.csv) / [사선 스쿼트의 무릎 굽힘](experiments/flip50/results/oblique_knee.csv)

## 데이터

| 동작 | 학습 | 검증 | 직접 촬영 | Hinge Health | 추가 평가 |
|---|---:|---:|---:|---:|---:|
| 옆으로 다리 들기 | 3 | 1 | 1 | 1 | 2 |
| 맨몸 스쿼트 | 3 | 1 | 2 | 1 | 2 |
| 전방 런지 | 3 | 1 | 1 | 1 | 2 |

영상별로 용도를 나눈 후 구간을 만들었다. 5프레임 이동평균과 발 높이 보정을 적용했다. 학습은 96구간, 검증은 28구간이다.

직접 촬영 4편과 Hinge Health 3편에서 결과를 확인한 뒤 방향에 따른 오류를 분석했다. 검증 3편의 원본과 반전본으로 학습 방법을 비교하고 기존 7편에서 다시 평가했다. 같은 장소에서 같은 사람이 스쿼트를 하는 모습을 측면과 사선에서 따로 촬영했다.

최종 모델을 정한 후 앞서 학습, 검증, 예측에 쓰지 않은 6편을 따로 평가했다. 영상마다 한 동작을 준비 자세부터 복귀까지 한 번씩 골랐다. 추가 평가에 사용한 Physitrack 영상은 학습 영상과 제작사가 같지만 시범자와 원본 영상이 다르다.

- [학습과 검증](data/dev_manifest.csv) / [기존 평가 7편](data/test_manifest.csv) / [기존 공개 영상 출처](data/video_sources.csv)
- [추가 평가 6편](data/holdout_manifest.csv) / [추가 영상 출처와 구간 선정 기준](data/holdout_sources.csv)

한국스포츠과학원 「[측면 영상] 옆으로 다리 들기 (연속동작)」(2022)은 공공누리 제1유형 자료다. 동작 구간을 잘라 크기와 프레임 속도를 맞춘 뒤 관절 좌표를 추출했다. [원문](https://www.kogl.or.kr/recommend/recommendDivView.do?division=video&recommendIdx=42365)

### 원본 영상에서 좌표 추출 시

추출 전용 Python 3.9 환경에서 `python -m pip install mediapipe==0.10.21 opencv-contrib-python==4.11.0.86 numpy==1.26.4`로 설치했다. 약 24 fps로 정리한 영상을 `data/raw_videos/test/<동작 이름>/`에 넣고 `python scripts/p1_create_raw_keypoints.py`를 실행하면 `data/test_keypoints/`에 관절 좌표가 저장된다. 위 예측과 학습 명령은 이미 추출한 좌표를 사용한다.
