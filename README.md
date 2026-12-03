# 하체 운동 세 동작 분류

옆으로 다리 들기, 맨몸 스쿼트, 전방 런지를 구분하는 기준 MLP. 입력은 영상에서 추출한 33개 관절의 3차원 좌표.

## 데이터

| 동작 | 코드 안 이름 | 학습 | 검증 | 독립 테스트 |
|---|---|---:|---:|---:|
| 옆으로 다리 들기 | side | 3편 | 1편 | 1편 |
| 맨몸 스쿼트 | squat | 3편 | 1편 | 1편 |
| 전방 런지 | lunge | 3편 | 1편 | 1편 |

원본 영상 단위로 분리한 뒤 30프레임씩, 15프레임 간격으로 입력 생성. 학습 96구간, 검증 28구간. Hinge Health 영상 3편은 테스트 전용으로 분리.

개발 영상 출처는 Sworkit, Physitrack, Mil-Sport, Sweat, Cleveland Clinic, 한국스포츠과학원. 한국스포츠과학원의 옆으로 다리 들기 영상은 구간을 잘라 관절 좌표 추출에 사용. [원본 출처 및 이용 조건](https://www.kogl.or.kr/recommend/recommendDivView.do?division=video&recommendIdx=42365)

## 실행

Python 3.9.25, CPU 기준. 저장소의 최상위 폴더에서 실행.

```console
python -m pip install -r requirements.txt
python scripts/p1_2_post_processing.py
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py
python scripts/p4_predict.py
```

1. `p1_2` — 개발용·테스트용 관절 좌표에 5프레임 이동평균과 발끝 높이 보정 적용
2. `p2` — 개발 영상 12편을 학습·검증으로 분리하고 입력 구간 생성
3. `p3` — MLP를 30에포크 학습하고 검증 정확도가 가장 높았을 때의 가중치를 `checkpoints/best_mlp.pth`에 저장
4. `p4` — 테스트 영상별로 각 구간의 예측 확률을 평균해 최종 동작을 판정하고 `results/`에 결과 저장

저장된 모델로 예측만 확인하려면 위 명령 중 `p1_2`와 `p4` 실행. 관절 움직임과 예측을 Viser로 보려면 후처리 후 아래 명령을 실행하고 터미널에 표시된 주소 접속.

```console
python scripts/p4_predict.py --view data/processed/test/side/hinge_side.npy
```

새 영상의 관절을 추출할 때는 잘라 둔 MP4를 `data/raw_videos/dev/<동작>/` 또는 `data/raw_videos/test/<동작>/`에 넣고 `python scripts/p1_create_raw_keypoints.py` 실행. 저장소에 포함된 관절 좌표는 이 단계를 이미 거친 데이터.

## 기준 모델 결과

| 테스트 영상 | 실제 동작 | 예측 동작 |
|---|---|---|
| hinge_side | 옆으로 다리 들기 | 전방 런지 |
| hinge_squat | 맨몸 스쿼트 | 맨몸 스쿼트 |
| hinge_lunge | 전방 런지 | 맨몸 스쿼트 |

독립 테스트 정확도 **1/3편 (33.3%)**. 맨몸 스쿼트 1편을 맞혔다. 동작당 테스트 영상이 한 편씩이어서 어떤 동작을 일관되게 잘 구분하는지는 추가 영상에서 확인할 필요가 있다.

[정확도](results/accuracy.png) · [혼동행렬](results/confusion_matrix.png)
