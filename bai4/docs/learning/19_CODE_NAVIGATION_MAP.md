# Chương 19 · Bản đồ source code

Số dòng tham chiếu theo workspace lúc tạo tài liệu.

| Chức năng | File / điểm vào | Vai trò |
|---|---|---|
| CLI | [cli.py:18](../../src/speechlab/cli.py#L18) `main` | Parse args và dispatch |
| Đọc WAV | [audio.py:9](../../src/speechlab/audio.py#L9) `check_wave_container`, `open_wave` | Check container/chunk |
| Dataset | [dataset.py:35](../../src/speechlab/dataset.py#L35), [dataset.py:72](../../src/speechlab/dataset.py#L72), [dataset.py:142](../../src/speechlab/dataset.py#L142) | Parse IDs, load manifest, audit |
| Segmentation | [preprocessing.py:37](../../src/speechlab/preprocessing.py#L37), [preprocessing.py:80](../../src/speechlab/preprocessing.py#L80) | STE/ZCR, resample, speech region |
| MFCC/cache | [features.py:30](../../src/speechlab/features.py#L30), [features.py:51](../../src/speechlab/features.py#L51), [features.py:82](../../src/speechlab/features.py#L82) | Spectral features, 39D, cache |
| E3 | [robust_features.py:21](../../src/speechlab/robust_features.py#L21), [robust_features.py:47](../../src/speechlab/robust_features.py#L47) | Adaptive segmentation/feature pipeline |
| Scaler/training bank | [training.py:12](../../src/speechlab/training.py#L12), [training.py:21](../../src/speechlab/training.py#L21) | Feature loading, fit scaler, group classes |
| HMM init/train | [model.py:74](../../src/speechlab/model.py#L74), [model.py:93](../../src/speechlab/model.py#L93), [model.py:140](../../src/speechlab/model.py#L140) | Topology, emissions, EM fit |
| Validation/score | [model.py:114](../../src/speechlab/model.py#L114), [model.py:180](../../src/speechlab/model.py#L180), [model.py:187](../../src/speechlab/model.py#L187) | Parameter check, Forward ranking, Viterbi |
| Persistence | [persistence.py:29](../../src/speechlab/persistence.py#L29), [persistence.py:69](../../src/speechlab/persistence.py#L69) | Save/load numeric bundle |
| Prediction/evaluation | [evaluation.py:23](../../src/speechlab/evaluation.py#L23), [evaluation.py:96](../../src/speechlab/evaluation.py#L96) | Inference, metrics, CSV, plots |
| CV/retrain | [experiments.py:18](../../src/speechlab/experiments.py#L18), [experiments.py:131](../../src/speechlab/experiments.py#L131), [experiments.py:199](../../src/speechlab/experiments.py#L199) | Speaker split, search/checkpoint, retrain |
| Model analysis | [analysis.py:16](../../src/speechlab/analysis.py#L16), [analysis.py:101](../../src/speechlab/analysis.py#L101) | EM/PCA/GMM/transition plots |
| Signal/confusion/Viterbi plots | [visualization.py:22](../../src/speechlab/visualization.py#L22), [visualization.py:58](../../src/speechlab/visualization.py#L58), [visualization.py:100](../../src/speechlab/visualization.py#L100) | Plot functions |
| Streamlit | [app.py:21](../../app.py#L21) | Eight-page UI router |

```mermaid
sequenceDiagram
 participant U as CLI
 participant C as cli.main
 participant E as evaluation
 participant P as persistence
 participant F as features/preprocess
 participant M as model
 U->>C: predict --model --wav
 C->>E: predict_file
 E->>P: load_bundle
 E->>F: transform_recording
 E->>P: scaler.transform
 E->>M: ranked_scores (52 Forward scores)
 M-->>U: predicted label + log-likelihoods
```

Training path: CLI search → `experiments.search` → audit/split/cache → `run_fold` → `train_bank` → `fit_model` → JSON checkpoint. Retrain verifies snapshot and WAV hash, trains 52 classes, then `save_bundle`.

Tests are organized in `tests/test_dataset.py`, `test_features.py`, `test_model.py`, `test_evaluation.py`, `test_experiments.py`, `test_analysis.py`, `test_m6.py`, `test_robust_features.py`, and `test_atomic_write.py`. This map identifies files, not a claim that every edge case is tested.
