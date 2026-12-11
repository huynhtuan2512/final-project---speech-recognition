"""Streamlit views backed by frozen SpeechLab artifacts and inference services."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import altair as alt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

from ..evaluation import recognize
from ..features import spectral_features
from ..model import decode
from ..persistence import load_bundle, read_json
from ..robust_features import transform_recording
from ..visualization import plot_features
from .compatibility import check
from .runs import BUNDLES, archive_run, launch

PAGES = ("Overview", "Dataset Explorer", "Signal Processing Studio", "MFCC Analysis",
         "Experiment Analytics", "Model Inspector", "Word Recognition",
         "Evaluation", "Exam Mode", "Export")
FAMILIES = ("Optimized", "Baseline")
NAVY, TEAL = "#142843", "#007f78"


def chart(spec):
    st.altair_chart(spec.configure_axis(labelColor=NAVY, titleColor=NAVY)
                    .configure_view(stroke=None), width="stretch")


def line(data, x, y, *, height=160, color=TEAL, step=False):
    frame = pd.DataFrame({x: np.asarray(data[0]), y: np.asarray(data[1])})
    chart(alt.Chart(frame).mark_line(color=color, interpolate="step-after" if step else "linear")
          .encode(x=alt.X(f"{x}:Q"), y=alt.Y(f"{y}:Q", scale=alt.Scale(zero=False)),
                  tooltip=[x, y]).properties(height=height).interactive())


def heat(data, x, y, value, *, x_type="O", y_type="O", height=260, extra=()):
    chart(alt.Chart(data).mark_rect().encode(
        x=f"{x}:{x_type}", y=f"{y}:{y_type}",
        color=alt.Color(f"{value}:Q", scale=alt.Scale(scheme="tealblues")),
        tooltip=[x, y, value, *extra]).properties(height=height).interactive())


def optional_table(path):
    if path.is_file():
        return pd.read_csv(path, encoding="utf-8-sig")
    st.warning(f"Thiếu artifact {path.name}")
    return pd.DataFrame()


def bundle_path(root, family, split="official"):
    return root/"artifacts/models"/BUNDLES[(family, split)]


def profile(root):
    return root/"configs/bt4-compatibility.json"


def compatibility(root, bundle):
    status = check(bundle, profile(root))
    st.caption(f'Compatibility · {status["status"]}')
    for issue in status["issues"]:
        st.warning(issue)
    return status


def overview(root, family):
    data = read_json(root/"results/bt4-optimization/audit.json")
    st.title("SpeechLab BT4")
    st.write("Research Studio cho nhận dạng từ rời rạc theo người nói.")
    cols = st.columns(3)
    for column, label, value in zip(cols, ("WAV", "Speaker", "Lớp"),
                                    (data["samples"], len(data["speakers"]), len(data["classes"]))):
        column.metric(label, value)
    path = bundle_path(root, family)
    models, _, _, cfg, meta = load_bundle(path)
    st.subheader(meta["model_id"])
    mode = "Adaptive STE/ZCR E3" if cfg.get("robustness", {}).get("adaptive") else "STE/ZCR baseline"
    st.write(f'{mode} · MFCC {cfg["features"]["dimensions"]}D · S{meta["states"]}M{meta["mixtures"]} · {len(models)} model hợp lệ')
    status = compatibility(root, path)
    with st.expander("Môi trường và kiểm thử"):
        st.json(status["environment"])
        for log in (root/"results/bt4-m7/pytest.log", root/"results/bt4-final-verification/pytest.log"):
            if log.is_file():
                lines = [s.strip() for s in log.read_text(encoding="utf-8-sig", errors="replace").splitlines()
                         if " passed" in s and "=" in s]
                if lines:
                    st.write(f"{log.parent.name} · {lines[-1].strip('= ')}")
    runs = root/"results"
    audit = read_json(runs/"bt4-final-verification/oof-audit.json")
    cols = st.columns(3)
    cols[0].metric("Baseline · CV chọn model", f'{audit["baseline"]["accuracy"]:.2f}%')
    cols[1].metric("Optimized · CV chọn model", f'{audit["optimized"]["accuracy"]:.2f}%')
    metrics = read_json(runs/"bt4-m61-rehearsal/metrics.json")
    cols[2].metric("Optimized · Rehearsal A–D", f'{metrics["accuracy"]:.2f}%')
    official = [run for run, _ in available_runs(root, "official").values()
                if run["status"] == "completed"]
    if official:
        latest = max(official, key=lambda row: row["started_at"])
        st.info(f'Official Test · Run {latest["run_id"]} · {latest["bundle_id"]}')
    else:
        st.info("Official Test chờ bộ WAV chính thức của giảng viên.")
    st.subheader("Lịch sử tối ưu")
    st.dataframe(optional_table(runs/"bt4-optimization/ablation_results.csv"), hide_index=True)


def recordings(root):
    base = root/"results/bt4-optimization"
    df = pd.read_csv(base/"manifest.csv")
    quality = pd.read_csv(base/"recording_quality.csv")
    return df.merge(quality[["path","rms","mfcc_frames"]], left_on="relative_path", right_on="path",
                    how="left")


def sample_picker(root, *, explorer=False):
    df = recordings(root)
    speakers = ["Tất cả", *sorted(df.speaker_id.unique())]
    speaker = st.selectbox("Speaker", speakers)
    if speaker != "Tất cả":
        df = df[df.speaker_id == speaker]
    if explorer:
        opts = df[["class_id","label"]].drop_duplicates().sort_values("class_id")
        categories = dict(zip(opts.class_id, opts.label))
        word = st.selectbox("Word ID và nhãn", ["Tất cả", *categories],
                            format_func=lambda k: f"{k} · {categories[k]}" if k in categories else k)
        if word != "Tất cả":
            df = df[df.class_id == word]
        text = st.text_input("Tìm WAV hoặc nhãn").strip()
        if text:
            df = df[df.relative_path.str.contains(text, case=False, regex=False) |
                    df.label.str.contains(text, case=False, regex=False)]
        st.dataframe(df[["relative_path","speaker_id","class_id","label","duration_sec","sr","rms","mfcc_frames","status"]],
                     hide_index=True)
    if df.empty:
        st.info("Không có bản ghi khớp bộ lọc.")
        return None
    names = dict(zip(df.relative_path, df.label))
    selection = st.selectbox("Bản ghi WAV", names, format_func=lambda k: f"{k} · {names[k]}")
    return root/"data/Dataset_NhanDangTuRoiRac"/selection


def dataset(root):
    st.title("Dataset Explorer")
    path = sample_picker(root, explorer=True)
    if path:
        st.audio(path.read_bytes(), format="audio/wav")
    with st.expander("Dataset audit"):
        st.json(read_json(root/"results/bt4-optimization/audit.json"))
        st.dataframe(optional_table(root/"results/bt4-optimization/speaker_quality_metrics.csv"))


def waveform(signal, fs, offset=0):
    step = max(1, len(signal)//2400)
    line((offset + np.arange(0, len(signal), step)/fs, signal[::step]), "Giây", "Biên độ")


def spectrum(audio, cfg):
    power, _ = spectral_features(audio, cfg)
    values = 10*np.log10(np.maximum(power[:, ::4], 1e-12))
    hz = np.arange(0, power.shape[1], 4)*audio.sample_rate/cfg["features"]["n_fft"]
    seconds = (np.arange(len(power))*cfg["preprocessing"]["hop_ms"] +
               cfg["preprocessing"]["frame_ms"]/2)/1000 + audio.start/audio.sample_rate
    frame = pd.DataFrame({"Giây": np.repeat(seconds, len(hz)), "Hz": np.tile(hz, len(seconds)),
                          "dB": values.ravel()})
    with alt.data_transformers.disable_max_rows():
        heat(frame, "Giây", "Hz", "dB", height=185)


def energy(audio):
    values = pd.DataFrame({"Giây": audio.centers, "STE dB": audio.energy_db})
    marks = pd.DataFrame({"start": [audio.start/audio.sample_rate], "stop": [audio.stop/audio.sample_rate]})
    band = alt.Chart(marks).mark_rect(color=TEAL, opacity=.13).encode(x="start:Q", x2="stop:Q")
    trace = alt.Chart(values).mark_line(color=NAVY).encode(x="Giây:Q", y="STE dB:Q", tooltip=["Giây", "STE dB"])
    threshold = alt.Chart(pd.DataFrame({"Ngưỡng dB": [audio.threshold_db]})).mark_rule(
        color="#ac4f24", strokeDash=[5, 3]).encode(y="Ngưỡng dB:Q", tooltip=["Ngưỡng dB"])
    chart((band + trace + threshold).properties(height=185).interactive())
    line((audio.centers, audio.zcr), "Giây", "ZCR")


def signal(root, family, *, mfcc=False):
    st.title("MFCC Analysis" if mfcc else "Signal Processing Studio")
    source = st.radio("Nguồn WAV", ("Dataset", "Tải WAV"), horizontal=True)
    if source == "Dataset":
        wav = sample_picker(root)
        if wav:
            signal_detail(root, family, wav, mfcc=mfcc)
        return
    upload = st.file_uploader("WAV để phân tích", type="wav")
    if upload:
        with TemporaryDirectory() as temp:
            wav = Path(temp)/"uploaded.wav"
            wav.write_bytes(upload.getvalue())
            signal_detail(root, family, wav, mfcc=mfcc)


def signal_detail(root, family, wav, *, mfcc):
    if not wav:
        return
    compare = st.checkbox("So sánh Baseline và Optimized", value=True)
    block = st.selectbox("Block đặc trưng", ("Tất cả", "C1–C12", "Log-energy", "Delta", "Delta-delta")) if mfcc else None
    if not mfcc:
        st.audio(wav.read_bytes(), format="audio/wav")
        raw, rate = sf.read(wav, always_2d=True)
        st.caption("Waveform WAV trước tiền xử lý")
        waveform(raw.mean(1), rate)
    sides = ("Baseline", "Optimized") if compare else (family,)
    columns = st.columns(len(sides))
    for side, col in zip(sides, columns):
        with col:
            st.subheader(side)
            cfg = read_json(bundle_path(root, side)/"config.json")
            try:
                audio, features = transform_recording(wav, cfg)
            except (ValueError, RuntimeError, OSError) as exc:
                st.error(str(exc))
                if side == "Optimized":
                    st.info("Baseline phải chấp nhận tín hiệu trước khi adaptive_region E3 chạy.")
                continue
            fs = audio.sample_rate
            st.caption(f"{audio.start/fs:.3f}–{audio.stop/fs:.3f} s · Giữ {len(audio.speech)/fs:.3f}/{len(audio.original)/fs:.3f} s")
            if mfcc:
                names = [f"C{i}" for i in range(1,13)] + ["Log-energy"]
                names += [f"Δ {n}" for n in names.copy()] + [f"Δ² {n}" for n in names.copy()]
                selected = {"Tất cả":slice(None),"C1–C12":slice(0,12), "Log-energy":slice(12,13),
                            "Delta":slice(13,26), "Delta-delta":slice(26,39)}[block]
                df = pd.DataFrame(features, columns=names)
                st.caption(f"{features.shape[0]} × {features.shape[1]} · Trước StandardScaler")
                partial = df.iloc[:, selected]
                long = partial.rename_axis("Frame").reset_index().melt("Frame", var_name="Feature", value_name="Giá trị")
                with alt.data_transformers.disable_max_rows():
                    heat(long, "Frame", "Feature", "Giá trị")
                st.dataframe(partial, height=200)
                st.download_button("Tải MFCC CSV", df.to_csv(index=False).encode("utf-8-sig"),
                                   f"{side}-mfcc.csv", key=f"csv-{side}")
                with TemporaryDirectory() as temp:
                    path = Path(temp)/"mfcc.png"
                    plot_features(audio, features, cfg, path, f"{wav.name} · {side}")
                    st.download_button("Tải biểu đồ PNG", path.read_bytes(),
                                       f"{side}-mfcc.png", "image/png", key=f"png-{side}")
            else:
                st.caption("STE thô và ngưỡng neo · vùng tô là đoạn giữ")
                energy(audio)
                waveform(audio.speech, fs, audio.start/fs)
                buffer = BytesIO()
                sf.write(buffer, audio.speech, fs, format="WAV")
                st.audio(buffer.getvalue(), format="audio/wav")
            spectrum(audio, cfg)


def experiments(root):
    st.title("Experiment Analytics")
    results = root/"results"
    opt = results/"bt4-optimization"
    tab = st.radio("Phân tích", ("Grid Search", "Ablation", "Fold / Speaker / Lớp", "Lỗi OOF"),
                   horizontal=True)
    if tab == "Grid Search":
        grid = st.selectbox("Protocol", ("Baseline holdout A–D", "Baseline 5-fold", "E3 5-fold"))
        files = {"Baseline holdout A–D": results/"bt4-validation/summary.csv",
                 "Baseline 5-fold": results/"bt4-m6-cv/summary.csv",
                 "E3 5-fold": opt/"grid_results.csv"}
        frame = optional_table(files[grid])
        if not frame.empty:
            heat(frame, "n_states", "n_mixes", "mean_accuracy", extra=("config_id","rank"))
            st.dataframe(frame, hide_index=True)
    elif tab == "Ablation":
        frame = optional_table(opt/"ablation_results.csv")
        if not frame.empty:
            chart(alt.Chart(frame).mark_bar(color=TEAL).encode(x="config_id:N", y="mean_accuracy:Q",
                  tooltip=["config_id","mean_accuracy","std_accuracy"]))
            st.dataframe(frame, hide_index=True)
            st.caption("E5 đã có trong baseline. E6 chưa chạy vì chỉ E3 vượt E0.")
    elif tab == "Fold / Speaker / Lớp":
        for title, file in (("Theo fold","fold_comparison.csv"), ("Theo speaker","per_speaker_comparison.csv"),
                            ("Theo lớp","per_class_comparison.csv")):
            st.subheader(title)
            st.dataframe(optional_table(opt/file), hide_index=True)
        st.image(str(opt/"speaker_accuracy_comparison.png"))
    else:
        st.dataframe(optional_table(opt/"confusion_changes.csv"), hide_index=True)
        variant = st.selectbox("Dự đoán OOF", ("Optimized", "Baseline"))
        prefix = "selected" if variant == "Optimized" else "baseline"
        frame = optional_table(opt/f"{prefix}-oof.csv")
        if not frame.empty:
            st.dataframe(frame[frame.correct == 0], hide_index=True)
        st.image(str(opt/f"{prefix}-confusion.png"))
    st.caption("CV dùng để chọn pipeline và cấu hình. Rehearsal và official test có protocol riêng.")


def model_inspector(root, family):
    st.title("Model Inspector")
    bundle = bundle_path(root, family)
    models, _, labels, _, meta = load_bundle(bundle)
    key = st.selectbox("Lớp từ", tuple(models), format_func=lambda c: f"{c} · {labels[c]}")
    model = models[key]
    info = read_json(bundle/"em.json")[key]
    st.write(f'{meta["model_id"]} · S{model.n_components}M{model.n_mix} · state đầu 0')
    st.caption("Left-to-right · self-loop hoặc tiến sang state kế tiếp.")
    transitions = pd.DataFrame({"Từ": np.repeat(np.arange(model.n_components), model.n_components),
                                "Đến": np.tile(np.arange(model.n_components), model.n_components),
                                "Xác suất": model.transmat_.ravel()})
    heat(transitions, "Đến", "Từ", "Xác suất", height=200)
    left, right = st.columns(2)
    left.write("Start probabilities")
    left.dataframe(model.startprob_[None,:])
    right.write("Gaussian mixture weights")
    right.dataframe(model.weights_)
    state = st.selectbox("State", range(model.n_components))
    component = st.selectbox("Gaussian", range(model.n_mix))
    st.dataframe(pd.DataFrame({"Chiều": np.arange(1,40),
                               "Mean": model.means_[state,component],
                               "Diagonal variance": model.covars_[state,component]}), hide_index=True)
    st.subheader("EM convergence")
    st.write(f'{info["iterations"]} vòng · {info["stop"]}')
    if info["stop"] == "max_iter":
        st.warning("Dừng vì chạm giới hạn vòng EM. Trạng thái max_iter khác dừng theo tolerance.")
    line((np.arange(1, len(info["history"])+1), info["history"]), "Vòng EM", "Log-likelihood")
    folder = root/"results"/("bt4-m61-model-analysis" if family == "Optimized" else "bt4-inspection")
    if (folder/"analysis.json").is_file() and read_json(folder/"analysis.json")["model_id"] == meta["model_id"]:
        st.image(str(folder/"states"/f"{key}.png"))
        words = optional_table(folder/"pca_words.csv")
        if not words.empty:
            words["Chọn"] = np.where(words.class_id == key, labels[key], "Các lớp khác")
            chart(alt.Chart(words).mark_circle(size=30).encode(
                x="pc1:Q", y="pc2:Q", color="Chọn:N", tooltip=["sample_id","label","pc1","pc2"]).interactive())
    else:
        st.info("Chưa có PCA hoặc biểu đồ trạng thái khớp bundle này.")


def word_recognition(root, family):
    st.title("Word Recognition")
    bundle = bundle_path(root, family)
    st.caption(bundle.name)
    upload = st.file_uploader("Tải WAV", type="wav")
    if upload is None:
        return
    payload = upload.getvalue()
    st.audio(payload, format="audio/wav")
    if st.button("Nhận dạng", type="primary"):
        try:
            models, scaler, labels, cfg, _ = load_bundle(bundle)
            with TemporaryDirectory() as temp:
                path = Path(temp)/"audio.wav"
                path.write_bytes(payload)
                start = perf_counter()
                audio, seq, scores = recognize(path, models, scaler, cfg)
                elapsed = perf_counter()-start
                vscore, states = decode(seq, models[scores[0][0]])
            st.subheader(labels[scores[0][0]])
            st.write(f"{elapsed*1000:.2f} ms · {len(seq)} frame · Margin {scores[0][1]-scores[1][1]:.3f}")
            frame = pd.DataFrame([(key,labels[key],value) for key,value in scores],
                                 columns=["Word ID","Nhãn","Forward log-likelihood"])
            st.write("Top 5")
            st.dataframe(frame.head(5), hide_index=True)
            with st.expander("52 Forward log-likelihood"):
                st.dataframe(frame, hide_index=True)
            st.write(f"Viterbi · Path score {vscore:.3f}")
            settings = cfg["preprocessing"]
            centers = (np.arange(len(states))*settings["hop_ms"] + settings["frame_ms"]/2)/1000
            line((centers + audio.start/audio.sample_rate, states), "Giây", "State", step=True)
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            st.error(str(exc))


def available_runs(root, split=None):
    results = root/"results"
    found = {}
    candidates = [*(results/"bt4-m7/runs").glob("*/run.json"), *results.glob("*/metrics.json")]
    for path in candidates:
        try:
            item = read_json(path)
            if path.name == "run.json":
                info, data = item, path.parent/"evaluation"
            else:
                if item.get("split") != "validation" or "model_id" not in item:
                    continue
                info = dict(run_id=path.parent.name, dataset_id=item["dataset"], split=item["split"],
                            bundle_id=item["model_id"], status="historical", warnings=item["warnings"],
                            compatibility={"status": "Warning"}, result=item)
                data = path.parent
            if split in (None, info["split"]):
                found[info["run_id"]] = (info, data)
        except (ValueError, KeyError, OSError):
            continue
    return found


def choose_run(root, split):
    available = available_runs(root, split)
    if not available:
        st.info("Chưa có run thuộc chế độ này.")
        return None
    selection = st.selectbox("Run ID", sorted(available, reverse=True), index=None,
                             placeholder="Chọn một run đã lưu", key=f"run-{split}")
    return available.get(selection)


def show_run(info, evidence):
    st.caption(f'{info["run_id"]} · {info["split"]} · {info["bundle_id"]} · {info["status"]}')
    for warning in info["warnings"]:
        st.warning(warning)
    with st.expander("Metadata run"):
        st.json(info)
    metrics = info.get("result")
    if not metrics:
        return
    st.metric("Accuracy", f'{metrics["accuracy"]:.2f}%' if metrics["accuracy"] is not None else "Chưa đủ ground truth hợp lệ")
    st.write(f'{metrics["predicted"]}/{metrics["total"]} WAV xử lý thành công · {metrics["failed"]} lỗi')
    st.dataframe(optional_table(evidence/"predictions.csv"), hide_index=True)
    with st.expander("Toàn bộ Forward scores"):
        st.dataframe(optional_table(evidence/"scores.csv"), hide_index=True)
    if (evidence/"confusion_matrix.png").is_file():
        st.image(str(evidence/"confusion_matrix.png"))
    with st.expander("Viterbi"):
        for image in sorted((evidence/"figures").glob("viterbi-*.png")):
            st.image(str(image))


def evaluation(root, family, *, official=False):
    split = "official" if official else "validation"
    st.title("Exam Mode" if official else "Evaluation")
    bundle = bundle_path(root, family, split)
    status = compatibility(root, bundle)
    st.write(f"{bundle.name} · {split}")
    if official:
        st.info("Dùng bộ WAV do giảng viên cung cấp tại buổi thi.")
    with st.form(f"launch-{split}"):
        folder = st.text_input("Thư mục WAV", "" if official else "data/validation-A-D",
                               key=f"folder-{split}")
        annotation = st.selectbox("Nguồn nhãn", ("Tên WAV", "Manifest CSV", "Chưa có ground truth"),
                                  key=f"labels-{split}")
        manifest = st.text_input("Đường dẫn manifest CSV", key=f"manifest-{split}")
        confirmed = st.checkbox("Đây là bộ WAV chính thức do giảng viên cung cấp") if official else True
        submitted = st.form_submit_button("Chạy kiểm thử chính thức" if official else "Chạy rehearsal",
                    type="primary", disabled=official and status["status"] != "Compatible")
    new = None
    if submitted:
        try:
            if not confirmed:
                raise ValueError("Cần xác nhận nguồn bộ WAV chính thức.")
            explicit = root/manifest.strip() if annotation == "Manifest CSV" and manifest.strip() else None
            if annotation == "Manifest CSV" and explicit is None:
                raise ValueError("Cần nhập đường dẫn manifest CSV.")
            if not folder.strip() and explicit is None:
                raise ValueError("Cần nhập thư mục WAV hoặc manifest đặt cạnh bộ WAV.")
            dataset_root = root/folder.strip() if folder.strip() else explicit.parent
            output, record = launch(bundle, dataset_root, root/"results/bt4-m7/runs",
                                   profile(root), split=split, explicit=explicit,
                                   unlabelled=annotation == "Chưa có ground truth")
            new = record, output/"evaluation"
        except (ValueError, RuntimeError, OSError) as exc:
            st.error(str(exc))
    selected = choose_run(root, split)
    if new or selected:
        show_run(*(new or selected))


def export(root):
    st.title("Export")
    split = st.radio("Split", ("validation", "official"), horizontal=True, key="export-split")
    choice = choose_run(root, split)
    if not choice:
        return
    record, evidence = choice
    st.write(f'{record["run_id"]} · {record["bundle_id"]} · {split}')
    if not record["result"]:
        st.warning("Run chưa có bảng dự đoán.")
        return
    try:
        with TemporaryDirectory() as temp:
            archive = Path(temp)/"result.zip"
            archive_run(evidence, archive)
            st.download_button("Tải ZIP kết quả", archive.read_bytes(),
                               f'{record["run_id"]}.zip', "application/zip")
    except (ValueError, OSError, RuntimeError) as exc:
        st.error(str(exc))


def main(root):
    st.set_page_config(page_title="SpeechLab BT4", layout="wide")
    st.markdown("""<style>
      [data-testid="stAppViewContainer"] {background:#fff;color:#142843}
      [data-testid="stSidebar"] {background:#f0f6f8;color:#142843}
      [data-testid="stMetric"] {border:1px solid #dde9ee;border-top:3px solid #007f78;
        border-radius:8px;padding:14px}
      h1,h2,h3 {color:#142843} .stButton button[kind="primary"], .stFormSubmitButton button[kind="primary"]
       {background:#007f78;border-color:#007f78;color:white}
      .block-container {padding-top:2.8rem;max-width:1340px}
    </style>""", unsafe_allow_html=True)
    st.sidebar.title("SpeechLab BT4")
    family = st.sidebar.selectbox("Model", FAMILIES)
    page = st.sidebar.radio("Màn hình", PAGES)
    handlers = {"Overview": lambda: overview(root, family),
                "Dataset Explorer": lambda: dataset(root),
                "Signal Processing Studio": lambda: signal(root, family),
                "MFCC Analysis": lambda: signal(root, family, mfcc=True),
                "Experiment Analytics": lambda: experiments(root),
                "Model Inspector": lambda: model_inspector(root, family),
                "Word Recognition": lambda: word_recognition(root, family),
                "Evaluation": lambda: evaluation(root, family),
                "Exam Mode": lambda: evaluation(root, family, official=True),
                "Export": lambda: export(root)}
    try:
        handlers[page]()
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        st.error(str(exc))
