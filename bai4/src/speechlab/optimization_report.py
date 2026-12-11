"""Produce data-quality and paired recognition evidence for M6.1."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .audio import open_wave
from .dataset import CLASSES, load_labels, load_manifest
from .evaluation import count_matrix
from .io import read_config, read_csv, write_csv, write_json
from .robust_features import transform_recording
from .visualization import figure, plot_confusion, save


def compare(out, baseline, selected, ablation, labels):
    modes = ("baseline", "selected")
    assignments = {}
    for mode, folds in zip(modes, (baseline, selected)):
        rows = [dict(row, status="ok", fold=item["metrics"]["fold"])
                for item in folds for row in item["predictions"]]
        assignments[mode] = {row["sample_id"]: row for row in rows}
    base, candidate = map(assignments.get, modes)
    if set(base) != set(candidate) or len(base) != 1040:
        raise ValueError("Paired report requires all 1040 OOF samples")
    pairs = [(base[key], candidate[key]) for key in sorted(base)]
    counts = {}
    for key, target in (("speaker_id", "per_speaker_comparison"),
                        ("true_id", "per_class_comparison"), ("fold", "fold_comparison")):
        groups = defaultdict(list)
        for old, new in pairs:
            groups[old[key]].append((int(old["correct"]), int(new["correct"])))
        rows = []
        for value, outcomes in sorted(groups.items()):
            a, b = np.asarray(outcomes).sum(axis=0)
            rows.append(dict(group=value, label=labels.get(value, value), n=len(outcomes),
                             baseline_correct=int(a), selected_correct=int(b),
                             baseline_accuracy=100*a/len(outcomes), selected_accuracy=100*b/len(outcomes)))
        counts[key] = rows
        write_csv(out / f"{target}.csv", rows[0], rows)
    confusions = [Counter() for _ in modes]
    for mode, rows in assignments.items():
        matrix = count_matrix(rows.values())
        plot_confusion(matrix, CLASSES, labels, f"{mode} speaker CV", out / f"{mode}-confusion.png")
        write_csv(out / f"{mode}-oof.csv", next(iter(rows.values())), rows.values())
        confusions[modes.index(mode)] = Counter((r["true_id"],r["pred_id"])
            for r in rows.values() if not r["correct"])
    first, second = confusions
    fields = ("true_id","true_label","pred_id","pred_label","baseline","selected","delta")
    write_csv(out / "confusion_changes.csv", fields, (
        dict(zip(fields, (a, labels[a], b, labels[b], first[a,b], second[a,b],
                          second[a,b]-first[a,b]))) for a,b in sorted(first.keys() | second.keys())))
    fig = figure((12,5))
    axis = fig.subplots()
    rows = counts["speaker_id"]
    x = np.arange(len(rows))
    for offset, name, color in ((-.18,"baseline","#617587"),(.18,"selected","#006e70")):
        axis.bar(x+offset,[r[f"{name}_accuracy"] for r in rows],.36,label=name,color=color)
    axis.set(xticks=x,xticklabels=[r["group"] for r in rows],ylim=(0,105),
             ylabel="Accuracy OOF (%)", xlabel="Speaker")
    axis.legend()
    save(fig,out/"speaker_accuracy_comparison.png")
    fig = figure((8,5))
    axis = fig.subplots()
    valid = sorted([r for r in ablation if r["mean_accuracy"] is not None], key=lambda r:r["config_id"])
    axis.bar([r["config_id"] for r in valid],[r["mean_accuracy"] for r in valid],
             yerr=[r["std_accuracy"] for r in valid], color="#006e70", capsize=4)
    axis.set(ylabel="Accuracy CV (%)",title="Ablation S6M1 · mean ± SD",ylim=(0,105))
    save(fig,out/"ablation_accuracy.png")


def quality(out):
    cfg = read_config("configs/bt4.yaml")
    root = cfg["data_root"]
    labels = load_labels(cfg["labels"])
    records = load_manifest(root, labels)
    if len(records) != 1040 or any(r.status != "ok" for r in records):
        raise ValueError("Quality report requires the audited corpus")
    rows, mfcc = [], defaultdict(list)
    for sample in records:
        wav = root / sample.relative_path
        with open_wave(wav) as stream:
            x = stream.read(dtype="float64")
        audio, features = transform_recording(wav, cfg)
        edge = min(12, max(1, len(audio.energy_db)//6))
        noise = float(np.percentile(np.r_[audio.energy_db[:edge],audio.energy_db[-edge:]],25))
        speech = (audio.stop-audio.start)/audio.sample_rate
        rows.append(dict(speaker_id=sample.speaker_id, class_id=sample.class_id, label=sample.label,
                         path=sample.relative_path, duration_sec=sample.duration_sec,
                         rms=float(np.sqrt(np.mean(x*x))),peak=float(np.max(np.abs(x))),
                         clipping=sample.clipping_samples, noise_floor_dbfs=noise,
                         outside_segment_ratio=1-speech/sample.duration_sec,
                         speech_sec=speech, mfcc_frames=len(features)))
        mfcc[sample.speaker_id].append(features.mean(axis=0))
    write_csv(out/"recording_quality.csv",rows[0],rows)
    metrics = list(rows[0])[4:]
    summaries = []
    for speaker in sorted(mfcc):
        subset = [row for row in rows if row["speaker_id"]==speaker]
        summary = dict(speaker_id=speaker, recordings=len(subset), clipped_files=sum(r["clipping"]>0 for r in subset))
        for key in metrics:
            for name, fn in (("median",np.median),("p10",lambda x:np.percentile(x,10)),
                             ("p90",lambda x:np.percentile(x,90))):
                summary[f"{key}_{name}"] = fn([row[key] for row in subset])
        summaries.append(summary)
    write_csv(out/"speaker_quality_metrics.csv",summaries[0],summaries)
    classes = []
    for key in labels:
        subset = [row for row in rows if row["class_id"] == key]
        classes.append(dict(class_id=key,label=labels[key], recordings=len(subset),
                            **{metric:np.median([row[metric] for row in subset]) for metric in metrics}))
    write_csv(out/"class_quality_metrics.csv",classes[0],classes)
    baseline_errors = {row["sample_id"] for row in read_csv("results/bt4-post-refactor/oof-errors.csv")}
    clips = [dict(row, oof_error=f"train/{row['path'].removeprefix('train/')}" in baseline_errors)
             for row in rows if row["speaker_id"]=="I" or row["clipping"]]
    write_csv(out/"listening_queue.csv",clips[0],clips)
    fig = figure((14,11))
    for ax,key in zip(fig.subplots(4,2).flat, metrics):
        ax.boxplot([[r[key] for r in rows if r["speaker_id"]==s] for s in sorted(mfcc)],
                   tick_labels=sorted(mfcc),showfliers=False)
        ax.set_title(key)
    save(fig,out/"speaker_quality.png")
    fig = figure((12,6))
    axis=fig.subplots()
    summary=[]
    speakers=sorted(mfcc)
    for speaker in speakers:
        for k,(mu,sd) in enumerate(zip(np.mean(mfcc[speaker],axis=0),np.std(mfcc[speaker],axis=0))):
            summary.append(dict(speaker_id=speaker,coefficient=k,mean=mu,std=sd))
    write_csv(out/"speaker_mfcc_distribution.csv",summary[0],summary)
    means=np.array([np.mean(mfcc[s],axis=0) for s in speakers])
    z=(means-means.mean(axis=0))/np.maximum(means.std(axis=0),1e-9)
    img=axis.imshow(z,aspect="auto",cmap="RdBu_r",vmin=-3,vmax=3)
    axis.set(yticks=range(len(speakers)),yticklabels=speakers,xlabel="MFCC / delta index (0–38)",
             title="Standardized speaker means of utterance-level MFCC means")
    fig.colorbar(img,ax=axis,label="Speaker z-score")
    save(fig,out/"speaker_mfcc_distribution.png")


if __name__ == "__main__":
    target=Path("results/bt4-optimization")
    target.mkdir(parents=True,exist_ok=True)
    quality(target)
