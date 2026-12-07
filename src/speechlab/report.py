"""Bundle results and an interactive, offline HTML viewer."""
from html import escape
from pathlib import Path
from urllib.parse import quote
from zipfile import ZIP_DEFLATED, ZipFile

from .io import atomic_write, read_csv
from .persistence import read_json


STYLE = """
:root { color-scheme: light; background: #edf4f5; color: #193747; font: 16px system-ui,sans-serif }
body { margin: 0 auto; padding: 1.5rem; max-width: 72rem }
header { padding: 1.5rem 0 }
h1 { font-size: clamp(1.9rem,5vw,3.2rem); margin: 0 }
p { line-height: 1.5 }
nav { display: flex; flex-wrap: wrap; gap: .55rem; margin: 0 0 1.25rem }
a,button { color: #006663 }
nav a { background: #fff; border-radius: .5rem; padding: .65rem .9rem }
section { background: #fff; border-radius: .8rem; padding: 1.2rem; margin: 0 0 1rem }
img { display: block; max-width: 100%; height: auto; margin: .75rem auto }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums }
td,th { text-align: left; border-bottom: 1px solid #ccdce0; padding: .55rem .6rem }
th { background: #eff7f7; white-space: nowrap }
details { margin: 1.2rem 0 }
summary { cursor: pointer; font-weight: 650 }
input,select { font: inherit; padding: .42rem; max-width: 95%; margin-left: .35rem }
.scroll { max-height: 30rem; overflow: auto }
.grid { display: grid; grid-template-columns: repeat(auto-fit,minmax(min(100%,22rem),1fr)); gap: .8rem }
"""
SCRIPT = """
const filter = document.querySelector('#filter');
if (filter) filter.addEventListener('input', () => {
  const query = filter.value.trim().toLocaleLowerCase('vi');
  for (const row of document.querySelectorAll('#predictions tbody tr')) {
    row.hidden = !row.textContent.toLocaleLowerCase('vi').includes(query);
  }
});
const classes = document.querySelector('#classes');
if (classes) classes.addEventListener('change', () => {
  const plot = document.querySelector('#state-plot');
  plot.src = classes.value;
  plot.alt = classes.options[classes.selectedIndex].text;
});
"""


def table(headers, rows, table_id=""):
    columns = "".join(f"<th scope=\"col\">{escape(str(col))}</th>" for col in headers)
    content = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return f'<div class="scroll"><table id="{table_id}"><thead><tr>{columns}</tr></thead><tbody>{content}</tbody></table></div>'


def plot(path, label):
    path = quote(path)
    label = escape(label, quote=True)
    return f'<a href="{path}"><img src="{path}" alt="{label}" loading="lazy"></a>'


def render_html(evaluation, search, analysis, features):
    metrics = read_json(evaluation / "metrics.json")
    names = {"validation": "Validation theo người nói", "official": "Kiểm thử chính thức"}
    split = names[metrics["split"]]
    accuracy = metrics["accuracy"]
    summary = (f'{metrics["correct"]}/{metrics["total"]} mẫu đúng · {accuracy:.2f}%'
               if accuracy is not None else f'{metrics["predicted"]}/{metrics["total"]} mẫu dự đoán')
    model_id = escape(metrics["model_id"])
    sections = []
    nav = []

    def section(key, title, content):
        nav.append(f'<a href="#{key}">{title}</a>')
        sections.append(f'<section id="{key}"><h2>{title}</h2>{content}</section>')

    if features:
        paths = sorted((features / "figures").glob("*.png"))
        section("features", "Tín hiệu và MFCC", '<div class="grid">' + "".join(
            plot(f"features/figures/{path.name}", f"MFCC · {path.stem}") for path in paths
        ) + "</div>")
    if search:
        rows = read_csv(search / "summary.csv")
        protocol = read_json(search / "protocol.json")
        description = ("Holdout theo người nói" if protocol["protocol"] == "holdout"
                       else "Cross-validation theo người nói")
        section("search", "Chọn mô hình", f"<p>{description}</p>" + table(
            ("Hạng", "Cấu hình", "Độ chính xác (%)", "Fold hợp lệ", "Số tham số"),
            ((r["rank"], r["config_id"], f'{float(r["mean_accuracy"]):.2f}' if r["mean_accuracy"] else "",
              f'{r["valid_folds"]}/{r["expected_folds"]}', r["parameters"]) for r in rows),
        ))
    if analysis:
        meta = read_json(analysis / "analysis.json")
        state_data = read_csv(analysis / "state_mixtures.csv")
        labels = dict((row["class_id"], row["label"]) for row in state_data)
        options = "".join(f'<option value="analysis/states/{key}.png">{key} · {escape(label)}</option>'
                          for key, label in labels.items())
        section("analysis", "EM, PCA và trạng thái GMM",
                f'<p>Bundle {escape(meta["model_id"])} · {meta["train_utterances"]} bản ghi train.</p>'
                + plot("analysis/em_convergence.png", "Log-likelihood EM của 52 mô hình")
                + plot("analysis/pca_words.png", "PCA biểu diễn từ")
                + f'<label>Chọn lớp <select id="classes">{options}</select></label>'
                + '<img id="state-plot" src="analysis/states/VC001.png" alt="VC001 · Chủ" loading="lazy">')
    matrix = (plot("evaluation/confusion_matrix.png", "Ma trận nhầm lẫn 52 lớp")
              if (evaluation / "confusion_matrix.png").is_file() else "")
    predictions = read_csv(evaluation / "predictions.csv")
    rows = ((row["sample_id"], row["true_label"], row["pred_label"],
             row["correct"], row["status"], row["error"]) for row in predictions)
    section("evaluation", split, matrix
            + '<details><summary>Dự đoán từng WAV</summary>'
            + '<p><label>Lọc theo tệp, nhãn hoặc trạng thái <input type="search" id="filter"></label></p>'
            + table(("Tệp", "Nhãn đúng", "Dự đoán", "Đúng", "Trạng thái", "Lỗi"), rows, "predictions")
            + "</details>")
    vit = sorted((evaluation / "figures").glob("viterbi-*.png"))
    if vit:
        section("viterbi", "Đường đi Viterbi", '<div class="grid">' + "".join(
            plot(f"evaluation/figures/{path.name}", f"Đường Viterbi · {path.stem}")
            for path in vit
        ) + "</div>")
    return f"""<!doctype html>
<html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SpeechLab BT4 · {split}</title><style>{STYLE}</style>
<body><header><h1>SpeechLab BT4</h1><p>{split} · {model_id}</p>
<p>{summary} · {metrics["failed"]} lỗi</p></header>
<nav aria-label="Nội dung báo cáo">{''.join(nav)}</nav><main>{''.join(sections)}</main>
<script>{SCRIPT}</script></body></html>"""


def export_report(evaluation, output, *, search=None, analysis=None, features=None):
    if output.exists():
        raise FileExistsError(output)
    inputs = {"evaluation": evaluation, "search": search, "analysis": analysis, "features": features}
    html = render_html(evaluation, search, analysis, features)

    def write(stream):
        with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("index.html", html)
            written = set()
            for key, source in inputs.items():
                if source is None:
                    continue
                for path in sorted(Path(source).rglob("*")):
                    if not path.is_file() or path.suffix.lower() not in {".png", ".csv", ".json"}:
                        continue
                    if key == "search" and path.parent.name == "folds":
                        continue
                    name = f"{key}/{path.relative_to(source).as_posix()}"
                    if name not in written:
                        archive.write(path, name)
                        written.add(name)

    atomic_write(output, write, binary=True)
    return {"archive": str(output), "bytes": output.stat().st_size}
