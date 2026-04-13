import json
from pathlib import Path

from cue_speech.reporting.markdown import render_report
from cue_speech.reporting.plots import plot_baselines


def main() -> None:
    source = Path("outputs/predictions/report_payload.json")
    if not source.exists():
        print(f"Skipping - {source} not found")
        return
    payload = json.loads(source.read_text(encoding="utf-8"))
    report_text = render_report(
        project_name=payload["project_name"],
        metrics=payload["metrics"],
        ablations=payload["ablations"],
        risks=payload["risks"],
    )
    report_path = Path("outputs/figures/mvp_report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    plot_baselines(payload["ablations"], Path("outputs/figures/mvp_baselines.png"))
    print(report_path)


if __name__ == "__main__":
    main()
