def render_report(project_name: str, metrics: dict, ablations: list[dict], risks: list[str]) -> str:
    lines = [
        f"# {project_name} Experiment Report",
        "",
        "## Summary",
        "",
        f"- Accuracy: {metrics['accuracy']:.3f}",
        f"- Num rows: {metrics['num_rows']}",
        "",
        "## Baselines",
        "",
        "| name | accuracy |",
        "| --- | ---: |",
    ]
    for row in ablations:
        lines.append(f"| {row['name']} | {row['accuracy']:.3f} |")
    lines.extend(["", "## Risks", ""])
    for risk in risks:
        lines.append(f"- {risk}")
    return "\n".join(lines)
