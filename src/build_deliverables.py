"""Build the project report and editable presentation from measured results."""

import json

import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import DATASET_URL, REPORTS

NAVY = "#172d38"
GREEN = "#16866d"
PALE = "#edf5f1"
GRAY = "#647783"


def inputs():
    meta = json.loads((REPORTS / "metadata.json").read_text(encoding="utf-8"))
    reg = pd.read_csv(REPORTS / "regression_metrics.csv")
    cls = pd.read_csv(REPORTS / "classification_metrics.csv")
    forecast = pd.read_csv(REPORTS / "forecast_metrics.csv")
    location = pd.read_csv(REPORTS / "location_summary.csv")
    return meta, reg, cls, forecast, location


def table_rows(frame, fields, digits=3):
    rows = [fields]
    for _, row in frame.iterrows():
        rows.append(
            [
                f"{row[field]:.{digits}f}"
                if isinstance(row[field], float)
                else str(row[field])
                for field in fields
            ]
        )
    return rows


def selected(frame, model):
    return frame.loc[frame.Model == model].iloc[0]


def markdown_table(rows):
    return "\n".join(
        [
            "| " + " | ".join(rows[0]) + " |",
            "| " + " | ".join(["---"] * len(rows[0])) + " |",
        ]
        + ["| " + " | ".join(row) + " |" for row in rows[1:]]
    )


def build_report(meta, reg, cls, forecast, location):
    r = selected(reg, meta["regression_model"])
    c = selected(cls, meta["classification_model"])
    f = selected(forecast, meta["forecast_model"])
    q = meta["quality"]
    reg_fields = [
        "Model",
        "Validation RMSE",
        "Test MAE",
        "Test MSE",
        "Test RMSE",
        "Test R2",
    ]
    cls_fields = [
        "Model",
        "Validation F1",
        "Test Accuracy",
        "Test Precision",
        "Test Recall",
        "Test F1",
        "Test ROC_AUC",
    ]
    forecast_fields = [
        "Model",
        "Validation RMSE",
        "Test MAE",
        "Test MSE",
        "Test RMSE",
        "Test R2",
    ]
    sections = [
        (
            "1. Project objective and data",
            [
                (
                    "p",
                    "The project examines usage patterns of electric vehicle charging sessions and estimates session demand, high-demand probability and daily aggregate demand. The results can support charging station planning and capacity decisions.",
                ),
                (
                    "p",
                    f"The assigned Charging Record dataset contains {q['raw_rows']:,} transactions across 14 location categories, two charger-type codes and two company codes. The observation window runs from September 2021 to September 2022. The physical demand unit and code mappings are unspecified in the source brief.",
                ),
                ("p", f"Dataset source: {DATASET_URL}"),
                ("h", "Data quality and cleaning"),
                (
                    "table",
                    [
                        ["Check", "Count"],
                        ["Raw records", f"{q['raw_rows']:,}"],
                        ["Missing raw values", str(q["raw_missing_values"])],
                        ["Exact duplicates removed", str(q["duplicates_removed"])],
                        ["Invalid rows removed", str(q["invalid_rows_removed"])],
                        ["Clean records", f"{q['clean_rows']:,}"],
                        [
                            "Demand outliers retained (IQR)",
                            f"{q['high_demand_outliers_retained']:,}",
                        ],
                        ["Zero duration retained", str(q["zero_duration_retained"])],
                    ],
                ),
                (
                    "p",
                    "Second-resolution timestamps are reconstructed from day/time fields. Valid positive extremes are retained. Zero durations and differences between timestamps and reported duration are documented rather than treated as fabricated corrections.",
                ),
            ],
        ),
        (
            "2. Exploratory analysis",
            [
                (
                    "p",
                    f"Apartment locations account for the highest aggregate recorded demand ({location.iloc[0].TotalDemand:,.2f} source units), followed by public areas ({location.iloc[1].TotalDemand:,.2f}). Demand and session volume should both be considered when comparing locations.",
                ),
                ("image", "eda_summary.png"),
                (
                    "table",
                    table_rows(
                        location.head(5),
                        ["Location", "Sessions", "TotalDemand", "MeanDemand"],
                        2,
                    ),
                ),
                (
                    "p",
                    "Hourly and daily demand patterns show variation in usage. The dashboard offers date, location, company and type filters. The correlation table and heatmap in the reports folder describe numerical relationships.",
                ),
            ],
        ),
        (
            "3. Features and evaluation design",
            [
                (
                    "p",
                    "The input features are charger location, type and company, time of session start, and historical completed-session count, mean demand and mean duration for that charger. Calendar variables include hour, day, month, weekday, weekend and cyclic hour/month encodings.",
                ),
                (
                    "p",
                    "Chronological splitting is based on the session start. Training sessions must also end before validation begins. Historical features for validation and test use the frozen training reference and exclude current or later sessions. Numeric missing history is imputed using statistics learned only from training. Categories are one-hot encoded. Actual duration, current demand, end time and user ID are excluded from session-start inputs.",
                ),
                (
                    "table",
                    [
                        ["Split", "Rows", "Start dates"],
                        *[
                            [
                                name.title(),
                                f"{meta['split_rows'][name]:,}",
                                f"{dates[0][:10]} to {dates[1][:10]}",
                            ]
                            for name, dates in meta["split_dates"].items()
                        ],
                    ],
                ),
                (
                    "p",
                    f"{meta['excluded_split_boundary_rows']} sessions crossing the first boundary are excluded from supervised splits. The training median is {meta['threshold']:.2f}, defining High Demand at or above that threshold. The minority class makes up {meta['minority_share']:.2%} of training observations, so oversampling is unnecessary. Random oversampling is implemented for a minority share below 35%.",
                ),
                (
                    "p",
                    "The deployed models are selected using validation RMSE or F1. All reported test results refer to the later held-out partition. The SVM uses a stratified training sample of 8,000 sessions and calibrated probabilities.",
                ),
            ],
        ),
        (
            "4. Regression results",
            [
                (
                    "p",
                    f"{meta['regression_model']} achieved the lowest validation RMSE ({r['Validation RMSE']:.3f}). On the test set, MAE is {r['Test MAE']:.3f}, MSE is {r['Test MSE']:.3f}, RMSE is {r['Test RMSE']:.3f}, and R2 is {r['Test R2']:.3f}.",
                ),
                ("table", table_rows(reg, reg_fields)),
                (
                    "p",
                    "MAE measures typical absolute prediction error. RMSE is sensitive to larger errors. R2 indicates that substantial variability remains unexplained with the available session-start information. The selected model outperforms the median baseline on the test set, and test metrics must be interpreted as estimates rather than guarantees.",
                ),
            ],
        ),
        (
            "5. Classification results",
            [
                (
                    "p",
                    f"{meta['classification_model']} has the highest validation F1 ({c['Validation F1']:.3f}). Test accuracy is {c['Test Accuracy']:.2%}, precision {c['Test Precision']:.3f}, recall {c['Test Recall']:.3f}, F1 {c['Test F1']:.3f} and ROC-AUC {c['Test ROC_AUC']:.3f}.",
                ),
                ("table", table_rows(cls, cls_fields)),
                ("h", "Confusion matrix (selected model)"),
                (
                    "table",
                    [
                        ["Actual / Predicted", "Normal", "High"],
                        *[
                            [idx, str(row.Normal), str(row.High)]
                            for idx, row in pd.read_csv(
                                REPORTS / "confusion_matrix.csv", index_col=0
                            ).iterrows()
                        ],
                    ],
                ),
                (
                    "p",
                    "The classifier can identify many high-demand sessions, but false positives and missed high-demand sessions remain. The ROC and confusion matrix are available in the dashboard.",
                ),
            ],
        ),
        (
            "6. Daily time-series forecasting",
            [
                (
                    "p",
                    "Daily demand is the sum of demand for sessions beginning on each date. The first and last potentially incomplete days are removed. A seasonal naive baseline repeats the value from the same weekday one week earlier; Ridge lag regression uses 1, 7, 14 and 28-day lags, rolling means and weekday cycles.",
                ),
                ("table", table_rows(forecast, forecast_fields)),
                (
                    "p",
                    f"{meta['forecast_model']} has the lowest validation RMSE ({f['Validation RMSE']:.2f}). Its test RMSE is {f['Test RMSE']:.2f} and test R2 is {f['Test R2']:.3f}. The seasonal naive method has a lower test RMSE. The weak out-of-period forecast indicates temporal changes and limits the reliability of planning projections.",
                ),
                (
                    "p",
                    "The selected method generates a 30-day recursive projection following the last complete historical date, saved in future_forecast.csv. The forecast refers to the historical dataset window.",
                ),
            ],
        ),
        (
            "7. Explainability and application",
            [
                (
                    "p",
                    "Historical mean charger demand is the leading permutation and SHAP factor for both models. Time of day and historical duration also matter. The classification model uses charger type among its important predictors. Permutation importance measures held-out performance change, SHAP attributes predictions to encoded features, and LIME approximates local behavior.",
                ),
                ("h", "Regression permutation importance"),
                (
                    "table",
                    table_rows(
                        pd.read_csv(REPORTS / "regression_importance.csv").head(5),
                        ["Feature", "Importance"],
                        3,
                    ),
                ),
                ("h", "Classification permutation importance"),
                (
                    "table",
                    table_rows(
                        pd.read_csv(REPORTS / "classification_importance.csv").head(5),
                        ["Feature", "Importance"],
                        3,
                    ),
                ),
                (
                    "p",
                    "The Streamlit dashboard provides filtered usage analysis, known/new charger predictions, performance comparison, daily forecasting and global/local model explanations. It can calculate SHAP and LIME for a submitted session.",
                ),
                ("h", "Conclusion"),
                (
                    "p",
                    "The models provide useful estimates from the supplied data, with meaningful uncertainty. Additional battery state, charger power, planned charging time, station capacity and newer observations could improve forecasting and operational decisions. See the README and development guide for reproduction and execution.",
                ),
            ],
        ),
    ]
    markdown = [
        "# EV Charging Demand Prediction and Usage Pattern Analysis",
        "**Student: Nikita Kate**",
        "**Project report**",
    ]
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportHeading",
            fontName="Helvetica-Bold",
            fontSize=19,
            leading=23,
            textColor=colors.HexColor(NAVY),
            spaceAfter=14,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportSubheading",
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=16,
            textColor=colors.HexColor(GREEN),
            spaceBefore=9,
            spaceAfter=7,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportBody",
            fontName="Helvetica",
            fontSize=10.5,
            leading=15,
            textColor=colors.HexColor(NAVY),
            spaceAfter=10,
            alignment=TA_LEFT,
        )
    )
    styles.add(
        ParagraphStyle(name="Cell", fontName="Helvetica", fontSize=8, leading=10)
    )
    story = [
        Paragraph(
            "EV Charging Demand Prediction and Usage Pattern Analysis",
            styles["ReportHeading"],
        ),
        Paragraph("Project report | Nikita Kate", styles["ReportSubheading"]),
        Spacer(1, 10),
    ]
    for i, (heading, items) in enumerate(sections):
        if i:
            story.append(PageBreak())
        story.append(Paragraph(heading, styles["ReportHeading"]))
        markdown.append(f"## {heading}")
        for kind, value in items:
            if kind == "p":
                story.append(Paragraph(value, styles["ReportBody"]))
                markdown.append(value)
            elif kind == "h":
                story.append(Paragraph(value, styles["ReportSubheading"]))
                markdown.append(f"### {value}")
            elif kind == "image":
                story.append(
                    Image(str(REPORTS / value), width=6.6 * inch, height=4.4 * inch)
                )
                markdown.append(f"![EDA summary]({value})")
            else:
                column_widths = [1.47 * inch] + [
                    (6.65 - 1.47) * inch / (len(value[0]) - 1)
                ] * (len(value[0]) - 1)
                cell_rows = [
                    [Paragraph(str(cell), styles["Cell"]) for cell in row]
                    for row in value
                ]
                table = Table(
                    cell_rows, colWidths=column_widths, repeatRows=1, hAlign="LEFT"
                )
                table.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d9eee4")),
                            (
                                "ROWBACKGROUNDS",
                                (0, 1),
                                (-1, -1),
                                [colors.white, colors.HexColor("#f3f7f5")],
                            ),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("LINEBELOW", (0, 0), (-1, 0), 1, colors.HexColor(GREEN)),
                            ("TOPPADDING", (0, 0), (-1, -1), 5),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                        ]
                    )
                )
                story.extend([table, Spacer(1, 12)])
                markdown.append(markdown_table(value))
    (REPORTS / "PROJECT_REPORT.md").write_text("\n\n".join(markdown), encoding="utf-8")

    def footer(canvas, doc):
        canvas.setStrokeColor(colors.HexColor("#d7e6df"))
        canvas.line(49, 38, 563, 38)
        canvas.setFont("Helvetica", 9)
        canvas.setFillColor(colors.HexColor(GRAY))
        canvas.drawString(49, 25, "EV Charging Demand | Nikita Kate")
        canvas.drawRightString(563, 25, f"Page {doc.page}")

    document = SimpleDocTemplate(
        str(REPORTS / "Project_Report.pdf"),
        pagesize=(612, 792),
        leftMargin=48,
        rightMargin=48,
        topMargin=44,
        bottomMargin=50,
        title="EV Charging Demand Prediction and Usage Pattern Analysis",
        author="Nikita Kate",
    )
    document.build(story, onFirstPage=footer, onLaterPages=footer)


def rgb(hex_value):
    return RGBColor.from_string(hex_value.lstrip("#"))


def text(slide, content, x, y, w, h, size=22, bold=False, color=NAVY):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = shape.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    for i, line in enumerate(content.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.name = "Aptos"
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = rgb(color)
        p.space_after = Pt(7)
    return shape


def slide_title(prs, title, subtitle=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb("#f8faf9")
    text(slide, title, 0.6, 0.42, 12.2, 0.65, 30, True)
    if subtitle:
        text(slide, subtitle, 0.6, 1.12, 12.0, 0.62, 15, color=GRAY)
    text(
        slide,
        f"Nikita Kate  |  EV Charging Demand                                               {len(prs.slides):02d}",
        0.6,
        7.12,
        12.0,
        0.24,
        10,
        color=GRAY,
    )
    return slide


def slide_table(slide, rows, x=0.65, y=1.8, w=12.02, h=4.8):
    shape = slide.shapes.add_table(
        len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(h)
    )
    table = shape.table
    first_width = 2.75 if len(rows[0]) > 4 else 3.3
    table.columns[0].width = Inches(first_width)
    for i in range(1, len(rows[0])):
        table.columns[i].width = Inches((w - first_width) / (len(rows[0]) - 1))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.text = str(value)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(
                GREEN if i == 0 else ("#e9f3ee" if i % 2 else "#ffffff")
            )
            for p in cell.text_frame.paragraphs:
                p.font.name = "Aptos"
                p.font.size = Pt(14 if i else 13)
                p.font.bold = i == 0
                p.font.color.rgb = rgb("#ffffff" if i == 0 else NAVY)
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
    return table


def add_chart(slide, categories, series, x, y, w, h, chart_type):
    values = CategoryChartData()
    values.categories = list(categories)
    for name, data in series:
        values.add_series(name, list(data))
    chart = slide.shapes.add_chart(
        chart_type, Inches(x), Inches(y), Inches(w), Inches(h), values
    ).chart
    chart.has_legend = len(series) > 1
    if chart.has_legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.font.size = Pt(12)
    chart.category_axis.tick_labels.font.size = Pt(11)
    chart.value_axis.tick_labels.font.size = Pt(11)
    chart.value_axis.has_major_gridlines = True
    for i, item in enumerate(chart.series):
        color = [GREEN, "#456a8b", "#e7a04a"][i % 3]
        if chart_type == XL_CHART_TYPE.LINE:
            item.format.line.color.rgb = rgb(color)
            item.format.line.width = Pt(2.2)
        else:
            item.format.fill.solid()
            item.format.fill.fore_color.rgb = rgb(color)
    return chart


def build_presentation(meta, reg, cls, forecast, location):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    prs.core_properties.title = (
        "EV Charging Demand Prediction and Usage Pattern Analysis"
    )
    prs.core_properties.subject = "Machine learning capstone"
    prs.core_properties.author = "Nikita Kate"
    r, c, f = [
        selected(frame, meta[key])
        for frame, key in [
            (reg, "regression_model"),
            (cls, "classification_model"),
            (forecast, "forecast_model"),
        ]
    ]
    q = meta["quality"]
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(NAVY)
    text(slide, "EV CHARGING", 0.72, 0.62, 10.5, 0.6, 20, True, "#a1dac8")
    text(
        slide,
        "Demand Prediction &\nUsage Pattern Analysis",
        0.72,
        1.62,
        11.9,
        2.1,
        42,
        True,
        "#ffffff",
    )
    text(
        slide,
        "Machine learning capstone  |  Sustainable transportation",
        0.75,
        4.3,
        11.6,
        0.6,
        22,
        color="#d4e8e1",
    )
    text(slide, "Nikita Kate", 0.75, 6.15, 6, 0.55, 24, True, "#a1dac8")
    slide = slide_title(
        prs,
        "Project objectives",
        "Charging Record dataset | September 2021 to September 2022",
    )
    text(slide, f"{q['raw_rows']:,}", 0.75, 1.85, 5, 0.8, 48, True, GREEN)
    text(
        slide,
        "Recorded sessions across 14 location categories",
        0.75,
        2.8,
        5.5,
        1.3,
        24,
    )
    text(
        slide,
        "Analyze where and when charging takes place.\nEstimate session demand at charging start.\nClassify high-demand sessions.\nForecast daily aggregate demand.",
        6.65,
        1.85,
        5.75,
        4.4,
        24,
    )
    slide.notes_slide.notes_text_frame.text = f"Dataset: {DATASET_URL}"
    slide = slide_title(prs, "Data preparation and chronological split")
    slide_table(
        slide,
        [
            ["Quality check", "Records"],
            ["Raw transactions", f"{q['raw_rows']:,}"],
            ["Duplicate records removed", str(q["duplicates_removed"])],
            ["Invalid records removed", str(q["invalid_rows_removed"])],
            ["Cleaned transactions", f"{q['clean_rows']:,}"],
        ],
        y=1.6,
        w=6.1,
        h=3.7,
    )
    text(
        slide,
        "Training      50,835\nValidation    10,929\nTesting        11,027",
        7,
        1.8,
        5.2,
        2.2,
        27,
        True,
        GREEN,
    )
    text(
        slide,
        "35 boundary-crossing sessions excluded from training. Valid high-demand extremes retained.",
        7,
        4.35,
        5.2,
        1.65,
        19,
    )
    slide = slide_title(
        prs,
        "Charging demand by location",
        "Top five locations by aggregate demand (source units)",
    )
    top = location.head(5)
    add_chart(
        slide,
        top.Location,
        [("Demand", top.TotalDemand)],
        0.7,
        1.75,
        8.0,
        4.75,
        XL_CHART_TYPE.COLUMN_CLUSTERED,
    )
    text(
        slide,
        "Apartment and public area locations have the highest aggregate demand.\n\nPer-session demand and session counts provide additional context for capacity decisions.",
        9.0,
        2.0,
        3.65,
        4.65,
        20,
    )
    slide = slide_title(prs, "Session-start feature engineering")
    items = [
        ("Charger context", "Location, company code, charger type code"),
        ("Start time", "Hour, day, month, weekday, weekend, cyclic encodings"),
        ("Completed history", "Charger session count, mean demand, mean duration"),
    ]
    for index, (label, detail) in enumerate(items):
        y = 1.7 + index * 1.45
        text(slide, label, 0.8, y, 3.8, 0.55, 24, True, GREEN)
        text(slide, detail, 4.5, y, 7.8, 0.85, 21)
    text(
        slide,
        "One-hot encoding and training-fitted imputation/scaling. Histories include only strictly earlier completed sessions.",
        0.8,
        6.0,
        11.5,
        0.85,
        16,
        color=GRAY,
    )
    slide = slide_title(
        prs,
        "Regression model comparison",
        f"Selected {meta['regression_model']} by validation RMSE. Test metrics are from the subsequent holdout.",
    )
    rows = table_rows(
        reg,
        ["Model", "Validation RMSE", "Test MAE", "Test MSE", "Test RMSE", "Test R2"],
        3,
    )
    slide_table(slide, rows, y=1.77, h=4.85)
    slide = slide_title(
        prs,
        "High-demand classification",
        f"Training median threshold {meta['threshold']:.2f} | Minority share {meta['minority_share']:.2%} | No oversampling required",
    )
    rows = table_rows(
        cls,
        [
            "Model",
            "Validation F1",
            "Test Accuracy",
            "Test Precision",
            "Test Recall",
            "Test F1",
            "Test ROC_AUC",
        ],
        3,
    )
    slide_table(slide, rows, y=1.77, h=4.85)
    slide = slide_title(
        prs,
        "Daily demand forecasting",
        "28-day chronological test horizon; 30-day future projection",
    )
    holdout = pd.read_csv(REPORTS / "forecast_holdout.csv")
    add_chart(
        slide,
        [date[5:] if i % 4 == 0 else "" for i, date in enumerate(holdout.Date)],
        [
            ("Actual", holdout.Actual),
            ("Seasonal naive", holdout["Seasonal naive"]),
            ("Ridge lag regression", holdout["Ridge lag regression"]),
        ],
        0.6,
        1.85,
        8.6,
        4.7,
        XL_CHART_TYPE.LINE,
    )
    text(
        slide,
        f"Selected by validation\n{meta['forecast_model']}\n\nTest RMSE {f['Test RMSE']:,.0f}\nTest R2 {f['Test R2']:.2f}",
        9.35,
        2.0,
        3.35,
        3.2,
        20,
        True,
    )
    text(
        slide,
        "The seasonal baseline performs better on the final test period. Forecast uncertainty is substantial.",
        9.35,
        5.0,
        3.35,
        1.5,
        16,
    )
    slide = slide_title(
        prs,
        "Explainable AI",
        "Held-out permutation importance and model-agnostic SHAP and LIME",
    )
    importance = pd.read_csv(REPORTS / "regression_importance.csv").head(5).iloc[::-1]
    add_chart(
        slide,
        importance.Feature,
        [("MAE increase", importance.Importance)],
        0.6,
        1.8,
        7.25,
        4.6,
        XL_CHART_TYPE.BAR_CLUSTERED,
    )
    text(
        slide,
        "Historical mean charger demand is the strongest feature for both models.\n\nSHAP measures contributions for encoded inputs. LIME approximates individual predictions locally.",
        8.25,
        1.9,
        4.4,
        4.6,
        21,
    )
    slide = slide_title(prs, "Streamlit dashboard and findings")
    text(slide, "Five interactive pages", 0.75, 1.75, 6.2, 0.55, 24, True, GREEN)
    text(
        slide,
        "Usage overview\nSession prediction\nModel evaluation\nDaily forecast\nExplainability",
        0.75,
        2.45,
        6,
        3.7,
        23,
    )
    text(
        slide,
        f"{r['Test RMSE']:.2f} test regression RMSE\n{c['Test Accuracy']:.1%} test classification accuracy\n{c['Test ROC_AUC']:.3f} test ROC-AUC",
        7.15,
        1.85,
        5.65,
        2.3,
        24,
        True,
        GREEN,
    )
    text(
        slide,
        "The results support historical usage analysis. Individual estimates remain uncertain, and forecasting requires further data before operational planning.",
        7.15,
        4.65,
        5.4,
        1.8,
        20,
    )
    prs.save(REPORTS / "Project_Presentation.pptx")


def main():
    data = inputs()
    build_report(*data)
    build_presentation(*data)
    print("Project report and presentation generated.")


if __name__ == "__main__":
    main()
