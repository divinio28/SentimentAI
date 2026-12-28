"""Interface web bilingue construite avec Gradio."""

from __future__ import annotations

import base64
import logging
from html import escape
from pathlib import Path
from typing import Any

import gradio as gr

from src.api import INFERENCE_QUEUE, SentimentAPI, register_endpoints
from src.errors import SentimentAIError
from src.language import (
    DEFAULT_LANGUAGE,
    EXAMPLES,
    LANGUAGE_CHOICES,
    translate,
    translate_error,
    translate_label,
)

logger = logging.getLogger(__name__)

ASSETS = Path(__file__).resolve().parent.parent / "assets"
LOGO_PATH = ASSETS / "logo.png"
CSS_PATH = ASSETS / "style.css"

THEME = gr.themes.Default(
    primary_hue=gr.themes.colors.blue,
    secondary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_md,
    font=["system-ui", "Segoe UI", "Roboto", "Helvetica Neue", "Arial", "sans-serif"],
).set(
    body_text_color_subdued="*neutral_500",
    block_info_text_color="*neutral_500",
    button_primary_background_fill="*primary_700",
    button_primary_background_fill_hover="*primary_800",
)

# Dernière analyse affichée : {"result": ...}, {"error": ...} ou None. Elle est conservée
# pour pouvoir la retraduire sans relancer le modèle.
Outcome = dict[str, Any] | None

TABLE_TEXT_LENGTH = 200


def build_interface(api: SentimentAPI) -> gr.Blocks:
    """Assemble l'interface et déclare les endpoints de l'API."""
    lang = DEFAULT_LANGUAGE
    with gr.Blocks(title="SentimentAI", analytics_enabled=False) as demo:
        with gr.Row(elem_id="topbar"):
            header = gr.HTML(render_header(lang), elem_id="brand")
            language = gr.Radio(
                LANGUAGE_CHOICES,
                value=lang,
                label=translate(lang, "language_label"),
                elem_id="language",
                min_width=270,
                scale=0,
            )

        with gr.Tab(translate(lang, "tab_single")) as single_tab:
            with gr.Row(equal_height=False):
                with gr.Column():
                    text = gr.Textbox(**_text_props(lang), lines=6, max_lines=14, autofocus=True)
                    with gr.Row():
                        clear = gr.Button(translate(lang, "clear_button"), min_width=100, scale=1)
                        analyze = gr.Button(
                            translate(lang, "analyze_button"),
                            variant="primary",
                            min_width=200,
                            scale=2,
                        )
                with gr.Column():
                    result = gr.HTML(render_outcome(None, lang))
                    outcome = gr.State(None)
            example_tone = gr.Textbox(visible=False)
            examples = gr.Dataset(
                components=[text, example_tone],
                samples=_example_rows(lang),
                headers=_example_headers(lang),
                label=translate(lang, "examples_label"),
                type="index",
            )

        with gr.Tab(translate(lang, "tab_batch")) as batch_tab:
            limit = api.model_info()["max_batch_items"]
            batch_text = gr.Textbox(**_batch_props(lang, limit), lines=7, max_lines=16)
            batch_button = gr.Button(translate(lang, "batch_button"), variant="primary")
            batch_status = gr.HTML(visible=False)
            batch_table = gr.Dataframe(
                visible=False,
                interactive=False,
                wrap=True,
                column_widths=["55%", "30%", "15%"],
                elem_id="batch-table",
            )
            batch_outcome = gr.State(None)

        with gr.Tab(translate(lang, "tab_about")) as about_tab:
            about = gr.Markdown(render_about(api.model_info(), lang))

        def analyze_text(value: str, selected: str) -> tuple[Outcome, str]:
            new_outcome = _run(lambda: api.predict(value))
            return new_outcome, render_outcome(new_outcome, selected)

        def analyze_example(index: int, selected: str) -> tuple[str, Outcome, str]:
            value = EXAMPLES[index][0]
            return value, *analyze_text(value, selected)

        def analyze_batch(value: str, selected: str) -> tuple[Outcome, Any, Any]:
            lines = [line for line in value.splitlines() if line.strip()]
            new_outcome = _run(lambda: api.predict_batch(lines))
            return new_outcome, *_batch_updates(new_outcome, selected)

        def change_language(selected: str, last: Outcome, last_batch: Outcome) -> list[Any]:
            return [
                render_header(selected),
                gr.update(label=translate(selected, "language_label")),
                gr.update(label=translate(selected, "tab_single")),
                gr.update(label=translate(selected, "tab_batch")),
                gr.update(label=translate(selected, "tab_about")),
                gr.update(**_text_props(selected)),
                translate(selected, "clear_button"),
                translate(selected, "analyze_button"),
                gr.update(
                    samples=_example_rows(selected),
                    headers=_example_headers(selected),
                    label=translate(selected, "examples_label"),
                ),
                render_outcome(last, selected),
                gr.update(**_batch_props(selected, limit)),
                translate(selected, "batch_button"),
                *_batch_updates(last_batch, selected),
                render_about(api.model_info(), selected),
            ]

        inference: dict[str, Any] = {
            "concurrency_id": INFERENCE_QUEUE,
            "concurrency_limit": 1,
            "api_visibility": "private",
        }
        analyze.click(analyze_text, [text, language], [outcome, result], **inference)
        examples.click(analyze_example, [examples, language], [text, outcome, result], **inference)
        batch_button.click(
            analyze_batch,
            [batch_text, language],
            [batch_outcome, batch_status, batch_table],
            **inference,
        )
        clear.click(
            lambda selected: ("", None, render_outcome(None, selected)),
            [language],
            [text, outcome, result],
            api_visibility="private",
        )
        language.change(
            change_language,
            [language, outcome, batch_outcome],
            [
                header,
                language,
                single_tab,
                batch_tab,
                about_tab,
                text,
                clear,
                analyze,
                examples,
                result,
                batch_text,
                batch_button,
                batch_status,
                batch_table,
                about,
            ],
            api_visibility="private",
            show_progress="hidden",
        )
        register_endpoints(api)
    return demo


def _run(call: Any) -> dict[str, Any]:
    """Exécute une analyse et transforme toute erreur en message affichable."""
    try:
        return {"result": call()}
    except SentimentAIError as error:
        return {"error": error.to_dict()}
    except gr.Error:  # par exemple un quota ZeroGPU épuisé : Gradio affiche son message
        raise
    except Exception:
        logger.exception("Erreur inattendue dans l'interface")
        return {"error": SentimentAIError().to_dict()}


# --- Propriétés traduites des composants -------------------------------------------------


def _text_props(lang: str) -> dict[str, str]:
    return {
        "label": translate(lang, "input_label"),
        "placeholder": translate(lang, "input_placeholder"),
    }


def _batch_props(lang: str, limit: int) -> dict[str, str]:
    return {
        "label": translate(lang, "batch_label"),
        "placeholder": translate(lang, "batch_placeholder"),
        "info": translate(lang, "batch_info", limit=limit),
    }


def _example_rows(lang: str) -> list[list[str]]:
    return [[text, translate_label(lang, tone)] for text, tone in EXAMPLES]


def _example_headers(lang: str) -> list[str]:
    return [translate(lang, "example_text"), translate(lang, "example_tone")]


def _batch_updates(outcome: Outcome, lang: str) -> tuple[Any, Any]:
    """Mises à jour du bandeau d'état et du tableau de l'analyse multiple."""
    if outcome is None:
        return gr.update(visible=False), gr.update(visible=False)
    if "error" in outcome:
        return (
            gr.update(value=render_error(outcome["error"], lang), visible=True),
            gr.update(visible=False),
        )
    result = outcome["result"]
    summary = translate(
        lang,
        "batch_summary",
        succeeded=result["succeeded"],
        failed=result["failed"],
        duration=_number(result["processing_time_ms"], lang),
    )
    return (
        gr.update(value=f'<p class="sa-summary">{escape(summary)}</p>', visible=True),
        gr.update(
            value={"headers": _batch_headers(lang), "data": batch_rows(result["results"], lang)},
            label=translate(lang, "batch_table"),
            visible=True,
        ),
    )


def _batch_headers(lang: str) -> list[str]:
    return [translate(lang, f"column_{name}") for name in ("text", "sentiment", "confidence")]


def batch_rows(results: list[dict[str, Any]], lang: str) -> list[list[str]]:
    """Lignes du tableau : texte, classe (ou motif de l'erreur) et confiance."""
    rows = []
    for item in results:
        if "error" in item:
            rows.append([_shorten(str(item["text"])), translate_error(lang, item["error"]), "–"])
        else:
            rows.append(
                [
                    _shorten(item["text"]),
                    translate_label(lang, item["sentiment"]),
                    _percent(item["confidence"], lang),
                ]
            )
    return rows


def _shorten(text: str) -> str:
    """Abrège un long texte pour l'affichage en tableau uniquement."""
    return text if len(text) <= TABLE_TEXT_LENGTH else text[: TABLE_TEXT_LENGTH - 1] + "…"


# --- Rendu HTML : tout texte saisi par l'utilisateur est échappé -------------------------


def render_header(lang: str) -> str:
    logo = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return (
        f'<div class="sa-brand"><img src="data:image/png;base64,{logo}" alt="" width="52" '
        f'height="52"><div><h1>SentimentAI</h1><p>{escape(translate(lang, "tagline"))}</p>'
        "</div></div>"
    )


def render_outcome(outcome: Outcome, lang: str) -> str:
    if outcome is None:
        message = escape(translate(lang, "result_empty"))
        return f'<div class="sa-card sa-placeholder"><p>{message}</p></div>'
    if "error" in outcome:
        return render_error(outcome["error"], lang)
    return render_prediction(outcome["result"], lang)


def render_error(error: dict[str, Any], lang: str) -> str:
    return (
        f'<div class="sa-card sa-error" role="alert"><h2>{escape(translate(lang, "error_heading"))}'
        f"</h2><p>{escape(translate_error(lang, error))}</p></div>"
    )


def render_prediction(result: dict[str, Any], lang: str) -> str:
    def tr(key: str) -> str:
        return escape(translate(lang, key))

    bars = "".join(
        _render_bar(label, value, label == result["sentiment"], lang)
        for label, value in result["probabilities"].items()
    )
    sentiment = escape(translate_label(lang, result["sentiment"]))
    return (
        '<div class="sa-card" role="status">'
        f"<h2>{tr('result_heading')}</h2>"
        f'<div class="sa-verdict"><strong>{sentiment}</strong>'
        f"<span>{tr('confidence')} <b>{_percent(result['confidence'], lang)}</b></span></div>"
        f"<h2>{tr('probabilities')}</h2>{bars}"
        f'<h2>{tr("analyzed_text")}</h2><p class="sa-text">{escape(result["text"])}</p>'
        f'<p class="sa-time">{tr("duration")} '
        f"{_number(result['processing_time_ms'], lang)} ms</p></div>"
    )


def _render_bar(label: str, value: float, selected: bool, lang: str) -> str:
    css_class = "sa-bar sa-selected" if selected else "sa-bar"
    return (
        f'<div class="{css_class}"><span>{escape(translate_label(lang, label))}</span>'
        f'<div class="sa-track"><i style="width:{value * 100:.2f}%"></i></div>'
        f"<span>{_percent(value, lang)}</span></div>"
    )


def render_about(info: dict[str, Any], lang: str) -> str:
    return translate(lang, "about", model_table=_render_model_table(info, lang))


def _render_model_table(info: dict[str, Any], lang: str) -> str:
    if not info["available"]:
        return f"`{info['model_id']}`\n\n{translate(lang, 'model_down')}"
    limits = translate(
        lang, "model_limits_value", characters=info["max_characters"], tokens=info["max_tokens"]
    )
    rows = [
        ("model_id", f"`{info['model_id']}`"),
        ("model_revision", f"`{info['revision'] or 'main'}`"),
        ("model_classes", ", ".join(translate_label(lang, label) for label in info["labels"])),
        ("model_limits", limits),
        ("model_device", info["device"].upper()),
    ]
    lines = [f"| {translate(lang, key)} | {value} |" for key, value in rows]
    return "\n".join([lines[0], "|---|---|", *lines[1:]])


def _number(value: float, lang: str) -> str:
    text = f"{value:.1f}"
    return text.replace(".", ",") if lang == "fr" else text


def _percent(value: float, lang: str) -> str:
    return _number(value * 100, lang) + (" %" if lang == "fr" else "%")
