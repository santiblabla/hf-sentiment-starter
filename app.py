import os
import gradio as gr
from transformers import pipeline

MODEL_NAME = os.getenv("HF_MODEL_ID", "nlptown/bert-base-multilingual-uncased-sentiment")
classifier = pipeline("sentiment-analysis", model=MODEL_NAME)

def analyze(text: str) -> str:
    if not text or not text.strip():
        return "Escribe un texto o reseña para analizar."
    result = classifier(text)[0]
    return f"Etiqueta: {result['label']} | Confianza: {result['score']:.2%}"

demo = gr.Interface(
    fn=analyze,
    inputs=gr.Textbox(
        lines=3,
        label="Texto o reseña",
        placeholder="Ej: El envío llegó rápido pero la caja venía rota.",
    ),
    outputs=gr.Textbox(label="Resultado"),
    title="Clasificador de reseñas (Hugging Face)",
    description=f"Modelo actual: {MODEL_NAME}",
)

if __name__ == "__main__":
    demo.launch()