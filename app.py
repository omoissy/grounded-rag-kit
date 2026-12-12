"""Entry point for the local Gradio demo: python app.py"""

from grounded_rag.ui import build_ui

demo = build_ui()

if __name__ == "__main__":
    demo.launch()
