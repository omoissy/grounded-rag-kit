"""Entry point for local runs and Hugging Face Spaces: python app.py"""

from grounded_rag.ui import build_ui

demo = build_ui()

if __name__ == "__main__":
    demo.launch()
