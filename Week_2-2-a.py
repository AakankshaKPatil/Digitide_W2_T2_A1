# Assignment 1: Hugging Face Model Exploration
# Topic 2: Open Source LLMs & Local Setup
"""
This script:
1. Installs required libraries (torch, transformers).
2. Loads a small open-source model from Hugging Face.
3. Runs a simple text classification task.
4. Saves the output in a webpage format (HTML).
"""

import os
import subprocess

# Step 1: Install dependencies if not already installed
try:
    import torch
    from transformers import pipeline
except ImportError:
    subprocess.check_call(["pip", "install", "torch", "transformers"])
    import torch
    from transformers import pipeline

# Step 2: Load a small open-source model for sentiment analysis
classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

# Step 3: Test input text
test_text = "I really enjoyed learning about open-source large language models!"
result = classifier(test_text)[0]  # Get first prediction

# Step 4: Generate HTML output
html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Hugging Face Model Exploration</title>
    <style>
        body {{ font-family: Arial, sans-serif; background: #eef2f7; padding: 20px; }}
        .card {{ background: white; padding: 20px; border-radius: 12px; 
                 box-shadow: 0 4px 6px rgba(0,0,0,0.1); width: 600px; margin: auto; }}
        h2 {{ color: #2c3e50; }}
        p {{ font-size: 16px; }}
        .POSITIVE {{ color: green; font-weight: bold; }}
        .NEGATIVE {{ color: red; font-weight: bold; }}
    </style>
</head>
<body>
    <div class="card">
        <h2>Assignment 1: Hugging Face Model Exploration</h2>
        <p><b>Model Used:</b> distilbert-base-uncased-finetuned-sst-2-english</p>
        <p><b>Input Text:</b> "{test_text}"</p>
        <p><b>Prediction:</b> <span class="{result['label']}">{result['label']}</span> 
           (Confidence: {result['score']:.4f})</p>
    </div>
</body>
</html>
"""

# Save output to HTML file
with open("model_output.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("✅ Output saved to 'model_output.html'. Open this file in your browser to see the results.")
