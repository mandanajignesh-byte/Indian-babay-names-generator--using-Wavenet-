---
title: Indian Baby Name Generator
emoji: 🇮🇳
colorFrom: orange
colorTo: green
sdk: gradio
sdk_version: 4.0.0
app_file: app.py
pinned: false
---

# 🇮🇳 Indian Baby Name Generator (WaveNet)

A character-level language model built **from scratch** using **WaveNet architecture** in PyTorch.

## 🏗️ Architecture
- WaveNet hierarchical model (3 levels)
- Block size: 8 characters context
- Embedding dim: 10
- Hidden dim: 100
- Total parameters: 45,597
- BatchNorm + Tanh activations

## 📊 Results
- Train Loss: 1.78
- Val Loss: 1.82
- Trained on 58,183 Indian names

## 🛠️ Built With
- PyTorch (from scratch, no nn.Module)
- Gradio
- Inspired by Andrej Karpathy's makemore series
