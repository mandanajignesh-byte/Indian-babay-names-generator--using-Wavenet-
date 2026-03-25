
import gradio as gr
import torch
import torch.nn.functional as F
import pickle

class Embedding:
    def __init__(self, vocab_size, emb_dim):
        self.weight = torch.randn((vocab_size, emb_dim))
    def __call__(self, x):
        return self.weight[x]
    def parameters(self):
        return [self.weight]

class FlattenConsecutive:
    def __init__(self, n):
        self.n = n
    def __call__(self, x):
        B, T, C = x.shape
        x = x.view(B, T//self.n, C*self.n)
        if x.shape[1] == 1:
            x = x.squeeze(1)
        return x
    def parameters(self):
        return []

class Linear:
    def __init__(self, fan_in, fan_out, bias=True):
        self.weight = torch.randn((fan_in, fan_out)) / fan_in**0.5
        self.bias   = torch.zeros(fan_out) if bias else None
    def __call__(self, x):
        self.out = x @ self.weight
        if self.bias is not None:
            self.out += self.bias
        return self.out
    def parameters(self):
        return [self.weight] + ([] if self.bias is None else [self.bias])

class BatchNorm1d:
    def __init__(self, dim, eps=1e-5, momentum=0.1):
        self.eps          = eps
        self.momentum     = momentum
        self.training     = False
        self.gamma        = torch.ones(dim)
        self.beta         = torch.zeros(dim)
        self.running_mean = torch.zeros(dim)
        self.running_var  = torch.ones(dim)
    def __call__(self, x):
        xhat     = (x - self.running_mean) / torch.sqrt(self.running_var + self.eps)
        self.out = self.gamma * xhat + self.beta
        return self.out
    def parameters(self):
        return [self.gamma, self.beta]

class Tanh:
    def __call__(self, x):
        return torch.tanh(x)
    def parameters(self):
        return []

with open("wavenet_indian_names.pkl", "rb") as f:
    data = pickle.load(f)

stoi       = data["stoi"]
itos       = data["itos"]
block_size = data["block_size"]
emb_dim    = data["emb_dim"]
hidden_dim = data["hidden_dim"]
vocab_size = data["vocab_size"]

model = [
    Embedding(vocab_size, emb_dim),
    FlattenConsecutive(2), Linear(emb_dim*2,    hidden_dim, bias=False), BatchNorm1d(hidden_dim), Tanh(),
    FlattenConsecutive(2), Linear(hidden_dim*2, hidden_dim, bias=False), BatchNorm1d(hidden_dim), Tanh(),
    FlattenConsecutive(2), Linear(hidden_dim*2, hidden_dim, bias=False), BatchNorm1d(hidden_dim), Tanh(),
    Linear(hidden_dim, vocab_size),
]

parameters = [p for layer in model for p in layer.parameters()]
for p, saved in zip(parameters, data["model_params"]):
    p.data = saved

def generate_names(num_names, min_len, max_len):
    results  = []
    seen     = set()
    g = torch.Generator().manual_seed(torch.randint(0, 99999, (1,)).item())

    while len(results) < num_names:
        out     = []
        context = [0] * block_size
        while True:
            x = model[0](torch.tensor([context]))
            for layer in model[1:]:
                x = layer(x)
            probs = F.softmax(x, dim=1)
            ix    = torch.multinomial(probs, num_samples=1, generator=g).item()
            context = context[1:] + [ix]
            out.append(ix)
            if ix == 0:
                break
        name = "".join(itos[i] for i in out[:-1])
        if min_len <= len(name) <= max_len and name not in seen:
            seen.add(name)
            results.append(name.capitalize())

    return "\n".join(results)

with gr.Blocks(title="Indian Baby Name Generator") as demo:
    gr.Markdown("# 🇮🇳 Indian Baby Name Generator")
    gr.Markdown("Generate unique Indian baby names using a **WaveNet** model trained on 58,000+ Indian names — built from scratch with PyTorch!")
    with gr.Row():
        num_names = gr.Slider(1, 50, value=10, step=1, label="Number of Names")
        min_len   = gr.Slider(3, 8,  value=4,  step=1, label="Min Length")
        max_len   = gr.Slider(5, 15, value=10, step=1, label="Max Length")
    btn    = gr.Button("✨ Generate Names", variant="primary")
    output = gr.Textbox(label="Generated Names", lines=15)
    btn.click(fn=generate_names, inputs=[num_names, min_len, max_len], outputs=output)
    gr.Markdown("---")
    gr.Markdown("Built by **Jignesh** | WaveNet | 58,183 Indian names | Val loss: 1.82")

demo.launch()
