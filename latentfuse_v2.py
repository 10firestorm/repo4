# -----------------------------
# LatentFuse v2: Training + Evaluation (Colab-ready, FP16 Fixed)
# -----------------------------
!pip install torch torchvision transformers timm fvcore -q
!pip install git+https://github.com/openai/CLIP.git -q
from fvcore.nn import FlopCountAnalysis, parameter_count
import torch
import torch.nn as nn
from torchvision import models, transforms
from transformers import AutoTokenizer, DistilBertModel
import clip
import time
from torch.utils.data import Dataset, DataLoader

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# -----------------------------
# Dummy Multimodal Dataset
# Replace with COCO / LAION later
# -----------------------------
class DummyDataset(Dataset):
    def __init__(self, n_samples=100):
        self.n_samples = n_samples
        self.images = torch.randn(n_samples,3,224,224)
        self.texts = ["A cat on a sofa" if i%2==0 else "A dog in a garden" for i in range(n_samples)]
        self.labels = torch.tensor([0 if i%2==0 else 1 for i in range(n_samples)])
    def __len__(self):
        return self.n_samples
    def __getitem__(self, idx):
        return self.images[idx], self.texts[idx], self.labels[idx]

dataset = DummyDataset()
loader = DataLoader(dataset, batch_size=8, shuffle=True)

# -----------------------------
# FLOPs Computation Functions (moved outside class)
# -----------------------------
def compute_latentfuse_flops(model):
    model.eval()
    dummy_images = torch.randn(1, 3, 224, 224).to(device)
    dummy_texts = ["A cat on a sofa"]

    with torch.no_grad():
        # Create a dummy tokenizer instance for the model's forward pass
        model.tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
        flops = FlopCountAnalysis(
            model,
            (dummy_images, dummy_texts)
        )
    return flops.total() / 1e9  # GFLOPs

def compute_clip_flops(clip_model):
    clip_model.eval()
    # Convert dummy image to half precision (FP16) to match CLIP model's weights
    dummy_image = torch.randn(1, 3, 224, 224).to(device).half()

    with torch.no_grad():
        flops = FlopCountAnalysis(
            clip_model.visual,
            dummy_image
        )
    return flops.total() / 1e9  # GFLOPs

# -----------------------------
# LatentFuse v2 Model
# -----------------------------
class LatentFuse(nn.Module):
    def __init__(self, embed_dim=256, top_k=16, num_classes=2, n_queries=8, use_fp16=True):
        super().__init__()
        self.use_fp16 = use_fp16

        # Lightweight image encoder
        self.img_enc = models.resnet18(weights=None)
        self.img_enc = nn.Sequential(*list(self.img_enc.children())[:-2])
        self.img_proj = nn.Linear(512, embed_dim)

        # Text encoder
        self.txt_enc = DistilBertModel.from_pretrained('distilbert-base-uncased')
        self.txt_proj = nn.Linear(self.txt_enc.config.hidden_size, embed_dim)
        self.tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')

        # Latent queries
        self.n_queries = n_queries
        self.latent_queries = nn.Parameter(torch.randn(n_queries, embed_dim))

        # Sparse attention
        self.top_k = top_k
        self.attention = nn.MultiheadAttention(embed_dim, num_heads=4, batch_first=True)

        # Classifier
        self.classifier = nn.Linear(embed_dim, num_classes)

    # Token pruning
    def select_top_k(self, x):
        k_eff = min(self.top_k, x.size(1))
        scores = x.norm(dim=-1)
        topk_idx = torch.topk(scores, k=k_eff, dim=1).indices
        batch_idx = torch.arange(x.size(0)).unsqueeze(-1).to(x.device)
        return x[batch_idx, topk_idx]

    # Conditional modality routing
    def encode_image(self, images):
        if images is None or images.numel()==0:
            return None
        feat = self.img_enc(images)
        feat = feat.flatten(2).transpose(1,2)
        feat = self.img_proj(feat)
        return self.select_top_k(feat)

    def encode_text(self, texts):
        if texts is None or len(texts)==0:
            return None
        enc = self.tokenizer(texts, return_tensors='pt', padding=True, truncation=True).to(device)
        feat = self.txt_enc(**enc).last_hidden_state
        feat = self.txt_proj(feat)
        return self.select_top_k(feat)

    def forward(self, images, texts):
        img_slots = self.encode_image(images)
        txt_slots = self.encode_text(texts)

        slots = []
        if img_slots is not None:
            slots.append(img_slots)
        if txt_slots is not None:
            slots.append(txt_slots)
        if len(slots)==0:
            raise ValueError("No modalities provided!")
        x = torch.cat(slots, dim=1)

        queries = self.latent_queries.unsqueeze(0).expand(x.size(0), -1, -1)

        if self.use_fp16 and device=='cuda':
            # ✅ Correct FP16 autocast API
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                fused, _ = self.attention(queries, x, x)
                fused = fused.mean(dim=1)
                logits = self.classifier(fused)
        else:
            fused, _ = self.attention(queries, x, x)
            fused = fused.mean(dim=1)
            logits = self.classifier(fused)
        return logits, x.size(1)

# -----------------------------
# CLIP Baseline
# -----------------------------
clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)

def run_clip(images, texts):
    images_norm = torch.stack([clip_preprocess(transforms.ToPILImage()(img.cpu())) for img in images]).to(device)
    text_tokens = clip.tokenize(texts).to(device)
    with torch.no_grad():
        logits_per_image, _ = clip_model(images_norm, text_tokens)
    pred = logits_per_image.argmax(dim=1)
    tokens = images.numel() // (3*224*224)
    return pred, tokens

# -----------------------------
# Evaluation Function
# -----------------------------
def evaluate(model, loader, is_clip=False):
    all_preds, all_labels = [], []
    total_tokens, total_mem, total_time = 0, 0, 0
    for images, texts, labels in loader:
        images, labels = images.to(device), labels.to(device)
        start = time.time()
        if is_clip:
            preds, tokens = run_clip(images, texts)
        else:
            with torch.no_grad():
                logits, tokens = model(images, texts)
                preds = logits.argmax(dim=1)
        elapsed = time.time() - start
        mem = torch.cuda.memory_allocated()/1024**2 if torch.cuda.is_available() else 0

        all_preds.append(preds)
        all_labels.append(labels)
        total_tokens += tokens
        total_mem += mem
        total_time += elapsed

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    acc = (all_preds == all_labels).float().mean().item()
    return acc, total_time, total_mem, total_tokens


def contrastive_loss(image_embeddings, text_embeddings, temperature=0.07):
    # Normalize embeddings
    image_embeddings = torch.nn.functional.normalize(image_embeddings, p=2, dim=1)
    text_embeddings = torch.nn.functional.normalize(text_embeddings, p=2, dim=1)

    # Compute similarity matrix
    similarity_matrix = torch.matmul(image_embeddings, text_embeddings.T) / temperature

    # Create labels for cross-entropy loss (diagonal elements are positive pairs)
    labels = torch.arange(len(image_embeddings)).to(image_embeddings.device)

    # Compute loss for image-to-text and text-to-image
    loss_i = nn.functional.cross_entropy(similarity_matrix, labels)
    loss_t = nn.functional.cross_entropy(similarity_matrix.T, labels)

    return (loss_i + loss_t) / 2

# -----------------------------
# Training Loop (Demo)
# -----------------------------
latentfuse_model = LatentFuse().to(device)
optimizer = torch.optim.AdamW(latentfuse_model.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()
scaler = torch.cuda.amp.GradScaler() # Initialize GradScaler for mixed precision training

for epoch in range(5):  # 3 epochs demo
    for images, texts, labels in loader:
        images = images.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast(dtype=torch.float16, device_type='cuda'):
            logits, _ = latentfuse_model(images, texts)
            # Contrastive loss between image and text embeddings
            img_emb = latentfuse_model.img_proj(latentfuse_model.img_enc(images).flatten(2).transpose(1,2)).mean(1)
            txt_enc = latentfuse_model.tokenizer(texts, return_tensors='pt', padding=True, truncation=True).to(device)
            txt_emb = latentfuse_model.txt_proj(latentfuse_model.txt_enc(**txt_enc).last_hidden_state).mean(1)
            loss = contrastive_loss(img_emb, txt_emb)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    print(f"Epoch {epoch+1} done, Loss: {loss.item():.4f}")

# -----------------------------
# Evaluate vs CLIP
# -----------------------------
latentfuse_model.eval()
acc_lf, time_lf, mem_lf, tokens_lf = evaluate(latentfuse_model, loader)
acc_clip, time_clip, mem_clip, tokens_clip = evaluate(clip_model, loader, is_clip=True)
lf_flops = compute_latentfuse_flops(latentfuse_model)
clip_flops = compute_clip_flops(clip_model)
# =============================
# FLOPs
# =============================
print("\n===== FLOPs Comparison =====")
print(f"LatentFuse v2 FLOPs : {lf_flops:.2f} GFLOPs")
print(f"CLIP ViT-B/32 FLOPs: {clip_flops:.2f} GFLOPs")


# =============================
# Accuracy
# =============================
print("\n===== Accuracy Comparison =====")
print(f"LatentFuse v2 Accuracy : {acc_lf:.3f}")
print(f"CLIP Accuracy          : {acc_clip:.3f}")


# =============================
# Inference Time
# =============================
print("\n===== Inference Time Comparison =====")
print(f"LatentFuse v2 Time (s) : {time_lf:.3f}")
print(f"CLIP Time (s)          : {time_clip:.3f}")


# =============================
# Memory Usage
# =============================
print("\n===== GPU Memory Usage =====")
print(f"LatentFuse v2 Memory (MB) : {mem_lf:.1f}")
print(f"CLIP Memory (MB)          : {mem_clip:.1f}")


# =============================
# Token Usage
# =============================
print("\n===== Token Usage =====")
print(f"LatentFuse v2 Tokens : {tokens_lf}")
print(f"CLIP Tokens          : {tokens_clip}")
eff_lf = acc_lf / (lf_flops * time_lf * mem_lf * tokens_lf + 1e-8)
eff_clip = acc_clip / (clip_flops * time_clip * mem_clip * tokens_clip + 1e-8)

print("\n===== Overall Efficiency Score =====")
print(f"LatentFuse v2 Efficiency : {eff_lf:.6e}")
print(f"CLIP Efficiency          : {eff_clip:.6e}")
import matplotlib.pyplot as plt
import numpy as np

models = ["LatentFuse v2", "CLIP"]
colors = ["#1f77b4", "#ff7f0e"]  # Blue / Orange

# Populate the metric lists for plotting
accuracy_vals = [acc_lf, acc_clip]
time_vals = [time_lf, time_clip]
memory_vals = [mem_lf, mem_clip]
tokens_vals = [tokens_lf, tokens_clip]
flops_vals = [lf_flops, clip_flops]

metrics = {
    "Accuracy": accuracy_vals,
    "Inference Time (s)": time_vals,
    "Memory (MB)": memory_vals,
    "Tokens Used": tokens_vals,
    "FLOPs (GFLOPs)": flops_vals
}

for title, values in metrics.items():
    plt.figure(figsize=(6,3))
    bars = plt.barh(models, values, color=colors)
    plt.title(title, fontsize=14, weight='bold')
    # Adjust x-label based on whether higher is better (Accuracy) or lower is better (others)
    plt.xlabel(title if "Accuracy" in title else "Lower is better", fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.5)

    # Add value labels
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.01*max(values), bar.get_y() + bar.get_height()/2,
                 f'{width:.3f}' if isinstance(width,float) else f'{width}', va='center', fontsize=10)
    plt.tight_layout()
    plt.show()
