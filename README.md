# LatentFuse v2 🚀

**LatentFuse v2** is a **lightweight, multimodal fusion framework** for image-text tasks. It combines **image encoders**, **text encoders**, and **latent queries** with **sparse attention** for efficient multimodal understanding. This repository includes a **Colab-ready implementation**, FP16 mixed-precision training, and evaluation against **CLIP ViT-B/32**.

## Features ✨

* Lightweight image encoder (ResNet-18 backbone)
* Text encoder (DistilBERT)
* Latent queries with sparse attention
* Contrastive learning for image-text alignment
* Mixed precision training (FP16) for speed and memory efficiency
* Evaluation metrics:

  * FLOPs (GFLOPs)
  * Accuracy
  * Inference time
  * GPU memory usage
  * Tokens used
* Colab-ready with dummy dataset, easily switchable to COCO/LAION datasets

---

## Installation ⚡

Run in **Google Colab**:

```bash
!pip install torch torchvision transformers timm fvcore -q
!pip install git+https://github.com/openai/CLIP.git -q
```

Make sure **CUDA** is enabled for FP16 mixed-precision training.

---

## Usage 🛠

### 1. Dataset

A dummy multimodal dataset is included:

```python
dataset = DummyDataset(n_samples=100)
loader = DataLoader(dataset, batch_size=8, shuffle=True)
```

> Replace `DummyDataset` with **COCO/LAION dataset** for real training.

---

### 2. Training

```python
latentfuse_model = LatentFuse().to(device)
optimizer = torch.optim.AdamW(latentfuse_model.parameters(), lr=1e-4)
scaler = torch.cuda.amp.GradScaler()  # FP16 mixed precision

for epoch in range(5):
    for images, texts, labels in loader:
        images = images.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast(dtype=torch.float16, device_type='cuda'):
            logits, _ = latentfuse_model(images, texts)
            img_emb = latentfuse_model.img_proj(latentfuse_model.img_enc(images).flatten(2).transpose(1,2)).mean(1)
            txt_enc = latentfuse_model.tokenizer(texts, return_tensors='pt', padding=True, truncation=True).to(device)
            txt_emb = latentfuse_model.txt_proj(latentfuse_model.txt_enc(**txt_enc).last_hidden_state).mean(1)
            loss = contrastive_loss(img_emb, txt_emb)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    print(f"Epoch {epoch+1} done, Loss: {loss.item():.4f}")
```

---

### 3. Evaluation vs CLIP

```python
acc_lf, time_lf, mem_lf, tokens_lf = evaluate(latentfuse_model, loader)
acc_clip, time_clip, mem_clip, tokens_clip = evaluate(clip_model, loader, is_clip=True)
lf_flops = compute_latentfuse_flops(latentfuse_model)
clip_flops = compute_clip_flops(clip_model)
```

---

### 4. Metrics & Visualization

```python
metrics = {
    "Accuracy": [acc_lf, acc_clip],
    "Inference Time (s)": [time_lf, time_clip],
    "Memory (MB)": [mem_lf, mem_clip],
    "Tokens Used": [tokens_lf, tokens_clip],
    "FLOPs (GFLOPs)": [lf_flops, clip_flops]
}

models = ["LatentFuse v2", "CLIP"]

for title, values in metrics.items():
    plt.figure(figsize=(6,3))
    bars = plt.barh(models, values, color=["#1f77b4", "#ff7f0e"])
    plt.title(title, fontsize=14, weight='bold')
    plt.xlabel(title if "Accuracy" in title else "Lower is better", fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.01*max(values), bar.get_y() + bar.get_height()/2,
                 f'{width:.3f}' if isinstance(width,float) else f'{width}', va='center', fontsize=10)
    plt.tight_layout()
    plt.show()
```

---

## Future Improvements 🚀

* Integrate **BLIP-2** as an additional baseline
* Train on **large-scale datasets** like COCO/LAION
* Add configurable latent queries & attention heads
* Support multi-GPU training for scalability

---

## License 📄

MIT License – for **educational and research purposes only**.

