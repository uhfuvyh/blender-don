# 3D Scene-to-HOI Studio

End-to-end pipeline connecting **Image-to-3D (`PartCrafter-Scene`)** and **Human-Object Interaction Motion Diffusion (`hoifhli_release`)** with a **GPU Physics Refiner**, **Gradio Web UI**, and **Blender 4.2** automated rendering.

---

## Why Model Weights Are Not in Git
GitHub blocks files larger than **100 MB**. Several required checkpoints exceed that limit (`PartCrafter-Scene` transformer is ~2.75 GB, `SMPLX_*.pkl` are ~519 MB each, and `hoifhli_release` weights are ~90–101 MB each), so they are excluded in `.gitignore`.

- **Auto-downloaded at runtime:** `PartCrafter-Scene` weights download automatically from HuggingFace (`wgsxm/PartCrafter-Scene`) on first Image-to-3D run.
- **Copy manually to any new laptop:** Copy these two folders from your main machine (via USB or Google Drive):
  1. `hoifhli_release/data/smpl_all_models/`
  2. `hoifhli_release/experiments/` (contains `navi_release/weights/`, `cnet_release/weights/`, `rnet_release/weights/`, `fnet_release/weights/`)

---

## Setup on a New Laptop (Python 3.11 + NVIDIA GPU)

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd <repo-folder>
   ```

2. **Create a Python 3.11 environment & install dependencies**
   ```bash
   conda create -n hoi python=3.11 -y
   conda activate hoi

   pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
   pip install --no-deps torch-cluster -f https://data.pyg.org/whl/torch-2.5.1+cu121.html
   pip install --no-deps --extra-index-url https://miropsota.github.io/torch_packages_builder pytorch3d==0.7.8+pt2.5.1cu121
   pip install -r requirements.txt

   pip install git+https://github.com/openai/CLIP.git
   pip install --no-deps git+https://github.com/nghorbani/human_body_prior
   pip install --no-build-isolation git+https://github.com/otaheri/chamfer_distance
   pip install git+https://github.com/otaheri/bps_torch
   ```
   *(If `torch-sdf` isn't compiled on your system, `bridge_pipeline/torchsdf_fallback.py` is included as a drop-in pure-PyTorch CUDA fallback.)*

3. **Install Blender 4.2+**
   - Windows: install Blender 4.2 LTS (or pass `--blender_exe "C:\Program Files\Blender Foundation\Blender 4.2\blender.exe"`).
   - Linux/Colab: see `colab_demo.ipynb` Cell 2.

4. **Copy the excluded model folders** (`hoifhli_release/data/smpl_all_models/` and `hoifhli_release/experiments/*/weights/`) into place.

---

## Running the Gradio Web UI

```bash
python bridge_pipeline/web_app.py --host 127.0.0.1 --port 7860
```
Open `http://127.0.0.1:7860` in your browser.

---

## Running on Google Colab

See `colab_demo.ipynb` for the 4-cell setup (Drive sync, automated dependency + Blender 4.2.3 install, and public `*.gradio.live` Web UI).
