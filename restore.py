import os
import sys
import re
import argparse
import imageio
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from einops import rearrange

# Add FlashVSR to sys.path if likely present but not installed
if os.path.exists("FlashVSR") and "FlashVSR" not in sys.path:
    sys.path.append(os.path.abspath("FlashVSR"))

# These imports will work if FlashVSR is installed or PYTHONPATH is set correctly
try:
    from diffsynth import ModelManager, FlashVSRFullPipeline
    # Try importing from local model_utils first
    try:
        from model_utils import Causal_LQ4x_Proj
    except ImportError:
        # Fallback to utils.utils if in a structure where that exists
        from utils.utils import Causal_LQ4x_Proj
except ImportError:
    print("Error: FlashVSR libraries not found.")
    print("Please ensure you have cloned FlashVSR and installed its dependencies.")
    print("Or set PYTHONPATH to include the FlashVSR directory.")
    print("Example: export PYTHONPATH=$PYTHONPATH:/path/to/FlashVSR")
    exit(1)

def tensor2video(frames: torch.Tensor):
    frames = rearrange(frames, "C T H W -> T H W C")
    frames = ((frames.float() + 1) * 127.5).clip(0, 255).cpu().numpy().astype(np.uint8)
    frames = [Image.fromarray(frame) for frame in frames]
    return frames

def natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'([0-9]+)', os.path.basename(name))]

def list_images_natural(folder: str):
    exts = ('.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG')
    fs = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(exts)]
    fs.sort(key=natural_key)
    return fs

def largest_8n1_leq(n):  # 8n+1
    return 0 if n < 1 else ((n - 1)//8)*8 + 1

def is_video(path):
    return os.path.isfile(path) and path.lower().endswith(('.mp4','.mov','.avi','.mkv'))

def pil_to_tensor_neg1_1(img: Image.Image, dtype=torch.bfloat16, device='cuda'):
    t = torch.from_numpy(np.asarray(img, np.uint8)).to(device=device, dtype=torch.float32)  # HWC
    t = t.permute(2,0,1) / 255.0 * 2.0 - 1.0 # CHW in [-1,1]
    return t.to(dtype)

def save_video(frames, save_path, fps=30, quality=6):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    w = imageio.get_writer(save_path, fps=fps, quality=quality)
    for f in tqdm(frames, desc=f"Saving {os.path.basename(save_path)}"):
        w.append_data(np.array(f))
    w.close()

def compute_scaled_and_target_dims(w0: int, h0: int, scale: int = 4, multiple: int = 128):
    if w0 <= 0 or h0 <= 0:
        raise ValueError("invalid original size")

    sW, sH = w0 * scale, h0 * scale
    tW = max(multiple, (sW // multiple) * multiple)
    tH = max(multiple, (sH // multiple) * multiple)
    return sW, sH, tW, tH

def upscale_then_center_crop(img: Image.Image, scale: int, tW: int, tH: int) -> Image.Image:
    w0, h0 = img.size
    sW, sH = w0 * scale, h0 * scale
    # Resize
    up = img.resize((sW, sH), Image.BICUBIC)
    # Center crop
    l = max(0, (sW - tW) // 2)
    t = max(0, (sH - tH) // 2)
    return up.crop((l, t, l + tW, t + tH))

def prepare_input_tensor(path: str, scale: int = 4, dtype=torch.bfloat16, device='cuda'):
    if os.path.isdir(path):
        paths0 = list_images_natural(path)
        if not paths0:
            raise FileNotFoundError(f"No images in {path}")
        with Image.open(paths0[0]) as _img0:
            w0, h0 = _img0.size
        N0 = len(paths0)
        print(f"[{os.path.basename(path)}] Original Resolution: {w0}x{h0} | Original Frames: {N0}")

        sW, sH, tW, tH = compute_scaled_and_target_dims(w0, h0, scale=scale, multiple=128)
        print(f"[{os.path.basename(path)}] Scaled Resolution (x{scale}): {sW}x{sH} -> Target (128-multiple): {tW}x{tH}")

        paths = paths0 + [paths0[-1]] * 4
        F = largest_8n1_leq(len(paths))
        if F == 0:
            raise RuntimeError(f"Not enough frames after padding in {path}. Got {len(paths)}.")
        paths = paths[:F]
        print(f"[{os.path.basename(path)}] Target Frames (8n-3): {F-4}")

        frames = []
        for p in paths:
            with Image.open(p).convert('RGB') as img:
                img_out = upscale_then_center_crop(img, scale=scale, tW=tW, tH=tH)
            frames.append(pil_to_tensor_neg1_1(img_out, dtype, device))

        vid = torch.stack(frames, 0).permute(1,0,2,3).unsqueeze(0)
        fps = 30
        return vid, tH, tW, F, fps

    if is_video(path):
        rdr = imageio.get_reader(path)
        first = Image.fromarray(rdr.get_data(0)).convert('RGB')
        w0, h0 = first.size

        meta = {}
        try:
            meta = rdr.get_meta_data()
        except Exception:
            pass
        fps_val = meta.get('fps', 30)
        fps = int(round(fps_val)) if isinstance(fps_val, (int, float)) else 30

        def count_frames(r):
            try:
                nf = meta.get('nframes', None)
                if isinstance(nf, int) and nf > 0:
                    return nf
            except Exception:
                pass
            try:
                return r.count_frames()
            except Exception:
                n = 0
                try:
                    while True:
                        r.get_data(n); n += 1
                except Exception:
                    return n

        total = count_frames(rdr)
        if total <= 0:
            rdr.close()
            raise RuntimeError(f"Cannot read frames from {path}")

        print(f"[{os.path.basename(path)}] Original Resolution: {w0}x{h0} | Original Frames: {total} | FPS: {fps}")

        sW, sH, tW, tH = compute_scaled_and_target_dims(w0, h0, scale=scale, multiple=128)
        print(f"[{os.path.basename(path)}] Scaled Resolution (x{scale}): {sW}x{sH} -> Target (128-multiple): {tW}x{tH}")

        idx = list(range(total)) + [total - 1] * 4
        F = largest_8n1_leq(len(idx))
        if F == 0:
            rdr.close()
            raise RuntimeError(f"Not enough frames after padding in {path}. Got {len(idx)}.")
        idx = idx[:F]
        print(f"[{os.path.basename(path)}] Target Frames (8n-3): {F-4}")

        frames = []
        try:
            for i in tqdm(idx, desc="Loading frames"):
                img = Image.fromarray(rdr.get_data(i)).convert('RGB')
                img_out = upscale_then_center_crop(img, scale=scale, tW=tW, tH=tH)
                frames.append(pil_to_tensor_neg1_1(img_out, dtype, device))
        finally:
            try:
                rdr.close()
            except Exception:
                pass

        vid = torch.stack(frames, 0).permute(1,0,2,3).unsqueeze(0)   # 1 C F H W
        return vid, tH, tW, F, fps

    raise ValueError(f"Unsupported input: {path}")

def init_pipeline(model_path):
    print(f"Initializing pipeline on {torch.cuda.get_device_name(torch.cuda.current_device())}...")
    mm = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    
    # Check model paths
    dmd_path = os.path.join(model_path, "diffusion_pytorch_model_streaming_dmd.safetensors")
    vae_path = os.path.join(model_path, "Wan2.1_VAE.pth")
    lq_path = os.path.join(model_path, "LQ_proj_in.ckpt")
    
    if not os.path.exists(dmd_path) or not os.path.exists(vae_path):
         raise FileNotFoundError(f"Model weights not found in {model_path}. Please download them.")

    mm.load_models([dmd_path, vae_path])
    
    pipe = FlashVSRFullPipeline.from_model_manager(mm, device="cuda")
    pipe.denoising_model().LQ_proj_in = Causal_LQ4x_Proj(in_dim=3, out_dim=1536, layer_num=1).to("cuda", dtype=torch.bfloat16)
    
    if os.path.exists(lq_path):
        print(f"Loading LQ_proj_in from {lq_path}")
        pipe.denoising_model().LQ_proj_in.load_state_dict(torch.load(lq_path, map_location="cpu"), strict=True)
    else:
        print(f"Warning: {lq_path} not found. Using initialized weights.")

    pipe.denoising_model().LQ_proj_in.to('cuda')
    pipe.vae.model.encoder = None
    pipe.vae.model.conv1 = None
    pipe.to('cuda')
    pipe.enable_vram_management(num_persistent_param_in_dit=None)
    pipe.init_cross_kv()
    pipe.load_models_to_device(["dit","vae"])
    return pipe

def process_item(pipe, input_path, output_folder, sparse_ratio, local_range, seed=0):
    name = os.path.basename(input_path.rstrip('/'))
    if name.startswith('.'):
        return

    try:
        scale = 4
        dtype = torch.bfloat16
        device = 'cuda'
        
        LQ, th, tw, F, fps = prepare_input_tensor(input_path, scale=scale, dtype=dtype, device=device)
        
        print(f"Processing {name}...")
        # Using default parameters suitable for the described use case
        # local_range=9 for sharper details as requested (blurry video)
        # sparse_ratio=2.0 for stability
        
        video = pipe(
            prompt="", 
            negative_prompt="", 
            cfg_scale=1.0, 
            num_inference_steps=1, 
            seed=seed,
            tiled=False, # Disable tiling for speed, enable for VRAM saving
            LQ_video=LQ, 
            num_frames=F, 
            height=th, 
            width=tw, 
            is_full_block=False, 
            if_buffer=True,
            topk_ratio=sparse_ratio*768*1280/(th*tw),
            kv_ratio=3.0,
            local_range=local_range, 
            color_fix=True,
        )
        video = tensor2video(video)
        output_path = os.path.join(output_folder, f"Enhanced_{name.split('.')[0]}.mp4")
        save_video(video, output_path, fps=fps, quality=6)
        print(f"Saved to {output_path}")
        
    except Exception as e:
        print(f"[Error] Failed to process {name}: {e}")
        import traceback
        traceback.print_exc()

def main():
    parser = argparse.ArgumentParser(description="FlashVSR Video Restoration Pipeline")
    parser.add_argument("--input", "-i", type=str, required=True, help="Input video file or folder")
    parser.add_argument("--output", "-o", type=str, required=True, help="Output folder")
    parser.add_argument("--model_path", type=str, default="./FlashVSR-v1.1", help="Path to FlashVSR-v1.1 weights")
    parser.add_argument("--sparse_ratio", type=float, default=2.0, help="Sparse ratio (1.5 faster, 2.0 stable)")
    parser.add_argument("--local_range", type=int, default=9, help="Local range (9 sharper, 11 stable)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("Error: CUDA is not available. FlashVSR requires a GPU.")
        return

    os.makedirs(args.output, exist_ok=True)

    pipe = init_pipeline(args.model_path)

    if os.path.isdir(args.input):
        files = sorted([os.path.join(args.input, f) for f in os.listdir(args.input) if is_video(os.path.join(args.input, f))])
        print(f"Found {len(files)} videos in {args.input}")
        for f in files:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            process_item(pipe, f, args.output, args.sparse_ratio, args.local_range, args.seed)
    elif is_video(args.input):
        process_item(pipe, args.input, args.output, args.sparse_ratio, args.local_range, args.seed)
    else:
        print(f"Error: Input {args.input} is not a valid video file or directory.")

if __name__ == "__main__":
    main()
