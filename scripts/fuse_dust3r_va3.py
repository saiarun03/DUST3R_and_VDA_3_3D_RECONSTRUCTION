import os
import cv2
import torch
import numpy as np
import open3d as o3d

# ============================
# CONFIG
# ============================
VIDEO_PATH = "/tmp/IMG_8288.mp4"
FRAMES_DIR = "/tmp/frames"
DEPTH_CKPT = "/tmp/Depth-Anything-V2/checkpoints/depth_anything_v2_vitl.pth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(FRAMES_DIR, exist_ok=True)

print("[INFO] Using device:", DEVICE)

# ============================
# 1. Extract TWO frames
# ============================
cap = cv2.VideoCapture(VIDEO_PATH)
frames = []
idx = 0

while len(frames) < 2:
    ret, frame = cap.read()
    if not ret:
        break
    if idx % 10 == 0:
        frames.append(frame)
    idx += 1

cap.release()
assert len(frames) == 2, "Need exactly 2 frames"

frame_paths = []
for i, f in enumerate(frames):
    p = f"{FRAMES_DIR}/{i:05d}.png"
    cv2.imwrite(p, f)
    frame_paths.append(p)

print("[INFO] Extracted frames:", frame_paths)

# ============================
# 2. Depth Anything V2 (monocular – optional)
# ============================
from depth_anything_v2.dpt import DepthAnythingV2

depth_model = DepthAnythingV2(
    encoder="vitl",
    features=256,
    out_channels=[256, 512, 1024, 1024],
)
depth_model.load_state_dict(torch.load(DEPTH_CKPT, map_location=DEVICE))
depth_model.to(DEVICE).eval()

for p in frame_paths:
    img = cv2.imread(p)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    h, w = img.shape[:2]
    img = cv2.resize(img, ((w // 14) * 14, (h // 14) * 14))

    img_t = torch.from_numpy(img).permute(2, 0, 1).float()
    img_t = img_t.unsqueeze(0).to(DEVICE) / 255.0

    with torch.no_grad():
        _ = depth_model(img_t)

print("[INFO] Depth Anything V2 completed (diagnostic only)")

# ============================
# 3. DUSt3R — TRUE 3D GEOMETRY
# ============================
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.inference import inference
from dust3r.utils.image import load_images

images = load_images(frame_paths, size=512)

# ✅ EXPLICIT stereo pair
pairs = [(images[0], images[1])]

model = AsymmetricCroCo3DStereo.from_pretrained(
    "naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt"
).to(DEVICE)

with torch.no_grad():
    dust3r_out = inference(pairs, model, device=DEVICE)

print("[INFO] DUSt3R inference completed")

# ============================
# 4. Extract TRUE 3D points
# ============================
pts3d = dust3r_out["pred1"]["pts3d"]   # (H, W, 3)
pts3d = pts3d.reshape(-1, 3)
mask = np.isfinite(pts3d).all(axis=1)
pts3d = pts3d[mask]

print("[INFO] DUSt3R 3D points:", pts3d.shape)

# ============================
# 5. Colour the point cloud
# ============================
img = cv2.imread(frame_paths[0])
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (512, 288))

colors = img.reshape(-1, 3) / 255.0
colors = colors[: len(pts3d)]

# ============================
# 6. VIEW IN 3D
# ============================
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(pts3d)
pcd.colors = o3d.utility.Vector3dVector(colors)

print("[INFO] Opening 3D viewer (DUSt3R reconstruction)")
o3d.visualization.draw_geometries([pcd])

print("[SUCCESS] 3D reconstruction displayed")
