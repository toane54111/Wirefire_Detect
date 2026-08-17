import matplotlib.pyplot as plt
import numpy as np
import torch
from importlib import import_module

dl = import_module("06_dataloader")

# Hàm helper: chuyển tensor/array về numpy
def to_numpy(x):
    return x if isinstance(x, np.ndarray) else x.numpy()

# Hàm tạo ảnh RGB từ tensor 12 band
def get_rgb(img_tensor, brightness=2.5):
    img_np = to_numpy(img_tensor)
    rgb = np.stack([img_np[3], img_np[2], img_np[1]], axis=-1)
    return np.clip(rgb * brightness, 0, 1)

# ====================================================
# CHỌN INDEX Ở ĐÂY (đổi số theo ý)
# ====================================================
CHOSEN_IDX = 24

# Dataset GỐC (không augment) để lấy ảnh thật sự gốc
ds_clean = dl.CEMSDataset("train", augment_data=False, patch_size=256,
                            crop_mode="center")

# Dataset có augment để sinh 6 biến thể
ds_aug = dl.CEMSDataset("train", augment_data=True, patch_size=256)

# Lấy ảnh gốc (center crop, không biến đổi)
img_goc, _, path = ds_clean[CHOSEN_IDX]
print(f"Đang xử lý ảnh: {path.split(chr(92))[-1]}")

# Vẽ 2 hàng × 4 cột (8 ô, dùng 7 ô: 1 gốc + 6 biến thể, ô cuối ẩn)
fig, axes = plt.subplots(2, 4, figsize=(16, 8))

# Ô [0,0]: ảnh GỐC
rgb_goc = get_rgb(img_goc)
axes[0, 0].imshow(rgb_goc)
axes[0, 0].set_title("Ảnh gốc\n(center crop)", fontsize=12,
                     fontweight="bold", color="darkred")
axes[0, 0].axis("off")

# 6 biến thể đặt vào 6 ô còn lại theo thứ tự:
# [0,1] [0,2] [0,3]
# [1,0] [1,1] [1,2]
positions = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2)]

for i, (row, col) in enumerate(positions):
    img_aug, _, _ = ds_aug[CHOSEN_IDX]
    rgb_aug = get_rgb(img_aug)
    axes[row, col].imshow(rgb_aug)
    axes[row, col].set_title(f"Biến thể {i+1}", fontsize=12)
    axes[row, col].axis("off")

# Ẩn ô trống cuối [1,3]
axes[1, 3].axis("off")

plt.suptitle("Minh họa Data Augmentation",
              fontsize=16, y=1.00, fontweight="bold")
plt.tight_layout()
plt.savefig("augment_minh_hoa.png", dpi=100, bbox_inches="tight")
plt.close()
print("Đã lưu: augment_minh_hoa.png")