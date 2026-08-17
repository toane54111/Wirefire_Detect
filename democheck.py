import rasterio, numpy as np
with rasterio.open(r"D:\Toane\XLAS\Python\fire_test_S2L2A.tif") as src:
    print("Số band:", src.count)
    print("Thứ tự band:", src.descriptions)   # có bị B1,B11,B12,B2... không?
    print("nodata:", src.nodata)
    arr = src.read()
print("Có NaN?", np.isnan(arr).any())          # True = ảnh chứa NaN
print("Khoảng giá trị:", np.nanmin(arr), np.nanmax(arr))