import h5py

def show_h5(path):
    with h5py.File(path, "r") as f:
        print("=== ", path, " ===")
        print("keys:", list(f.keys()))
        names = f["prompt_names"][:]
        print("prompt_names:", names)
        feat = f["features"][:]
        print("features shape:", feat.shape)

# 修改成你自己两个文件的真实路径
show_h5("/home/guestdj/sdc/TCGA_Pancancer/Clinical_Features_all/TCGA_BRCA/TCGA-3C-AALI.h5")
show_h5("/home/guestdj/sdc/TCGA_Pancancer/Clinical_Features_CIGTSurv/TCGA_BRCA/TCGA-3C-AALI.h5")