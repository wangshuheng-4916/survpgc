import os, torch, pandas as pd
from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer, tokenize

STUDY = "tcga_lihc"   # 依次: tcga_brca / tcga_coadread / tcga_lihc
PROMPT_CSV = f"/home/guestdj/nvme1n1/interns/wsh/SurvPGC/datasets_csv/prompt_generate/1_template/{STUDY}_clinical_prompt_1.csv"
OUT_DIR = "/home/guestdj/nvme1n1/interns/wsh/SurvPGC/features_clinical_basic_1_template"  # 即 --clinic_dir
CKPT = "/home/guestdj/nvme1n1/interns/wsh/SurvPGC/CONCH/pytorch_model.bin"

model, _ = create_model_from_pretrained("conch_ViT-B-16", checkpoint_path=CKPT)
model = model.cuda().eval()
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(PROMPT_CSV, index_col=0)          # index=patient_id, 6列=6条句子
cols = list(df.columns)
for pid, row in df.iterrows():
    tokens = tokenize(get_tokenizer(), [str(row[c]) for c in cols]).cuda()  # [6,128]
    with torch.inference_mode():
        emb = model.encode_text(tokens)            # [6,512], 官方默认已 L2 归一化
    torch.save(emb.float().cpu(), os.path.join(OUT_DIR, f"{pid}.pt"))
    print(pid, emb.shape)
