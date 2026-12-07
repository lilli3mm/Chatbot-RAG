import os
import chromadb
import gspread
import pandas as pd

CREDENTIALS_FILE = "credentials.json"
SPREADSHEET_ID = "19MY4g5go_teUsAoDkdwVAhnCDO_xBZXHhjcTetw9sLI"
SHEET_NAME = "LỚP DU"

# Đường dẫn thẳng tới thư mục Google Drive ổ G: trên máy bạn
DRIVE_BASE_DIR = (
    r"G:\.shortcut-targets-by-id\1EPoK0US3UVE8XU9k-hNT8txDK8ca3eKd\KHAI PHÁ"
    r" DỮ LIỆU "
)
IMAGE_DIR = os.path.join(DRIVE_BASE_DIR, "Image")
DB_PATH = "./chroma_db"


def build_vector_database():
  print("⏳ Đang quét thư mục ảnh gốc trên Google Drive (G:)...")
  image_map = {}
  for root, _, files in os.walk(IMAGE_DIR):
    for f in files:
      if f.lower().endswith((".png", ".jpg", ".jpeg")):
        image_map[f.strip().lower()] = os.path.join(root, f)

  print(f"⏳ Đang đọc dữ liệu từ Google Sheets ({SHEET_NAME})...")
  gc = gspread.service_account(filename=CREDENTIALS_FILE)
  sh = gc.open_by_key(SPREADSHEET_ID)
  worksheet = sh.worksheet(SHEET_NAME)
  rows = worksheet.get_all_values(value_render_option="FORMATTED_VALUE")

  df = pd.DataFrame(rows[1:], columns=rows[0])
  df_valid = df[
      (df["Câu hỏi"].str.strip() != "") & (df["Đáp án đúng"].str.strip() != "")
  ]

  client = chromadb.PersistentClient(path=DB_PATH)
  try:
    client.delete_collection("vat_ly_canh_dieu")
  except Exception:
    pass

  collection = client.create_collection(name="vat_ly_canh_dieu")

  documents, metadatas, ids = [], [], []
  for idx, row in df_valid.iterrows():
    stt = str(row.get("STT", idx)).strip()
    lop = str(row.get("Lớp", "")).strip()
    chu_de = str(row.get("Chủ đề", "")).strip()
    nguon = str(row.get("Nguồn", "")).strip()
    cau_hoi = str(row.get("Câu hỏi", "")).strip()
    phuong_an = str(row.get("Các phương án", "")).strip()
    dap_an = str(row.get("Đáp án đúng", "")).strip()
    giai_thich = str(row.get("Giải thích", "")).strip()
    anh_drive = str(row.get("Ảnh chính trên Drive", "")).strip()
    vung_crop = str(row.get("Vùng crop", "")).strip()
    tri_thuc = str(row.get("Tri thức SGK", "")).strip()

    anh_full_path = image_map.get(anh_drive.lower(), "")
    doc_text = f"Lớp {lop} - {chu_de}: {cau_hoi} {phuong_an} {tri_thuc}"

    documents.append(doc_text)
    ids.append(f"stt_{stt}_{idx}")
    metadatas.append({
        "stt": stt,
        "lop": lop,
        "chu_de": chu_de,
        "nguon": nguon,
        "cau_hoi": cau_hoi,
        "phuong_an": phuong_an,
        "dap_an_dung": dap_an,
        "giai_thich": giai_thich,
        "anh_drive": anh_drive,
        "anh_full_path": anh_full_path,
        "vung_crop": vung_crop,
        "tri_thuc": tri_thuc,
    })

  collection.add(documents=documents, metadatas=metadatas, ids=ids)
  print(f"✅ ĐỒNG BỘ THÀNH CÔNG! Đã nạp {len(ids)} câu hỏi vào '{DB_PATH}'.")


if __name__ == "__main__":
  build_vector_database()