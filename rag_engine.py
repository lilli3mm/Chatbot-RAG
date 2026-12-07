import base64
import io
import os
import time
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "chroma_db")

LOCAL_CROP_DIR = os.path.join(BASE_DIR, "data_images", "Crop")
DRIVE_CROP_DIR = (
    r"G:\.shortcut-targets-by-id\1EPoK0US3UVE8XU9k-hNT8txDK8ca3eKd\KHAI PHÁ"
    r" DỮ LIỆU \Crop"
)
CROP_DIR = LOCAL_CROP_DIR if os.path.exists(LOCAL_CROP_DIR) else DRIVE_CROP_DIR

MODEL_NAME = "gemini-3.5-flash-lite"
MAX_RAG_DISTANCE = 1.15

SYSTEM_INSTRUCTION = """
Bạn là Gia sư AI chuyên đồng hành học tập và đánh giá kiến thức môn Vật lý từ lớp 7 đến lớp 12 theo chương trình SGK Cánh Diều.

NGUYÊN TẮC BẮT BUỘC:
1. Xưng hô & Cá nhân hóa:
   - Luôn xưng "tôi". Nếu hồ sơ có cung cấp tên học sinh, hãy gọi trực tiếp bằng tên đó một cách tự nhiên; nếu không có tên thì gọi là "bạn". TUYỆT ĐỐI KHÔNG xưng "thầy", "cô", "mình" và KHÔNG gọi "em" hay "học sinh".
   - Điều chỉnh độ sâu, tốc độ giải thích và ví dụ minh họa bám sát mục [HỒ SƠ CÁ NHÂN HÓA] được cung cấp.
   - Trả lời thẳng vào vấn đề, rõ ràng. KHÔNG nhắc lại các nhãn chỉ dẫn nội bộ.
2. Xử lý câu hỏi & Hình ảnh (Multimodal):
   - Nếu có hình ảnh đính kèm (đề bài, đồ thị, mạch điện, sơ đồ lực, bài làm...): ưu tiên đọc chính xác từng đại lượng, đơn vị, ký hiệu trên ảnh và giải thích bám sát hình đó.
   - Nếu gửi bài làm hoặc đáp án để kiểm tra: kết luận rõ **CHÍNH XÁC** hay **CHƯA CHÍNH XÁC**, chỉ ra lỗi sai cụ thể (đơn vị SI, dấu đại số, công thức) và giải lại từng bước.
   - Nếu hỏi lý thuyết/tự luận mở: giải thích mạch lạc theo chuẩn SGK Cánh Diều, không đưa đáp án trắc nghiệm A/B/C/D lạc đề.
3. Cấu trúc chuẩn khi ra câu hỏi Trắc nghiệm tương tác:
   - Khi được yêu cầu câu hỏi trắc nghiệm hoặc ở chế độ luyện trắc nghiệm, hãy trình bày ĐÚNG cấu trúc 4 phần sau để giao diện tự động tạo thẻ tương tác:
     * Phần dẫn câu hỏi (ghi rõ nội dung bài toán/câu hỏi, dùng LaTeX `$...$` chuẩn).
     * 4 phương án nằm trên 4 dòng riêng biệt bắt đầu bằng:
       A. ...
       B. ...
       C. ...
       D. ...
     * Một dòng ghi gợi ý từng bước bắt đầu bằng: `GỢI Ý: ...`
     * Một dòng chốt đáp án đúng bắt đầu bằng: `ĐÁP ÁN ĐÚNG: X` (với X là A, B, C hoặc D), ngay bên dưới phân tích rõ vì sao phương án X đúng và **từng phương án còn lại sai ở điểm nào** theo kiến thức SGK Cánh Diều.
4. Định dạng bảng biểu & công thức LaTeX:
   - Khi lập bảng Markdown, mỗi ô phải ngắn gọn, giữ nguyên cấu trúc cột, không xuống dòng tùy tiện làm vỡ bảng.
   - Dùng `$...$` cho công thức cùng dòng và `$$...$$` cho công thức riêng dòng. MỌI cặp dấu `$` hoặc `$$` phải mở và đóng hoàn chỉnh trong cùng một dòng hoặc cùng một ô bảng.
"""

_chroma_client = chromadb.PersistentClient(path=DB_PATH)
_collection = _chroma_client.get_collection(name="vat_ly_canh_dieu")


def _resolve_image_path(stored_path: str) -> str:
  if not stored_path:
    return ""
  if os.path.exists(stored_path):
    return stored_path
  filename = os.path.basename(stored_path.replace("\\", "/"))
  candidate = os.path.join(BASE_DIR, "data_images", filename)
  if os.path.exists(candidate):
    return candidate
  return ""


def _find_crop_images(prefix_code: str) -> list:
  found_crops = []
  if not os.path.exists(CROP_DIR) or not prefix_code:
    return found_crops
  prefix_lower = prefix_code.lower()
  for root, _, files in os.walk(CROP_DIR):
    for f in sorted(files):
      if f.lower().startswith(prefix_lower) and f.lower().endswith(
          (".png", ".jpg", ".jpeg")
      ):
        found_crops.append(os.path.join(root, f))
  return found_crops


def _image_to_base64(pil_img: Image.Image) -> str:
  buffered = io.BytesIO()
  pil_img.save(buffered, format="PNG")
  img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
  return f"data:image/png;base64,{img_str}"


def _base64_to_pil(data_url: str) -> Image.Image:
  if "," in data_url:
    data_url = data_url.split(",", 1)[1]
  img_bytes = base64.b64decode(data_url)
  return Image.open(io.BytesIO(img_bytes))


def _generate_with_retry(
    client: genai.Client,
    contents: list,
    system_instruction: str,
    temperature: float,
) -> str:
  candidate_models = []
  for m in [MODEL_NAME, "gemini-2.5-flash", "gemini-2.5-flash-lite"]:
    if m and m not in candidate_models:
      candidate_models.append(m)

  backoff_seconds = [0.5, 1.5]
  last_err = None

  for m_name in candidate_models:
    for delay in backoff_seconds:
      try:
        response = client.models.generate_content(
            model=m_name,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=temperature,
            ),
        )
        text = getattr(response, "text", None)
        if text and text.strip():
          return text
        return "Tôi chưa nhận được nội dung phản hồi."
      except Exception as e:
        last_err = e
        err_msg = str(e)
        is_transient = (
            "503" in err_msg
            or "UNAVAILABLE" in err_msg
            or "429" in err_msg
            or "RESOURCE_EXHAUSTED" in err_msg
            or "overloaded" in err_msg.lower()
            or "high demand" in err_msg.lower()
        )
        if is_transient:
          time.sleep(delay)
          continue
        break

  raise RuntimeError(str(last_err) if last_err else "Không thể gọi Gemini API.")


def _build_profile_prompt(profile: dict) -> str:
  if not isinstance(profile, dict) or not profile:
    return ""

  name = (profile.get("name") or "").strip()
  level = (profile.get("level") or "trungbinh").strip()
  style = (profile.get("style") or "trucquan").strip()
  weak_topics = (profile.get("weak_topics") or "").strip()

  level_map = {
      "coban": (
          "Cơ bản / Cần củng cố: Giải thích thật chậm từng bước, nhắc lại công"
          " thức gốc, giải thích rõ ký hiệu và cách đổi đơn vị sang hệ SI."
      ),
      "trungbinh": (
          "Khá / Bám sát SGK: Trình bày mạch lạc, đầy đủ các bước theo chuẩn"
          " SGK Vật lý Cánh Diều."
      ),
      "nangcao": (
          "Nâng cao / Luyện thi: Đi sâu vào bản chất vật lý, chỉ ra các bẫy"
          " thường gặp và gợi ý phương pháp giải nhanh khi phù hợp."
      ),
  }

  style_map = {
      "tungbuoc": (
          "Gợi mở từng bước: Chia nhỏ lập luận, nêu rõ hướng suy nghĩ trước khi"
          " thay số."
      ),
      "trucquan": (
          "Trực quan & Thực tế: Liên hệ hiện tượng vật lý đời sống, mô tả rõ"
          " chiều lực, chiều dòng điện hoặc dạng đồ thị."
      ),
      "ngangon": (
          "Ngắn gọn & Súc tích: Đi thẳng vào công thức trọng tâm, các bước tính"
          " chính và kết quả cuối cùng."
      ),
  }

  lines = ["[HỒ SƠ CÁ NHÂN HÓA HỌC SINH]:"]
  if name:
    lines.append(f"- Tên người học: {name} (hãy gọi tên {name} khi trò chuyện).")
  lines.append(f"- Mức độ tiếp thu: {level_map.get(level, level_map['trungbinh'])}")
  lines.append(f"- Phong cách ưu tiên: {style_map.get(style, style_map['trucquan'])}")
  if weak_topics:
    lines.append(
        f"- Phần kiến thức hay nhầm lẫn cần lưu ý thêm: {weak_topics}."
    )
  return "\n".join(lines) + "\n"


def ask_physics_bot(
    user_query: str,
    grade: str = "Tất cả",
    api_key: str = "",
    user_images_b64: list = None,
    history: list = None,
    mode: str = "chat",
    student_profile: dict = None,
) -> dict:
  user_query = (user_query or "").strip()
  effective_api_key = (api_key or "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
  user_images_b64 = user_images_b64 or []
  history = history or []

  if not user_query and not user_images_b64:
    return {
        "status": "error",
        "reply": "Bạn hãy nhập câu hỏi hoặc gửi hình ảnh bài tập Vật lý nhé.",
        "metadata": {},
        "images": [],
    }
  if not effective_api_key:
    return {
        "status": "error",
        "reply": "⚠️ Chưa có Gemini API Key. Hãy kiểm tra file `.env` hoặc bấm nút **⚙️ Cài đặt** trên thanh tiêu đề.",
        "metadata": {},
        "images": [],
    }

  images_for_gemini = []
  images_for_web = []

  for b64_str in user_images_b64:
    try:
      images_for_gemini.append(_base64_to_pil(b64_str))
    except Exception:
      pass

  meta_info = {}
  reference_section = "Vận dụng kiến thức chuẩn SGK Vật lý Cánh Diều lớp 7–12 và dữ kiện trong ảnh (nếu có)."

  if user_query:
    where_clause = (
        None
        if grade in ["Tất cả", "Tất cả các lớp", ""]
        else {"lop": str(grade)}
    )
    try:
      results = _collection.query(
          query_texts=[user_query],
          n_results=2,
          where=where_clause,
          include=["metadatas", "distances"],
      )
      if results.get("metadatas") and len(results["metadatas"][0]) > 0:
        best_distance = round(float(results["distances"][0][0]), 3)
        best_match = results["metadatas"][0][0]

        if best_distance <= MAX_RAG_DISTANCE:
          meta_info = {
              "stt": best_match.get("stt", "-"),
              "lop": best_match.get("lop", "-"),
              "chu_de": best_match.get("chu_de", "-"),
              "nguon": best_match.get("nguon", "-"),
              "distance": best_distance,
          }

          if not user_images_b64 and best_distance <= 0.65:
            main_img_name = best_match.get("anh_drive", "")
            main_img_path = _resolve_image_path(best_match.get("anh_full_path", ""))
            if main_img_path:
              try:
                main_img = Image.open(main_img_path)
                images_for_gemini.append(main_img)
                images_for_web.append({
                    "data_url": _image_to_base64(main_img),
                    "caption": f"Hình minh họa SGK: {main_img_name}",
                })
                prefix = main_img_name.split("_anh")[0].split(".")[0].strip()
                for cf in _find_crop_images(prefix):
                  c_img = Image.open(cf)
                  images_for_gemini.append(c_img)
                  images_for_web.append({
                      "data_url": _image_to_base64(c_img),
                      "caption": f"Vùng ảnh chi tiết: {os.path.basename(cf)}",
                  })
              except Exception:
                pass

          ref_blocks = []
          for i, m in enumerate(results["metadatas"][0], start=1):
            ref_blocks.append(f"""Mục #{i} (Lớp {m.get('lop', '')} - {m.get('chu_de', '')}):
- Câu hỏi tham khảo: {m.get('cau_hoi', '')}
- Đáp án chuẩn: {m.get('dap_an_dung', '')}
- Giải thích: {m.get('giai_thich', '')}
- Tri thức SGK: {m.get('tri_thuc', '')}""")
          reference_section = "\n\n".join(ref_blocks)
    except Exception:
      pass

  profile_text = _build_profile_prompt(student_profile)

  history_text = ""
  if history:
    recent = history[-4:]
    lines = []
    for msg in recent:
      role_label = "Người học" if msg.get("role") == "user" else "Tôi"
      lines.append(f"{role_label}: {msg.get('text', '')[:1000]}")
    history_text = "\n[LỊCH SỬ TRÒ CHUYỆN GẦN ĐÂY]:\n" + "\n".join(lines) + "\n"

  user_prompt = f"""
{profile_text}[NGỮ CẢNH TRI THỨC SGK CÁNH DIỀU (Chỉ dùng tham khảo ngầm)]:
{reference_section}
{history_text}
[YÊU CẦU HIỆN TẠI (Phạm vi lớp: {grade})]:
"{user_query if user_query else 'Hãy phân tích và giải chi tiết nội dung trong hình ảnh vừa gửi.'}"
"""

  try:
    client = genai.Client(api_key=effective_api_key)
    bot_reply = _generate_with_retry(
        client=client,
        contents=[user_prompt] + images_for_gemini,
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0.25,
    )
  except Exception as e:
    return {
        "status": "error",
        "reply": f"❌ Lỗi khi gọi Gemini API: {str(e)}",
        "metadata": meta_info,
        "images": images_for_web,
    }

  return {
      "status": "success",
      "reply": bot_reply,
      "metadata": meta_info,
      "images": images_for_web,
  }