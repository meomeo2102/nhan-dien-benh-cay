import os
import gc

# Tối ưu TensorFlow tối đa cho container RAM 512MB & 0.1 vCPU (Render Free Tier)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image
from datetime import datetime, timezone, timedelta
from urllib.parse import quote
import html

try:
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
except RuntimeError:
    pass

# Múi giờ Việt Nam (UTC+7)
VN_TZ = timezone(timedelta(hours=7))

# 1. TẢI MÔ HÌNH & CHUYỂN SANG TFLITE TRONG RAM (NHANH HƠN 5-10 LẦN, GIẢM MẠNH RAM TRÊN RENDER)
_raw_model = tf.keras.models.load_model('best_plant_model.keras', compile=False)
_tflite_interpreter = None
_tflite_input_idx = None
_tflite_output_idx = None
_keras_fallback_model = None

try:
    # Tách nhánh suy luận thuần (bỏ lớp Data Augmentation chỉ dùng lúc train để tương thích 100% TFLite)
    _backbone = next(l for l in _raw_model.layers if 'mobilenetv2' in l.name.lower())
    _gap = next(l for l in _raw_model.layers if isinstance(l, tf.keras.layers.GlobalAveragePooling2D))
    _dense = next(l for l in _raw_model.layers if isinstance(l, tf.keras.layers.Dense))

    _inp = tf.keras.Input(shape=(224, 224, 3), dtype=tf.float32)
    _x = tf.keras.applications.mobilenet_v2.preprocess_input(_inp)
    _x = _backbone(_x, training=False)
    _x = _gap(_x)
    _out = _dense(_x)
    _infer_model = tf.keras.Model(_inp, _out)

    _converter = tf.lite.TFLiteConverter.from_keras_model(_infer_model)
    _converter.optimizations = [tf.lite.Optimize.DEFAULT]
    _tflite_bytes = _converter.convert()

    _tflite_interpreter = tf.lite.Interpreter(model_content=_tflite_bytes, num_threads=1)
    _tflite_interpreter.allocate_tensors()
    _tflite_input_idx = _tflite_interpreter.get_input_details()[0]["index"]
    _tflite_output_idx = _tflite_interpreter.get_output_details()[0]["index"]

    # Giải phóng hoàn toàn Keras model khỏi RAM để tránh tràn 512MB gây lag trên Render
    del _raw_model, _infer_model, _converter, _tflite_bytes
    gc.collect()
    print("[INFO] Đã kích hoạt chế độ suy luận siêu tốc TFLite (1-thread, tiết kiệm RAM).")
except Exception as _e:
    print(f"[WARN] Dùng chế độ Keras trực tiếp (không chuyển TFLite): {_e}")
    _keras_fallback_model = _raw_model
    gc.collect()

def run_inference(img_array_f32):
    if _tflite_interpreter is not None:
        _tflite_interpreter.set_tensor(_tflite_input_idx, img_array_f32)
        _tflite_interpreter.invoke()
        return _tflite_interpreter.get_tensor(_tflite_output_idx)[0]
    return _keras_fallback_model(img_array_f32, training=False).numpy()[0]

# 2. DANH SÁCH 39 LỚP VÀ TỪ ĐIỂN PHÁC ĐỒ ĐIỀU TRỊ
class_names = [
    'Táo - Bệnh vảy đen', 'Táo - Bệnh thối đen', 'Táo - Bệnh gỉ sắt', 'Táo - Khỏe mạnh',
    'Việt quất - Khỏe mạnh', 'Anh đào - Bệnh phấn trắng', 'Anh đào - Khỏe mạnh',
    'Ngô - Bệnh đốm xám', 'Ngô - Bệnh gỉ sắt', 'Ngô - Bệnh cháy lá', 'Ngô - Khỏe mạnh',
    'Nho - Bệnh thối đen', 'Nho - Bệnh sởi đen', 'Nho - Bệnh đốm lá', 'Nho - Khỏe mạnh',
    'Cam/Chanh - Bệnh vàng lá gân xanh', 'Đào - Bệnh đốm vi khuẩn', 'Đào - Khỏe mạnh',
    'Ớt chuông - Bệnh đốm vi khuẩn', 'Ớt chuông - Khỏe mạnh', 'Khoai tây - Bệnh sương mai sớm',
    'Khoai tây - Bệnh sương mai muộn', 'Khoai tây - Khỏe mạnh', 'Mâm xôi - Khỏe mạnh',
    'Đậu nành - Khỏe mạnh', 'Bí đỏ - Bệnh phấn trắng', 'Dâu tây - Bệnh cháy lá', 'Dâu tây - Khỏe mạnh',
    'Cà chua - Bệnh đốm vi khuẩn', 'Cà chua - Bệnh đốm vòng', 'Cà chua - Bệnh sương mai muộn',
    'Cà chua - Bệnh nấm lá', 'Cà chua - Bệnh đốm lá Septoria', 'Cà chua - Nhện đỏ', 'Cà chua - Bệnh đốm đích',
    'Cà chua - Bệnh xoăn vàng lá', 'Cà chua - Bệnh khảm', 'Cà chua - Khỏe mạnh',
    'ZZ_Khong_Phai_La_Cay'
]

treatment_dict = {
    "Khỏe mạnh": "🌱 Cây đang phát triển tốt! Tiếp tục duy trì chế độ dinh dưỡng, tưới tiêu hợp lý và thường xuyên theo dõi để phòng bệnh.",
    "Bệnh vảy đen": "🍂 Thu gom và tiêu hủy lá rụng, cành bệnh để cắt nguồn nấm. Tỉa tán thông thoáng và phun thuốc trừ nấm chứa hoạt chất Captan hoặc Mancozeb.",
    "Bệnh thối đen": "✂️ Cắt bỏ quả, lá và cành bị nhiễm nấm thối đen đem tiêu hủy. Phun phòng trừ nấm sớm bằng thuốc chứa Mancozeb, Captan hoặc Myclobutanil.",
    "Bệnh gỉ sắt": "🍂 Thu gom lá rụng và tiêu hủy. Phun thuốc đặc trị nấm (Propiconazole, Tebuconazole). Bón thêm Kali để tăng sức đề kháng.",
    "Bệnh phấn trắng": "🌬️ Đảm bảo vườn thông thoáng, tránh bón thừa đạm. Sử dụng thuốc trừ nấm gốc lưu huỳnh hoặc thuốc sinh học chiết xuất tỏi/neem.",
    "Bệnh đốm xám": "🌾 Vệ sinh đồng ruộng, luân canh cây trồng và chọn giống kháng bệnh. Khi bệnh chớm xuất hiện, phun thuốc nấm chứa Azoxystrobin hoặc Propiconazole.",
    "Bệnh cháy lá": "🔥 Loại bỏ lá bị cháy nặng, đảm bảo thoát nước tốt và không tưới đẫm lên tán lá vào buổi tối. Phun thuốc trừ nấm phổ rộng (Mancozeb, Azoxystrobin).",
    "Bệnh sởi đen": "🍇 Cắt tỉa cành nhiễm bệnh sâu vào phần gỗ khỏe và bôi keo liền sẹo gốc Đồng. Tăng cường phân hữu cơ và tránh gây vết thương cơ giới trên thân.",
    "Bệnh đốm lá Septoria": "🍅 Ngắt bỏ các lá già sát gốc bị đốm bệnh, tránh làm bắn nước từ đất lên tán lá. Phun thuốc nấm chứa Chlorothalonil hoặc Mancozeb.",
    "Bệnh đốm lá": "🍃 Tỉa bỏ lá bị đốm nặng, vệ sinh tàn dư thực vật sau thu hoạch và giữ giàn/tán thông thoáng. Phun phòng trị bằng thuốc nấm gốc Đồng hoặc Mancozeb.",
    "Bệnh vàng lá gân xanh": "⚠️ Bệnh Greening cực kỳ nguy hiểm. Buộc phải chặt bỏ cành/cây bệnh và tiêu hủy. Diệt rầy chổng cánh để phòng ngừa lây lan.",
    "Bệnh đốm vi khuẩn": "✂️ Vi khuẩn lây qua nước. Ngừng tưới phun sương lên mặt lá. Sử dụng các loại thuốc diệt khuẩn gốc Đồng (Copper-based).",
    "Bệnh sương mai": "💧 Cắt bỏ và tiêu hủy lá bệnh. Tránh tưới nước vào chiều tối. Phun thuốc trừ nấm chứa hoạt chất Mancozeb hoặc Metalaxyl.",
    "Bệnh đốm vòng": "🍅 Ngắt bỏ lá bị đốm vòng ở tầng dưới, phủ rơm rạ hạn chế bào tử nấm từ đất. Phun luân phiên thuốc trừ nấm chứa Chlorothalonil hoặc Difenoconazole.",
    "Bệnh nấm lá": "🍄 Tăng cường thoát nước, tỉa thưa cành lá để giảm ẩm độ. Phun thuốc nấm phổ rộng (Chlorothalonil) kết hợp bón phân hữu cơ.",
    "Nhện đỏ": "🕷️ Rửa lá bằng vòi xịt áp lực cao để đẩy nhện đi. Dùng dầu khoáng sinh học, hoặc thuốc trị nhện chuyên dụng (Abamectin).",
    "Bệnh đốm đích": "🎯 Tỉa bỏ lá bệnh, tăng độ thông thoáng cho vườn và tránh tưới ướt lá kéo dài. Phun thuốc trừ nấm chứa Azoxystrobin hoặc Chlorothalonil.",
    "Bệnh xoăn vàng lá": "🦠 Bệnh do virus lây qua côn trùng (bọ phấn trắng). Lập tức nhổ bỏ và tiêu hủy cây bệnh để tránh lây lan. Xịt thuốc diệt côn trùng môi giới.",
    "Bệnh khảm": "🦠 Bệnh virus không có thuốc chữa. Rửa sạch nông cụ, nhổ bỏ cây bệnh. Phun thuốc kiểm soát rệp/bọ trĩ truyền bệnh."
}

def get_treatment(disease_name):
    if "Khỏe mạnh" in disease_name:
        return treatment_dict["Khỏe mạnh"]
    for keyword, treatment in treatment_dict.items():
        if keyword.lower() in disease_name.lower():
            return treatment
    return "Nông dân cần cách ly phần bị viêm nhiễm, đảm bảo thoát nước tốt và mang mẫu lá đến trạm khuyến nông gần nhất để được hỗ trợ chuyên sâu."

# 3. HÀM TẠO THẺ HTML (CỐ ĐỊNH MÀU CHỮ + NÚT TẢI BÁO CÁO TỨC THÌ KHÔNG LỖI)
def build_alert_html(title, message, level="warning"):
    palette = {
        "warning": ("#fffbeb", "#f59e0b", "#92400e", "#78350f"),
        "error": ("#fef2f2", "#ef4444", "#991b1b", "#7f1d1d"),
    }
    bg, border, title_color, body_color = palette.get(level, palette["warning"])
    return f"""
    <div style="background:{bg} !important; border:1px solid {border}; border-left:5px solid {border};
                border-radius:10px; padding:16px 18px; box-shadow:0 2px 6px rgba(0,0,0,0.05);">
        <div style="font-weight:700; font-size:16px; margin-bottom:6px; color:{title_color} !important;">
            {html.escape(title)}
        </div>
        <div style="font-size:14px; line-height:1.55; color:{body_color} !important;">
            {html.escape(message)}
        </div>
    </div>
    """

def build_summary_html(disease_name, confidence_pct, timestamp_str):
    is_healthy = "Khỏe mạnh" in disease_name
    badge_bg = "#dcfce7" if is_healthy else "#fee2e2"
    badge_color = "#166534" if is_healthy else "#991b1b"
    badge_text = "LÁ KHỎE MẠNH" if is_healthy else "PHÁT HIỆN BỆNH LÝ"
    accent = "#16a34a" if is_healthy else "#dc2626"
    return f"""
    <div style="background:#ffffff !important; border:1px solid #e2e8f0; border-top:4px solid {accent};
                border-radius:12px; padding:16px 18px; box-shadow:0 2px 8px rgba(0,0,0,0.04);">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
            <span style="background:{badge_bg} !important; color:{badge_color} !important; font-weight:700; font-size:12px;
                         padding:4px 10px; border-radius:999px; letter-spacing:0.4px;">{badge_text}</span>
            <span style="color:#475569 !important; font-size:12.5px;">🕒 {html.escape(timestamp_str)} (GMT+7)</span>
        </div>
        <div style="font-size:20px; font-weight:700; color:#0f172a !important; margin-bottom:6px;">
            {html.escape(disease_name)}
        </div>
        <div style="font-size:14px; color:#334155 !important;">
            Độ tin cậy chẩn đoán: <strong style="color:{accent} !important; font-size:16px;">{confidence_pct:.2f}%</strong>
        </div>
    </div>
    """

def build_treatment_and_download_html(recommendation, report_text, report_filename):
    # Nhúng trực tiếp nội dung báo cáo vào liên kết Data URI: tải tức thì 0ms, không lỗi quyền file, rõ chữ 100% trên mọi giao diện
    data_uri = "data:text/plain;charset=utf-8," + quote(report_text)
    return f"""
    <div style="background:#f0fdf4 !important; border:1px solid #bbf7d0; border-left:5px solid #15803d;
                border-radius:10px; padding:16px 18px; margin-top:4px; margin-bottom:12px;">
        <div style="font-weight:700; font-size:15px; color:#14532d !important; margin-bottom:6px;">
            📋 Khuyến nghị &amp; Phác đồ Điều trị
        </div>
        <div style="font-size:14.5px; color:#1e293b !important; line-height:1.6;">
            {html.escape(recommendation)}
        </div>
    </div>
    <a href="{data_uri}" download="{html.escape(report_filename)}"
       style="display:flex; align-items:center; justify-content:center; gap:8px; width:100%;
              background:#15803d !important; color:#ffffff !important; text-decoration:none !important;
              font-weight:700; font-size:15px; padding:12px 18px; border-radius:10px;
              box-shadow:0 3px 10px rgba(21,128,61,0.22); cursor:pointer; box-sizing:border-box;">
        <span style="color:#ffffff !important;">📥 Tải Báo Cáo Kỹ Thuật (.TXT)</span>
    </a>
    """

# 4. LUỒNG XỬ LÝ: CHẨN ĐOÁN NHANH & TẠO BÁO CÁO
def predict_and_report(img):
    if img is None:
        return (
            gr.update(visible=False),
            gr.update(
                value=build_alert_html(
                    "⚠️ Chưa có hình ảnh đầu vào",
                    "Vui lòng chụp ảnh lá cây bằng camera hoặc tải ảnh từ thư viện trước khi nhấn Phân tích.",
                    level="warning"
                ),
                visible=True
            ),
            gr.update(visible=False),
            "",
            None,
            ""
        )

    try:
        img_resized = img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        img_array = np.asarray(img_resized, dtype=np.float32)[None, ...]

        predictions = run_inference(img_array)
        predicted_idx = int(np.argmax(predictions))
        top_disease = class_names[predicted_idx]
        confidence = float(predictions[predicted_idx])

        # Bộ lọc ảnh rác OOD 2 tầng
        if top_disease == 'ZZ_Khong_Phai_La_Cay':
            return (
                gr.update(visible=False),
                gr.update(
                    value=build_alert_html(
                        "🚫 Không phải lá cây nông nghiệp",
                        "Hệ thống phát hiện ảnh đầu vào nằm ngoài phân phối dữ liệu lá cây (OOD). Vui lòng chụp rõ mặt lá cần chẩn đoán.",
                        level="error"
                    ),
                    visible=True
                ),
                gr.update(visible=False),
                "",
                None,
                ""
            )

        if confidence < 0.45:
            return (
                gr.update(visible=False),
                gr.update(
                    value=build_alert_html(
                        "⚠️ Ảnh quá mờ hoặc thiếu sáng",
                        f"Độ tin cậy hiện tại chỉ đạt {confidence*100:.1f}% (dưới ngưỡng 45%). Vui lòng lấy nét rõ vết bệnh và chụp lại trong điều kiện đủ sáng.",
                        level="warning"
                    ),
                    visible=True
                ),
                gr.update(visible=False),
                "",
                None,
                ""
            )

        leaf_probs = predictions[:38]
        top3_indices = np.argsort(leaf_probs)[-3:][::-1]
        confidences = {class_names[int(i)]: float(leaf_probs[int(i)]) for i in top3_indices}

        recommendation = get_treatment(top_disease)
        now_vn = datetime.now(VN_TZ)
        timestamp_str = now_vn.strftime('%d/%m/%Y %H:%M:%S')
        report_filename = f"BaoCao_ChanDoan_{now_vn.strftime('%Y%m%d_%H%M%S')}.txt"

        report_text = (
            "==================================================\n"
            "    BÁO CÁO CHẨN ĐOÁN BỆNH CÂY TRỒNG BẰNG AI      \n"
            "==================================================\n\n"
            f"Thời gian chẩn đoán: {timestamp_str} (GMT+7)\n\n"
            "1. KẾT QUẢ PHÂN TÍCH:\n"
            "------------------------------\n"
            f" - Chẩn đoán chính: {top_disease}\n"
            f" - Độ tin cậy (AI Confidence): {confidence*100:.2f}%\n\n"
            "2. KHUYẾN NGHỊ VÀ PHÁC ĐỒ ĐIỀU TRỊ:\n"
            "------------------------------\n"
            f"{recommendation}\n\n"
            "==================================================\n"
            "Lưu ý: Báo cáo được tạo tự động từ hệ thống MobileNetV2.\n"
            "Người thực hiện: Nguyễn Huỳnh Giao - Khoa CNTT, ĐH Nông Lâm.\n"
        )

        return (
            gr.update(visible=False),
            gr.update(value="", visible=False),
            gr.update(visible=True),
            build_summary_html(top_disease, confidence * 100, timestamp_str),
            confidences,
            build_treatment_and_download_html(recommendation, report_text, report_filename)
        )

    except Exception as e:
        return (
            gr.update(visible=False),
            gr.update(
                value=build_alert_html("⚠️ Lỗi hệ thống", f"Đã xảy ra lỗi khi xử lý ảnh: {str(e)}", level="error"),
                visible=True
            ),
            gr.update(visible=False),
            "",
            None,
            ""
        )

def reset_interface():
    return (
        None,
        None,
        gr.update(visible=True),
        gr.update(value="", visible=False),
        gr.update(visible=False),
        "",
        None,
        ""
    )

# 5. SCRIPT TỐI ƯU CAMERA DI ĐỘNG (MỞ THẲNG CAMERA SAU & 720p CHỐNG LAG)
custom_head = """
<script>
(function () {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return;
    const origGetUserMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = function (constraints) {
        if (constraints && constraints.video) {
            const baseVideo = (typeof constraints.video === 'object') ? { ...constraints.video } : {};
            if (!baseVideo.deviceId && !baseVideo.facingMode) {
                baseVideo.facingMode = { ideal: "environment" };
            }
            if (!baseVideo.width) baseVideo.width = { ideal: 720, max: 1280 };
            if (!baseVideo.height) baseVideo.height = { ideal: 720, max: 1280 };
            if (!baseVideo.frameRate) baseVideo.frameRate = { ideal: 24, max: 30 };
            return origGetUserMedia({ ...constraints, video: baseVideo }).catch(() => origGetUserMedia(constraints));
        }
        return origGetUserMedia(constraints);
    };
})();
</script>
"""

# 6. GIAO DIỆN NGƯỜI DÙNG
custom_css = """
    :root, .dark {
        --body-background-fill: #f8fafc !important;
        --background-fill-primary: #ffffff !important;
        --background-fill-secondary: #f1f5f9 !important;
        --body-text-color: #0f172a !important;
        --body-text-color-subdued: #475569 !important;
        --block-label-text-color: #1e293b !important;
        --block-title-text-color: #0f172a !important;
        --block-background-fill: #ffffff !important;
        --block-border-color: #e2e8f0 !important;
        --border-color-primary: #cbd5e1 !important;
        --panel-background-fill: #ffffff !important;
        --button-secondary-background-fill: #e2e8f0 !important;
        --button-secondary-background-fill-hover: #cbd5e1 !important;
        --button-secondary-text-color: #0f172a !important;
        --button-secondary-border-color: #cbd5e1 !important;
    }
    body, .gradio-container {
        background: #f8fafc !important;
        color: #0f172a !important;
    }
    .gradio-container {
        max-width: 1120px !important;
        margin: 0 auto !important;
        font-family: 'Segoe UI', Roboto, Arial, sans-serif !important;
    }
    video, .webcam video, .image-container video {
        transform: scaleX(1) !important;
        -webkit-transform: scaleX(1) !important;
    }
    .hero-banner {
        background: linear-gradient(135deg, #14532d 0%, #166534 55%, #15803d 100%) !important;
        color: #ffffff !important;
        padding: 24px 28px;
        border-radius: 16px;
        margin-bottom: 18px;
        box-shadow: 0 8px 20px rgba(20, 83, 45, 0.16);
    }
    .hero-banner h1 {
        color: #ffffff !important;
        font-size: 24px !important;
        font-weight: 800 !important;
        margin: 0 0 8px 0 !important;
        text-align: left !important;
    }
    .hero-banner p {
        color: #dcfce7 !important;
        font-size: 14.5px !important;
        margin: 0 0 12px 0 !important;
        text-align: left !important;
        line-height: 1.5;
    }
    .hero-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.18) !important;
        border: 1px solid rgba(255, 255, 255, 0.3) !important;
        color: #ffffff !important;
        font-size: 12px;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 999px;
    }
    .panel-card {
        background: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 14px !important;
        padding: 16px !important;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04) !important;
    }
    .panel-card h3, .panel-card .prose h3 {
        color: #0f172a !important;
        font-weight: 700 !important;
    }
    .panel-card button[role="tab"] {
        color: #475569 !important;
        font-weight: 600 !important;
    }
    .panel-card button[role="tab"][aria-selected="true"] {
        color: #15803d !important;
        font-weight: 700 !important;
    }
    .label-box, .label-box * {
        color: #0f172a !important;
    }
    .empty-state-box {
        background: #f8fafc !important;
        border: 2px dashed #cbd5e1 !important;
        border-radius: 12px;
        padding: 48px 24px;
        text-align: center;
        color: #475569 !important;
    }
    .app-footer {
        text-align: center;
        color: #475569 !important;
        font-size: 12.5px;
        margin-top: 18px;
        padding: 10px 0;
    }
    .app-footer strong {
        color: #0f172a !important;
    }
    footer { display: none !important; }
"""

EMPTY_STATE_HTML = """
<div class="empty-state-box">
    <div style="font-size: 40px; margin-bottom: 10px;">🌿</div>
    <div style="font-size: 16px; font-weight: 700; color: #1e293b !important; margin-bottom: 6px;">
        Sẵn sàng chẩn đoán bệnh cây trồng
    </div>
    <div style="font-size: 13.5px; line-height: 1.5; max-width: 380px; margin: 0 auto; color: #475569 !important;">
        Chụp ảnh mặt lá bằng camera sau điện thoại hoặc tải ảnh từ thư viện ở cột bên trái, sau đó nhấn
        <strong style="color: #0f172a !important;">Phân tích &amp; Chẩn đoán</strong> để xem kết quả, phác đồ điều trị và tải báo cáo.
    </div>
</div>
"""

with gr.Blocks() as demo:
    gr.HTML("""
    <div class="hero-banner">
        <h1>🌱 HỆ THỐNG AI CHẨN ĐOÁN BỆNH CÂY TRỒNG</h1>
        <p>Ứng dụng Học sâu MobileNetV2 hỗ trợ nhận diện nhanh 38 loại bệnh trên lá cây trồng, tự động lọc ảnh nhiễu ngoài phân phối, gợi ý phác đồ điều trị và xuất báo cáo kỹ thuật.</p>
        <div class="hero-badges">
            <span class="hero-badge">🧠 MobileNetV2 · 39 phân lớp</span>
            <span class="hero-badge">🎯 Độ chính xác 95.22%</span>
            <span class="hero-badge">🛡️ Bộ lọc OOD 2 tầng</span>
            <span class="hero-badge">📱 Tối ưu Web Di động</span>
        </div>
    </div>
    """)

    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_classes=["panel-card"]):
            gr.Markdown("### 1. Cung cấp hình ảnh lá cây")
            with gr.Tabs():
                with gr.Tab("📷 Chụp bằng Điện thoại"):
                    cam_input = gr.Image(type="pil", sources=["webcam"], label="Camera sau thiết bị")
                    with gr.Row():
                        cam_btn = gr.Button("🔍 Phân tích & Chẩn đoán", variant="primary", scale=3)
                        cam_reset_btn = gr.Button("🔄 Làm mới", variant="secondary", scale=1)

                with gr.Tab("🖼️ Tải ảnh từ Thư viện"):
                    up_input = gr.Image(type="pil", sources=["upload"], label="Chọn ảnh lá cây (.JPG, .PNG)")
                    with gr.Row():
                        up_btn = gr.Button("🔍 Phân tích & Chẩn đoán", variant="primary", scale=3)
                        up_reset_btn = gr.Button("🔄 Làm mới", variant="secondary", scale=1)

        with gr.Column(scale=6, elem_classes=["panel-card"]):
            gr.Markdown("### 2. Kết quả chẩn đoán & Khuyến nghị")
            empty_state = gr.HTML(value=EMPTY_STATE_HTML, visible=True)
            alert_box = gr.HTML(value="", visible=False)

            with gr.Column(visible=False) as result_group:
                summary_html = gr.HTML(value="")
                label_output = gr.Label(
                    num_top_classes=3,
                    label="📊 Top 3 xác suất dự đoán",
                    elem_classes=["label-box"]
                )
                treatment_download_html = gr.HTML(value="")

    gr.HTML("""
    <div class="app-footer">
        Tiểu luận Tốt nghiệp — Thực hiện bởi <strong>Nguyễn Huỳnh Giao</strong> · Khoa Công nghệ Thông tin, Trường Đại học Nông Lâm TP. HCM
    </div>
    """)

    result_outputs = [
        empty_state,
        alert_box,
        result_group,
        summary_html,
        label_output,
        treatment_download_html,
    ]
    reset_outputs = [cam_input, up_input] + result_outputs

    cam_btn.click(fn=predict_and_report, inputs=cam_input, outputs=result_outputs)
    up_btn.click(fn=predict_and_report, inputs=up_input, outputs=result_outputs)
    cam_reset_btn.click(fn=reset_interface, inputs=None, outputs=reset_outputs)
    up_reset_btn.click(fn=reset_interface, inputs=None, outputs=reset_outputs)

# 7. KHỞI CHẠY MÁY CHỦ (Không bọc queue dư để tránh nghẽn proxy Render)
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 10000)),
        css=custom_css,
        head=custom_head,
        theme=gr.themes.Soft(primary_hue="green", neutral_hue="slate")
    )
