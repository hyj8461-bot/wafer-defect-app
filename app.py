"""
app.py - 웨이퍼맵 불량 패턴 분류 Streamlit 앱 (03_app.py의 Streamlit 버전)

실행:  streamlit run app.py   (best_model.pt 와 같은 폴더에서)
필요:  pip install streamlit torch pillow numpy
"""
import inspect
import os
import threading
from datetime import datetime
from html import escape as esc
from io import BytesIO

import numpy as np
import altair as alt
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# ------------------------------------------------------------------
# 설정
# ------------------------------------------------------------------
MODEL_PATH = "best_model.pt"
IMG_SIZE = 64
CLASSES = ['Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc',
           'Random', 'Scratch', 'Near-full', 'none']  # 학습 로그에 출력된 순서 그대로

# (바깥, 정상 die, 불량 die) 순서의 RGB 값 - 01_prepare_data.py 와 동일
REF_COLORS = np.array([
    [68, 1, 84],      # 0: 웨이퍼 바깥
    [33, 145, 140],   # 1: 정상 die
    [253, 231, 37],   # 2: 불량 die
], dtype=np.float32)


# ------------------------------------------------------------------
# 모델 (02_train_cnn.py 와 동일)
# ------------------------------------------------------------------
def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class WaferCNN(nn.Module):
    def __init__(self, num_classes=len(CLASSES)):
        super().__init__()
        self.block1 = conv_block(3, 32)
        self.block2 = conv_block(32, 64)
        self.block3 = conv_block(64, 128)
        self.block4 = conv_block(128, 128)
        self.pool = nn.MaxPool2d(2)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(self.block1(x))  # 32x32
        x = self.pool(self.block2(x))  # 16x16
        x = self.pool(self.block3(x))  # 8x8
        x = self.block4(x)             # 8x8
        x = self.gap(x).flatten(1)
        return self.fc(self.drop(x))


@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = WaferCNN().to(device)
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state)
    model.eval()
    return model, device


# ------------------------------------------------------------------
# 전처리 / 추론
# ------------------------------------------------------------------
def strip_border_lines(arr: np.ndarray, thresh: float = 0.8, max_lines: int = 2) -> np.ndarray:
    """캡처 테두리처럼 이미지 가장자리를 따라 한 줄로 길게 잡힌 선을 웨이퍼 바깥(0)으로 바꾼다.
    (원형 웨이퍼는 가장자리 줄의 대부분이 바깥이므로, 80% 넘게 채워진 줄은 웨이퍼가 아니라 테두리로 본다.)"""
    arr = arr.copy()
    for _ in range(max_lines):
        changed = False
        for sl in (np.s_[0, :], np.s_[-1, :], np.s_[:, 0], np.s_[:, -1]):
            if (arr[sl] > 0).mean() > thresh:
                arr[sl] = 0
                changed = True
        if not changed:
            break
    return arr


def image_to_wafer_array(img: Image.Image) -> np.ndarray:
    """업로드 이미지 -> 64x64 배열 (0=바깥, 1=정상, 2=불량)."""
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
    px = np.asarray(img, dtype=np.float32)
    dist = ((px[:, :, None, :] - REF_COLORS[None, None]) ** 2).sum(-1)
    return strip_border_lines(dist.argmin(-1).astype(np.uint8))


def wafer_array_to_tensor(arr: np.ndarray) -> torch.Tensor:
    """3채널 원-핫 텐서 (1, 3, H, W)"""
    t = torch.from_numpy(arr).long()
    return F.one_hot(t, num_classes=3).permute(2, 0, 1).float().unsqueeze(0)


def wafer_array_to_rgb(arr: np.ndarray) -> np.ndarray:
    return REF_COLORS[arr].astype(np.uint8)


def predict(arr: np.ndarray) -> np.ndarray:
    model, device = load_model()
    x = wafer_array_to_tensor(arr).to(device)
    with torch.no_grad():
        return torch.softmax(model(x), dim=1)[0].cpu().numpy()


# ------------------------------------------------------------------
# Grad-CAM (마지막 conv_block인 block4, 8x8 feature map 기준)
# ------------------------------------------------------------------
_CAM_LOCK = threading.Lock()  # 캐시된 모델을 여러 접속자가 동시에 쓸 때 hook이 꼬이지 않게


def compute_gradcam(arr: np.ndarray, class_idx: int) -> np.ndarray:
    """class_idx 패턴에 대한 Grad-CAM. (IMG_SIZE, IMG_SIZE) 0~1 배열을 돌려준다."""
    model, device = load_model()
    x = wafer_array_to_tensor(arr).to(device)
    store = {}

    def fwd_hook(module, inp, out):
        store["act"] = out.detach()
        out.register_hook(lambda g: store.__setitem__("grad", g.detach()))

    with _CAM_LOCK:
        handle = model.block4.register_forward_hook(fwd_hook)
        try:
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = model(x)
                logits[0, class_idx].backward()
        finally:
            handle.remove()
            model.zero_grad(set_to_none=True)

    weights = store["grad"].mean(dim=(2, 3), keepdim=True)          # 채널별 중요도
    cam = F.relu((weights * store["act"]).sum(1, keepdim=True))      # 가중합 + ReLU
    cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]
    cam = cam.cpu().numpy()
    cam[arr == 0] = 0.0                                              # 웨이퍼 바깥은 의미 없으므로 제외
    peak = cam.max()
    return cam / peak if peak > 0 else cam


def _jet(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0, 1)
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], -1)


def gradcam_overlay(arr: np.ndarray, cam: np.ndarray, size: int = 384, alpha: float = 0.55) -> Image.Image:
    """전처리 웨이퍼맵 위에 Grad-CAM 히트맵을 겹친 이미지 (웨이퍼 바깥은 그대로)."""
    k = size // IMG_SIZE
    base = wafer_array_to_display(arr).astype(np.float32) / 255
    base = np.repeat(np.repeat(base, k, 0), k, 1)
    inside = np.repeat(np.repeat(arr > 0, k, 0), k, 1)[..., None]
    cam_big = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR),
                         dtype=np.float32) / 255
    out = np.where(inside, (1 - alpha) * base + alpha * _jet(cam_big), base)
    return Image.fromarray((out * 255).astype(np.uint8))


# ------------------------------------------------------------------
# 화면 (발표 PPT 스타일: 민트 포인트 + 둥근 카드)
# ------------------------------------------------------------------
st.set_page_config(page_title="웨이퍼맵 불량 패턴 분류", page_icon="🔬", layout="wide")

ACCENT = "#22B59B"       # 민트 (포인트)
ACCENT_SOFT = "#3ACCAD"
MINT_BG = "#E2F6F2"      # 카드 배경
CORAL = "#F16951"        # 불량 / 경고
LIGHT = "#DCE3E8"        # 비강조 막대, 테두리
TAGLINE = "AI 기반 Wafer Map 불량 패턴 자동 분류"
TEAM = "7조"

# 화면 표시용 색 (모델 입력에는 REF_COLORS를 그대로 사용)
DISPLAY_COLORS = np.array([[238, 242, 245], [34, 181, 155], [241, 105, 81]], dtype=np.uint8)


def wafer_array_to_display(arr: np.ndarray) -> np.ndarray:
    return DISPLAY_COLORS[arr]


CSS = """
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.css');
@import url('https://fonts.googleapis.com/css2?family=Geologica:wght@400;600&display=swap');

.stApp { background: #ffffff; color: #2B2F33; }
.stApp, .stMarkdown, [data-testid="stSidebar"] { font-family: 'Pretendard', 'Noto Sans KR', sans-serif; }
.stApp p, .stApp label, .stApp li { color: #2B2F33; }
.block-container { max-width: 1100px; padding-top: 2.4rem; }
[data-testid="stSidebar"] { background: #F5F8FA; border-right: 1px solid #DCE3E8; }
#MainMenu, footer { visibility: hidden; }

.page-head { display: flex; gap: 18px; align-items: stretch; margin-bottom: 26px; }
.accent-bar { width: 7px; border-radius: 4px; background: #3ACCAD; flex: none; }
.ph-title { font-family: 'Geologica', 'Pretendard', sans-serif; font-size: 2.3rem; font-weight: 400;
            line-height: 1.15; color: #2B2F33 !important; }
.ph-sub { font-size: 1.25rem; font-weight: 500; margin-top: 4px; color: #2B2F33 !important; }
.ph-desc { font-size: 0.9rem; margin-top: 8px; color: #555555 !important; }
.pill { display: inline-block; background: #E2F6F2; color: #22B59B !important; border-radius: 999px;
        padding: 3px 14px; font-size: 0.8rem; font-weight: 500; margin: 12px 8px 0 0; }

.sec-title { font-size: 1.1rem; font-weight: 600; margin: 4px 0 14px 0; display: flex;
             align-items: center; gap: 10px; color: #2B2F33 !important; }
.sec-no { display: inline-flex; align-items: center; justify-content: center; min-width: 34px; height: 24px;
          padding: 0 10px; border-radius: 999px; background: #22B59B; color: #ffffff !important;
          font-family: 'Geologica', sans-serif; font-size: 0.8rem; }

.mint-card { background: #E2F6F2; border-radius: 18px; padding: 20px 24px; margin-bottom: 14px; }
.mc-label { font-size: 0.75rem; letter-spacing: 0.14em; text-transform: uppercase; color: #22B59B !important; }
.mc-value { font-family: 'Geologica', 'Pretendard', sans-serif; font-size: 2.5rem; font-weight: 600;
            color: #22B59B !important; line-height: 1.2; margin: 2px 0; }
.mc-sub { font-size: 0.88rem; color: #555555 !important; }
.stat-row { display: flex; gap: 32px; flex-wrap: wrap; margin-top: 14px; }
.stat-num { font-family: 'Geologica', 'Pretendard', sans-serif; font-size: 2rem; font-weight: 400;
            color: #22B59B !important; line-height: 1.2; }
.stat-num.bad { color: #F16951 !important; }
.stat-label { font-size: 0.82rem; color: #555555 !important; }

.note-card { background: #FDEDEA; border-radius: 14px; padding: 12px 16px; font-size: 0.88rem;
             color: #2B2F33 !important; margin-bottom: 14px; }
.cap { font-size: 0.78rem; color: #8A96A3 !important; margin: 2px 0 16px 0; }

.legend { font-size: 0.85rem; margin: 2px 0 10px 0; color: #555555; }
.lg { margin-right: 14px; white-space: nowrap; }
.lg i { display: inline-block; width: 12px; height: 12px; margin-right: 6px; border-radius: 3px;
        vertical-align: -1px; }

.tbl { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 0.9rem; margin-bottom: 4px; }
.tbl th { background: #22B59B; color: #ffffff !important; font-weight: 500; padding: 9px 12px; text-align: center; }
.tbl th:first-child { border-top-left-radius: 10px; }
.tbl th:last-child { border-top-right-radius: 10px; }
.tbl td { padding: 8px 12px; text-align: center; border-bottom: 1px solid #DCE3E8; color: #2B2F33 !important; }
.tbl tbody tr:nth-child(even) td { background: #F5F8FA; }
.tbl tr.hl td { background: #FDEDEA !important; color: #F16951 !important; font-weight: 600; }

.chk { display: flex; gap: 12px; margin: 12px 0; align-items: flex-start; font-size: 0.95rem;
       color: #2B2F33; line-height: 1.55; }
.chk-dot { flex: none; width: 22px; height: 22px; border-radius: 50%; background: #3ACCAD;
           color: #ffffff; text-align: center; font-size: 0.78rem; line-height: 22px; margin-top: 2px; }

[data-baseweb="tab-highlight"] { background-color: #22B59B !important; }
[data-baseweb="tab-list"] button p { font-size: 1rem; font-weight: 500; }
[data-baseweb="tab-list"] button[aria-selected="true"] p { color: #22B59B !important; }
.stDownloadButton button { background: #22B59B; border: none; border-radius: 999px; }
.stDownloadButton button p { color: #ffffff !important; }
[data-testid="stAlert"] { background: #E2F6F2; border-radius: 14px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

st.markdown(
    f"""
<div class="page-head">
  <div class="accent-bar"></div>
  <div>
    <div class="ph-title">Wafer Map Classifier</div>
    <div class="ph-sub">웨이퍼맵 불량 패턴 자동 분류</div>
    <div class="ph-desc">▶ WM-811K로 학습한 CNN으로 불량 패턴을 분류하고, 정상·불량 die 분포와 수율을 분석합니다</div>
    <div><span class="pill">{esc(TAGLINE)}</span><span class="pill">{esc(TEAM)}</span></div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)


# ---------------- 화면 조각 ----------------
def section(no: str, title: str):
    st.markdown(f'<div class="sec-title"><span class="sec-no">{no}</span>{esc(title)}</div>',
                unsafe_allow_html=True)


def cap(text: str):
    st.markdown(f'<div class="cap">{esc(text)}</div>', unsafe_allow_html=True)


def stat_card(items, label=None):
    """items: (큰 숫자, 설명, 경고색 여부) 목록을 민트 카드로 표시."""
    cells = "".join(
        f'<div><div class="stat-num{" bad" if bad else ""}">{esc(str(num))}</div>'
        f'<div class="stat-label">{esc(lab)}</div></div>'
        for num, lab, bad in items
    )
    head = f'<div class="mc-label">{esc(label)}</div>' if label else ""
    st.markdown(f'<div class="mint-card">{head}<div class="stat-row">{cells}</div></div>',
                unsafe_allow_html=True)


def html_table(df: pd.DataFrame, hl=None):
    head = "".join(f"<th>{esc(str(c))}</th>" for c in df.columns)
    rows = ""
    for i, row in enumerate(df.itertuples(index=False)):
        cls = ' class="hl"' if hl is not None and i == hl else ""
        rows += f"<tr{cls}>" + "".join(f"<td>{esc(str(v))}</td>" for v in row) + "</tr>"
    st.markdown(f'<table class="tbl"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>',
                unsafe_allow_html=True)


def check_list(lines):
    st.markdown("".join(f'<div class="chk"><span class="chk-dot">✓</span><span>{esc(t)}</span></div>'
                        for t in lines), unsafe_allow_html=True)


def style_chart(chart):
    return (chart.configure_view(strokeWidth=0)
                 .configure_axis(labelColor="#555555", titleColor="#8A96A3", domainColor=LIGHT,
                                 tickColor=LIGHT, gridColor="#EEF2F5"))


def confidence_label(p: float) -> str:
    return "높음" if p >= 0.8 else "보통" if p >= 0.5 else "낮음"


# ---------------- 사이드바 ----------------
st.sidebar.markdown("### 입력")
file = st.sidebar.file_uploader("웨이퍼맵 이미지 (PNG/JPG)", type=["png", "jpg", "jpeg"])
st.sidebar.markdown("---")
st.sidebar.markdown("**분류 대상 패턴**")
st.sidebar.caption(", ".join(CLASSES))
st.sidebar.markdown("**입력 이미지 색상 기준**")
st.sidebar.caption("보라: 웨이퍼 바깥 / 청록: 정상 die / 노랑: 불량 die")

# 수율 판정 기준 (예시 값 - 과제/발표에 맞게 조정하세요)
YIELD_GOOD = 95.0
YIELD_WARN = 85.0

# 패턴별로 불량이 몰리는 영역 (영역으로 설명되는 패턴만)
PATTERN_ZONE = {"Center": "중심부", "Donut": "중간부",
                "Edge-Ring": "가장자리", "Edge-Loc": "가장자리"}
ZONE_ORDER = ["중심부", "중간부", "가장자리"]

# 패턴별로 일반적으로 언급되는 원인 후보 (참고용 - 발표/보고서에 쓰기 전에 교재·논문으로 확인하세요)
PATTERN_CAUSE = {
    "Center": "중심부 쪽 공정 균일도 편차(증착·식각·연마 등)",
    "Donut": "웨이퍼 중간 영역의 공정 편차(식각·증착 균일도, 온도 분포 등)",
    "Edge-Loc": "가장자리 일부 구간의 국부적 문제(핸들링 접촉, 가장자리 식각·세정 편차 등)",
    "Edge-Ring": "가장자리 둘레 전체의 공정 편차(식각·증착의 가장자리 효과, 세정·코팅 편차 등)",
    "Loc": "국소 오염이나 파티클, 국부적인 공정 이상",
    "Random": "웨이퍼 전반에 흩어진 파티클·오염 등 특정 위치와 무관한 불량",
    "Scratch": "이송·접촉 과정이나 연마(CMP) 중 생긴 기계적 손상",
    "Near-full": "공정 전반의 심각한 이상이나 장비 문제",
}


def yield_grade(y: float) -> str:
    return "양호" if y >= YIELD_GOOD else "주의" if y >= YIELD_WARN else "불량"


def zone_yield(arr: np.ndarray) -> list:
    """웨이퍼 중심 기준 반지름을 3등분해서 영역별 수율을 계산."""
    mask = arr > 0
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    yy, xx = np.indices(arr.shape)
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmax = r[mask].max() or 1.0
    rn = r / rmax
    bounds = [("중심부", 0.0, 1 / 3), ("중간부", 1 / 3, 2 / 3), ("가장자리", 2 / 3, 1.01)]
    total_defect = int((arr == 2).sum())
    rows = []
    for name, lo, hi in bounds:
        m = mask & (rn >= lo) & (rn < hi)
        n, d = int((m & (arr == 1)).sum()), int((m & (arr == 2)).sum())
        t = n + d
        rows.append({
            "영역": name, "정상 die": n, "불량 die": d,
            "수율(%)": n / t * 100 if t else None,
            "전체 불량 중 비중(%)": d / total_defect * 100 if total_defect else 0.0,
        })
    return rows


def build_summary(yield_pct: float, defect: int, zones: list, pred: str) -> list:
    """수율 분석 요약 문장 목록 (화면과 PDF에서 같이 사용)."""
    valid = [z for z in zones if z["수율(%)"] is not None]
    if not valid:
        return []
    worst = min(valid, key=lambda z: z["수율(%)"])
    lines = [
        f"웨이퍼 전체 수율은 {yield_pct:.1f}%({yield_grade(yield_pct)})이며, "
        f"불량 die {defect}개로 인한 수율 손실은 {100 - yield_pct:.1f}%p입니다.",
        f"수율이 가장 낮은 영역은 {worst['영역']}({worst['수율(%)']:.1f}%)이고, "
        f"전체 불량 die의 {worst['전체 불량 중 비중(%)']:.1f}%가 이 영역에 있습니다. "
        "(영역마다 die 수가 달라 수율(%)로 비교했습니다.)",
    ]
    if pred in PATTERN_ZONE:
        exp = PATTERN_ZONE[pred]
        if exp == worst["영역"]:
            lines.append(f"예측 패턴({pred})은 {exp}에 불량이 몰리는 형태로, "
                         "영역별 수율 분포와 일치합니다.")
        else:
            lines.append(f"예측 패턴({pred})은 {exp}에 불량이 몰리는 형태인데 "
                         f"수율이 가장 낮은 영역은 {worst['영역']}입니다. "
                         "복합 패턴이거나 분류 확신이 낮을 수 있으니 전처리 맵을 함께 확인하세요.")
    elif pred == "none":
        lines.append("특이한 불량 패턴이 없다고 예측했습니다.")
    else:
        lines.append(f"예측 패턴({pred})은 중심/중간/가장자리 구분으로 "
                     "설명되지 않는 형태라, 영역별 수율은 참고용으로 보세요.")
    if pred in PATTERN_CAUSE:
        lines.append(f"참고: {pred} 패턴은 일반적으로 {PATTERN_CAUSE[pred]} 등이 원인 후보로 언급됩니다. "
                     "이미지만으로 원인을 확정할 수는 없으니 공정 이력과 함께 확인하세요.")
    return lines


def find_korean_font():
    """PDF에 쓸 한글 TrueType 폰트 경로를 찾는다 (없으면 None)."""
    candidates = [
        "NanumGothic.ttf", "fonts/NanumGothic.ttf",            # 프로젝트 폴더에 넣은 폰트
        "C:/Windows/Fonts/malgun.ttf",                          # Windows 기본 (맑은 고딕)
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",      # Linux / Streamlit Cloud (packages.txt)
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def fmt_p(p: float) -> str:
    """확률 표기: 100.0%/0.0% 같은 극단값은 '99.9% 이상', '0.1% 미만'으로."""
    if p >= 0.9995:
        return "99.9% 이상"
    if p < 0.0005:
        return "0.1% 미만"
    return f"{p * 100:.1f}%"


def build_pdf(orig, arr, probs, top, normal, defect, total, zones, summary, cam=None) -> bytes:
    """분석 결과를 PDF 보고서(bytes)로 만든다. reportlab 필요."""
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    from reportlab.graphics.shapes import Drawing, Rect, String
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (Image as RLImage, KeepTogether, Paragraph,
                                    PageBreak, SimpleDocTemplate, Spacer, Table, TableStyle)
    from xml.sax.saxutils import escape

    path = find_korean_font()
    if path:
        pdfmetrics.registerFont(TTFont("KR", path))
        font = "KR"
    else:  # 폰트 파일이 없으면 내장 한글 CID 폰트 (일부 뷰어에서 글자가 안 보일 수 있음)
        font = "HYSMyeongJo-Medium"
        pdfmetrics.registerFont(UnicodeCIDFont(font))

    mint, mint_bg = colors.HexColor(ACCENT), colors.HexColor(MINT_BG)
    coral, coral_bg = colors.HexColor(CORAL), colors.HexColor("#FDEDEA")
    light, ink = colors.HexColor(LIGHT), colors.HexColor("#2B2F33")
    grey, row_bg = colors.HexColor("#8A96A3"), colors.HexColor("#F5F8FA")
    W = 174 * mm  # 본문 폭 (좌우 여백 18mm)

    def ps(name, **kw):
        return ParagraphStyle(name, fontName=font, textColor=kw.pop("textColor", ink), **kw)

    title = ps("title", fontSize=20, leading=26)
    sub = ps("sub", fontSize=9, leading=13, textColor=grey)
    h2 = ps("h2", fontSize=12, leading=16, textColor=mint)
    body = ps("body", fontSize=9.5, leading=15)
    bullet = ps("bullet", fontSize=9.5, leading=15, leftIndent=12, bulletIndent=0, spaceAfter=3)
    small = ps("small", fontSize=8, leading=11, textColor=grey)
    cap_c = ps("cap_c", fontSize=8, leading=11, textColor=grey, alignment=TA_CENTER)
    k_lab = ps("k_lab", fontSize=8.5, leading=12, textColor=mint, alignment=TA_CENTER)
    k_val = ps("k_val", fontSize=22, leading=28, alignment=TA_CENTER)
    k_sub = ps("k_sub", fontSize=8.5, leading=12, textColor=colors.HexColor("#555555"), alignment=TA_CENTER)

    def img_flowable(pil_img, max_w, max_h):
        buf = BytesIO()
        pil_img.convert("RGB").save(buf, format="PNG")
        buf.seek(0)
        w, h = pil_img.size
        scale = min(max_w / w, max_h / h)
        return RLImage(buf, width=w * scale, height=h * scale)

    def heading(text):
        t = Table([[Paragraph(text, h2)]], colWidths=[W])
        t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.8, mint),
                               ("LEFTPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                               ("TOPPADDING", (0, 0), (-1, -1), 0)]))
        return t

    def note(text, bg=mint_bg):
        t = Table([[Paragraph(text, body)]], colWidths=[W])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg),
                               ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                               ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
        return t

    def prob_bar(p, width=76 * mm, height=4 * mm):
        d = Drawing(width, height)
        d.add(Rect(0, 0, width, height, fillColor=light, strokeColor=None))
        if p > 0:
            d.add(Rect(0, 0, max(width * float(p), 0.6 * mm), height, fillColor=mint, strokeColor=None))
        d.hAlign = "LEFT"
        return d

    gap = Spacer(1, 14)
    conf = confidence_label(probs[top])
    order = np.argsort(probs)[::-1]
    second = int(order[1])
    has_total = total > 0
    yield_pct = normal / total * 100 if has_total else None
    grade = yield_grade(yield_pct) if has_total else None
    ratio = defect / total * 100 if has_total else None

    # ---------- 머리말 ----------
    head = Table([[None, [Paragraph("웨이퍼맵 불량 패턴 분석 보고서", title),
                          Paragraph(datetime.now().strftime("작성 일시 %Y-%m-%d %H:%M") + f"  ·  {TEAM}", sub)]]],
                 colWidths=[3 * mm, W - 3 * mm])
    head.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), mint), ("LEFTPADDING", (1, 0), (1, 0), 10),
                              ("LEFTPADDING", (0, 0), (0, 0), 0), ("RIGHTPADDING", (0, 0), (0, 0), 0),
                              ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))

    # ---------- 핵심 결과 카드 3개 ----------
    def kpi(label, value, color, subtext):
        return [Paragraph(label, k_lab),
                Paragraph(f"<font color='{color}'>{escape(value)}</font>", k_val),
                Paragraph(escape(subtext), k_sub)]

    ycolor = ACCENT if grade == "양호" else CORAL
    cards = Table([[
        kpi("예측 패턴", CLASSES[top], ACCENT, f"확률 {fmt_p(probs[top])} · 신뢰도 {conf}"),
        kpi("웨이퍼 수율", f"{yield_pct:.1f}%" if has_total else "-", ycolor,
            f"판정 {grade}" if has_total else "die를 인식하지 못함"),
        kpi("불량 die 비율", f"{ratio:.1f}%" if has_total else "-", CORAL,
            f"불량 {defect} / 전체 {total}"),
    ]], colWidths=[W / 3] * 3)
    cards.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), mint_bg),
                               ("LINEAFTER", (0, 0), (1, 0), 8, colors.white),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("TOPPADDING", (0, 0), (-1, -1), 11), ("BOTTOMPADDING", (0, 0), (-1, -1), 11)]))

    story = [head, Spacer(1, 12), cards, gap]
    sec_no = 0

    def next_heading(text):
        nonlocal sec_no
        sec_no += 1
        return heading(f"{sec_no}. {text}")

    # ---------- 종합 해석 (결론 먼저) ----------
    lines = []
    if has_total:
        lines.append(f"이 웨이퍼는 {CLASSES[top]} 패턴으로 분류되었고(확률 {fmt_p(probs[top])}, 신뢰도 {conf}), "
                     f"수율은 {yield_pct:.1f}%로 '{grade}' 수준입니다.")
    else:
        lines.append(f"이 웨이퍼는 {CLASSES[top]} 패턴으로 분류되었습니다(확률 {fmt_p(probs[top])}, 신뢰도 {conf}).")
    lines += summary
    sec4 = [next_heading("종합 해석"), Spacer(1, 8)]
    sec4 += [Paragraph(escape(t), bullet, bulletText="•") for t in lines]
    story += [KeepTogether(sec4), gap]

    # ---------- 1. 입력 및 판단 근거 ----------
    prep = Image.fromarray(wafer_array_to_display(arr)).resize((384, 384), Image.NEAREST)
    items = [(orig, "그림 1. 업로드한 원본 이미지"), (prep, "그림 2. 전처리된 웨이퍼맵 (64×64)")]
    if cam is not None:
        items.append((gradcam_overlay(arr, cam), f"그림 3. Grad-CAM ({CLASSES[top]} 기준)"))
    cw = W / len(items)
    pics = Table([[img_flowable(p, 54 * mm, 54 * mm) for p, _ in items],
                  [Paragraph(c, cap_c) for _, c in items]], colWidths=[cw] * len(items))
    pics.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
                              ("TOPPADDING", (0, 0), (-1, 0), 8), ("BOTTOMPADDING", (0, 0), (-1, 0), 3)]))
    sec1 = [next_heading("입력 및 판단 근거"), pics]
    if cam is not None and has_total:
        hot = (cam >= 0.5) & (arr > 0)
        n_hot = int(hot.sum())
        share = n_hot / total * 100
        hot_def = float((arr[hot] == 2).mean() * 100) if n_hot else 0.0
        base_def = defect / total * 100
        if n_hot == 0:
            msg = "Grad-CAM에서 뚜렷하게 주목한 영역이 나타나지 않았습니다."
        elif CLASSES[top] == "Near-full":
            msg = ("Near-full은 웨이퍼 대부분이 불량이라, 주목 영역과 불량 die 위치를 구분해서 해석하기 어렵습니다.")
        elif hot_def >= base_def * 1.5 or hot_def - base_def >= 15:
            msg = (f"모델이 크게 주목한 영역(중요도 0.5 이상)은 웨이퍼의 {share:.0f}%이고, 이 영역의 불량 die 비율은 "
                   f"{hot_def:.0f}%로 웨이퍼 전체 평균({base_def:.0f}%)보다 높습니다. "
                   f"모델이 불량 die가 모인 위치를 근거로 {CLASSES[top]}(으)로 판단했다고 볼 수 있습니다.")
        else:
            msg = (f"모델이 크게 주목한 영역(중요도 0.5 이상)의 불량 die 비율은 {hot_def:.0f}%로 웨이퍼 전체 평균"
                   f"({base_def:.0f}%)과 비슷합니다. 판단 근거가 불량 die의 위치와 뚜렷하게 연결되지 않으니 "
                   "결과를 신중하게 해석하세요.")
        sec1 += [Spacer(1, 4), note("<b>해석</b>  " + escape(msg))]
    story += [KeepTogether(sec1), PageBreak()]

    # ---------- 2. 분류 결과 ----------
    rows = [["순위", "패턴", "확률", "분포"]]
    for r, i in enumerate(order[:3]):
        rows.append([str(r + 1), CLASSES[i], fmt_p(probs[i]), prob_bar(probs[i])])
    rest = float(probs[order[3:]].sum())
    rows.append(["-", f"나머지 {len(CLASSES) - 3}개 합계", fmt_p(rest), prob_bar(rest)])
    ct = Table(rows, colWidths=[16 * mm, 46 * mm, 32 * mm, 80 * mm])
    ct.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), font), ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BACKGROUND", (0, 0), (-1, 0), mint), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, row_bg]),
        ("TEXTCOLOR", (0, 1), (2, 1), mint),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, light),
        ("ALIGN", (0, 0), (2, -1), "CENTER"), ("ALIGN", (3, 0), (3, -1), "LEFT"),
        ("LEFTPADDING", (3, 0), (3, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    sec2 = [next_heading("분류 결과"), Spacer(1, 8), ct, Spacer(1, 3),
            Paragraph("표 1. 상위 3개 예측 패턴 (나머지 패턴은 합계로 표시)", small)]
    if probs[top] - probs[second] < 0.2:
        sec2 += [Spacer(1, 6), note(f"<b>확인 필요</b>  2순위 {escape(CLASSES[second])}({fmt_p(probs[second])})와 "
                                    "확률 차이가 작아 해석에 주의가 필요합니다.", coral_bg)]
    story += [KeepTogether(sec2), gap]

    # ---------- 3. 불량 분포 및 수율 ----------
    if has_total:
        valid = [z for z in zones if z["수율(%)"] is not None]
        worst_name = min(valid, key=lambda z: z["수율(%)"])["영역"] if valid else None
        zt_rows = [["영역", "정상 die", "불량 die", "수율(%)", "비중(%)"]]
        for z in zones:
            zt_rows.append([z["영역"], str(z["정상 die"]), str(z["불량 die"]),
                            "-" if z["수율(%)"] is None else f"{z['수율(%)']:.1f}",
                            f"{z['전체 불량 중 비중(%)']:.1f}"])
        zt = Table(zt_rows, colWidths=[18 * mm, 17 * mm, 17 * mm, 16 * mm, 16 * mm])
        zstyle = [("FONTNAME", (0, 0), (-1, -1), font), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                  ("BACKGROUND", (0, 0), (-1, 0), mint), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                  ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, row_bg]),
                  ("LINEBELOW", (0, 1), (-1, -1), 0.4, light), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                  ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                  ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]
        for r, z in enumerate(zones, start=1):
            if z["영역"] == worst_name:
                zstyle += [("BACKGROUND", (0, r), (-1, r), coral_bg), ("TEXTCOLOR", (0, r), (-1, r), coral)]
        zt.setStyle(TableStyle(zstyle))

        cw_, ch_ = 84 * mm, 54 * mm
        chart = Drawing(cw_, ch_)
        bc = VerticalBarChart()
        bc.x, bc.y, bc.width, bc.height = 32, 22, cw_ - 46, ch_ - 40
        bc.data = [[float(z["수율(%)"] or 0) for z in zones]]
        bc.categoryAxis.categoryNames = [z["영역"] for z in zones]
        bc.categoryAxis.labels.fontName = font
        bc.categoryAxis.labels.fontSize = 8
        bc.valueAxis.valueMin, bc.valueAxis.valueMax, bc.valueAxis.valueStep = 0, 100, 20
        bc.valueAxis.labels.fontName = font
        bc.valueAxis.labels.fontSize = 7
        bc.valueAxis.gridStrokeColor = light
        bc.valueAxis.visibleGrid = True
        bc.bars.strokeColor = None
        bc.bars[0].fillColor = mint
        for idx, z in enumerate(zones):
            if z["영역"] == worst_name:
                bc.bars[(0, idx)].fillColor = coral
        bc.barWidth = 18
        bc.barLabelFormat = "%.1f"
        bc.barLabels.fontName = font
        bc.barLabels.fontSize = 8
        bc.barLabels.nudge = 7
        chart.add(bc)
        chart.add(String(0, ch_ - 8, "수율(%)", fontName=font, fontSize=8, fillColor=grey))

        both = Table([[zt, chart],
                      [Paragraph("표 2. 영역별 수율 (반지름 3등분, 비중=전체 불량 중 비율)", cap_c),
                       Paragraph("그림 4. 영역별 수율 (가장 낮은 영역 강조)", cap_c)]],
                     colWidths=[W / 2, W / 2])
        both.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
                                  ("VALIGN", (0, 1), (-1, 1), "TOP"), ("TOPPADDING", (0, 1), (-1, 1), 4)]))
        story += [KeepTogether([next_heading("불량 분포 및 수율"), Spacer(1, 8),
                                Paragraph(f"정상 die {normal}개 / 불량 die {defect}개 / 전체 {total}개 · "
                                          f"웨이퍼 수율 {yield_pct:.1f}% ({grade})", body),
                                Spacer(1, 6), both]), gap]

    story += [Spacer(1, 10), Paragraph(
        "본 보고서는 WM-811K로 학습한 CNN의 예측 결과이며, 64×64로 줄인 이미지 기준의 근사값입니다. "
        f"수율 판정 기준({YIELD_GOOD:.0f}% 이상 양호, {YIELD_WARN:.0f}% 이상 주의)은 예시입니다. "
        "Grad-CAM은 모델이 주목한 위치를 보여줄 뿐 불량의 원인을 증명하지는 않습니다.", small)]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(light)
        canvas.line(18 * mm, 14 * mm, A4[0] - 18 * mm, 14 * mm)
        canvas.setFont(font, 7.5)
        canvas.setFillColor(grey)
        canvas.drawString(18 * mm, 9.5 * mm, f"웨이퍼맵 불량 패턴 분석 보고서 · {TEAM}")
        canvas.drawRightString(A4[0] - 18 * mm, 9.5 * mm, f"{doc.page}")
        canvas.restoreState()

    out = BytesIO()
    SimpleDocTemplate(out, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                      topMargin=16 * mm, bottomMargin=20 * mm,
                      title="웨이퍼맵 불량 패턴 분석 보고서").build(story, onFirstPage=footer, onLaterPages=footer)
    return out.getvalue()


# ---------------- 추론 ----------------
if file is not None:
    orig = Image.open(file)
    arr = image_to_wafer_array(orig)
    probs = predict(arr)
    order = np.argsort(probs)[::-1]
    top, second = int(order[0]), int(order[1])
    normal, defect = int((arr == 1).sum()), int((arr == 2).sum())
    total = normal + defect
    ratio = defect / total * 100 if total else 0.0

    zones_all = zone_yield(arr) if total else []
    summary_all = build_summary(normal / total * 100, defect, zones_all, CLASSES[top]) if total else []
    try:
        cam_top = compute_gradcam(arr, top)
    except Exception as e:
        cam_top = None
        st.sidebar.warning(f"Grad-CAM 계산 중 오류가 났어요: {e}")
    st.sidebar.markdown("---")
    st.sidebar.markdown("**보고서**")
    try:
        st.sidebar.download_button(
            "PDF 보고서 다운로드",
            data=build_pdf(orig, arr, probs, top, normal, defect, total, zones_all, summary_all, cam_top),
            file_name="wafer_report.pdf", mime="application/pdf")
    except ImportError:
        st.sidebar.caption("PDF 기능을 쓰려면 `python -m pip install reportlab` 후 다시 실행하세요.")
    except Exception as e:
        st.sidebar.warning(f"PDF 생성 중 오류가 났어요: {e}")

tab1, tab_cam, tab_dy, tab3 = st.tabs(["분류 결과", "Grad-CAM", "불량 분포 · 수율", "모델 정보"])

# ---------------- 탭 1: 분류 결과 ----------------
with tab1:
    if file is None:
        st.info("왼쪽 사이드바에서 웨이퍼맵 이미지를 업로드하세요.")
    else:
        left, right = st.columns([1.1, 1], gap="large")

        with left:
            section("01", "입력 및 전처리")
            a, b = st.columns(2)
            with a:
                st.image(orig, width=250)
                cap("그림 1. 업로드한 원본 이미지")
            with b:
                prep = Image.fromarray(wafer_array_to_display(arr)).resize((384, 384), Image.NEAREST)
                st.image(prep, width=250)
                cap("그림 2. 전처리된 웨이퍼맵 (64×64)")
            legend = "".join(
                f'<span class="lg"><i style="background:rgb({int(c[0])},{int(c[1])},{int(c[2])})"></i>{name}</span>'
                for c, name in zip(DISPLAY_COLORS, ["웨이퍼 바깥", "정상 die", "불량 die"])
            )
            st.markdown(f'<div class="legend">{legend}</div>', unsafe_allow_html=True)

        with right:
            section("02", "분류 결과")
            conf = confidence_label(probs[top])
            st.markdown(
                f"""
<div class="mint-card">
  <div class="mc-label">Prediction</div>
  <div class="mc-value">{esc(CLASSES[top])}</div>
  <div class="mc-sub">예측된 불량 패턴</div>
  <div class="stat-row">
    <div><div class="stat-num">{probs[top] * 100:.1f}%</div><div class="stat-label">예측 확률</div></div>
    <div><div class="stat-num{' bad' if conf == '낮음' else ''}">{conf}</div><div class="stat-label">신뢰도</div></div>
    <div><div class="stat-num">{esc(CLASSES[second])}</div><div class="stat-label">2순위 ({probs[second] * 100:.1f}%)</div></div>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )
            if probs[top] - probs[second] < 0.2:
                st.markdown(
                    f'<div class="note-card"><b>확인 필요</b> · 2순위 {esc(CLASSES[second])}'
                    f'({probs[second] * 100:.1f}%)와 확률 차이가 작아 해석에 주의가 필요합니다.</div>',
                    unsafe_allow_html=True)

            df = pd.DataFrame({"패턴": CLASSES, "확률": probs})
            df["is_top"] = [i == top for i in range(len(CLASSES))]
            df = df.sort_values("확률", ascending=False)
            base = alt.Chart(df).encode(
                y=alt.Y("패턴:N", sort=None, title=None),
                x=alt.X("확률:Q", scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%", title=None)),
            )
            bars = base.mark_bar(cornerRadiusEnd=4).encode(
                color=alt.condition("datum.is_top", alt.value(ACCENT), alt.value(LIGHT))
            )
            labels = base.mark_text(align="left", dx=4, color="#555555").encode(
                text=alt.Text("확률:Q", format=".1%")
            )
            st.altair_chart(style_chart((bars + labels).properties(height=300)))
            cap("그림 3. 패턴별 예측 확률")

            top5 = df.head(5)
            html_table(pd.DataFrame({
                "순위": range(1, len(top5) + 1),
                "패턴": top5["패턴"].values,
                "확률(%)": [f"{v:.1f}" for v in top5["확률"].values * 100],
            }))
            cap("표 1. 상위 5개 예측 패턴")

# ---------------- 탭 2: Grad-CAM ----------------
with tab_cam:
    if file is None:
        st.info("왼쪽 사이드바에서 웨이퍼맵 이미지를 업로드하세요.")
    elif cam_top is None:
        st.warning("Grad-CAM을 계산하지 못했습니다. 사이드바의 오류 메시지를 확인해 주세요.")
    else:
        section("03", "Grad-CAM · 모델의 판단 근거")
        target = st.selectbox("근거를 확인할 패턴", CLASSES, index=top,
                              help="기본값은 모델이 예측한 패턴입니다. 다른 패턴을 고르면 그 패턴이라고 판단할 만한 영역을 보여줍니다.")
        t_idx = CLASSES.index(target)
        cam = cam_top if t_idx == top else compute_gradcam(arr, t_idx)
        if t_idx != top:
            st.markdown(f'<div class="note-card"><b>참고</b> · 모델의 예측은 {esc(CLASSES[top])}이고, '
                        f'지금은 {esc(target)}({probs[t_idx] * 100:.1f}%) 기준으로 본 결과입니다.</div>',
                        unsafe_allow_html=True)

        g1, g2 = st.columns(2, gap="large")
        with g1:
            prep_cam = Image.fromarray(wafer_array_to_display(arr)).resize((384, 384), Image.NEAREST)
            st.image(prep_cam, width=300)
            cap("그림 4. 전처리된 웨이퍼맵")
        with g2:
            st.image(gradcam_overlay(arr, cam), width=300)
            cap(f"그림 5. Grad-CAM ({target} 기준)")
            st.markdown(
                '<div style="width:300px"><div style="height:10px;border-radius:5px;'
                'background:linear-gradient(90deg,#00007f,#0000ff,#00ffff,#ffff00,#ff0000,#7f0000)"></div>'
                '<div style="display:flex;justify-content:space-between;font-size:0.78rem;color:#8A96A3">'
                '<span>영향 낮음</span><span>영향 높음</span></div></div>', unsafe_allow_html=True)

        wafer_px = int((arr > 0).sum())
        hot = (cam >= 0.5) & (arr > 0)
        n_hot = int(hot.sum())
        hot_defect = float((arr[hot] == 2).mean() * 100) if n_hot else 0.0
        stat_card([(f"{n_hot / max(wafer_px, 1) * 100:.0f}%", "주목 영역(0.5 이상)이 웨이퍼에서 차지하는 비율", False),
                   (f"{hot_defect:.0f}%", "주목 영역 중 불량 die 비율", False)], label="Attention")
        cap("Grad-CAM 값은 이미지마다 최댓값을 1로 맞춘 상대적 중요도이고, 8×8 feature map을 늘려서 그린 것이라 경계가 흐릿합니다.")

        st.markdown("**해석 방법**")
        check_list([
            "빨간 영역이 예측 패턴의 위치와 맞으면 (예: Edge-Ring이면 가장자리) 모델이 올바른 근거로 판단한 것입니다.",
            "빨간 영역이 불량 die가 아닌 엉뚱한 곳에 있으면, 배경이나 전처리 영향을 받았을 수 있으니 주의해서 보세요.",
            "확률 차이가 작은 패턴 쌍은 위에서 패턴을 바꿔 가며 비교하면 모델이 무엇 때문에 헷갈렸는지 볼 수 있습니다.",
        ])

# ---------------- 탭 3: 불량 분포 · 수율 ----------------
with tab_dy:
    if file is None:
        st.info("왼쪽 사이드바에서 웨이퍼맵 이미지를 업로드하세요.")
    elif total == 0:
        st.warning("웨이퍼 영역(정상/불량 die)을 인식하지 못했습니다. 이미지의 색상을 확인해 주세요.")
    else:
        yield_pct = normal / total * 100
        grade = yield_grade(yield_pct)
        section("04", "불량 분포 · 수율 분석")
        stat_card([(f"{yield_pct:.1f}%", "웨이퍼 수율", False),
                   (grade, "수율 판정", grade == "불량"),
                   (normal, "정상 die", False),
                   (defect, "불량 die", True),
                   (f"{ratio:.1f}%", "불량 비율", True)], label="Wafer Yield")
        cap("수율 = 정상 die ÷ (정상 die + 불량 die) × 100. "
            f"판정 기준(예시): {YIELD_GOOD:.0f}% 이상 양호, {YIELD_WARN:.0f}% 이상 주의, 미만 불량. "
            "64×64로 줄인 이미지 기준의 근사값이며, 실제 die 개수와는 다를 수 있습니다.")

        d1, d2 = st.columns(2, gap="large")
        with d1:
            st.bar_chart(pd.Series((arr == 2).sum(axis=1), name="불량 수"), color=CORAL)
            cap("그림 6. 행(row)별 불량 die 수")
        with d2:
            st.bar_chart(pd.Series((arr == 2).sum(axis=0), name="불량 수"), color=CORAL)
            cap("그림 7. 열(column)별 불량 die 수")

        zones = zone_yield(arr)
        zdf = pd.DataFrame(zones)
        valid = zdf.dropna(subset=["수율(%)"])
        worst = valid.loc[valid["수율(%)"].idxmin()] if len(valid) else None

        zl, zr = st.columns(2, gap="large")
        with zl:
            show = pd.DataFrame({
                "영역": zdf["영역"], "정상 die": zdf["정상 die"], "불량 die": zdf["불량 die"],
                "수율(%)": ["-" if pd.isna(v) else f"{v:.1f}" for v in zdf["수율(%)"]],
                "불량 비중(%)": [f"{v:.1f}" for v in zdf["전체 불량 중 비중(%)"]],
            })
            hl = int(zdf.index[zdf["영역"] == worst["영역"]][0]) if worst is not None else None
            html_table(show, hl=hl)
            cap("표 2. 영역별 수율 (중심~가장자리를 반지름 기준 3등분, 가장 낮은 영역 강조)")
        with zr:
            if worst is not None:
                cdf = valid.copy()
                cdf["is_min"] = cdf["영역"] == worst["영역"]
                zbase = alt.Chart(cdf).encode(
                    x=alt.X("영역:N", sort=ZONE_ORDER, title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("수율(%):Q", scale=alt.Scale(domain=[0, 100]), title="수율(%)"),
                )
                zbars = zbase.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                    color=alt.condition("datum.is_min", alt.value(CORAL), alt.value(ACCENT))
                )
                zlabels = zbase.mark_text(dy=-8, color="#555555").encode(
                    text=alt.Text("수율(%):Q", format=".1f")
                )
                st.altair_chart(style_chart((zbars + zlabels).properties(height=260)))
                cap("그림 8. 영역별 수율")

        if worst is not None:
            st.markdown("**분석 요약**")
            check_list(build_summary(yield_pct, defect, zones, CLASSES[top]))

# ---------------- 탭 4: 모델 정보 ----------------
with tab3:
    section("05", "모델 성능 (테스트셋)")
    stat_card([("0.9388", "Accuracy", False), ("0.9230", "Macro F1", False)], label="Test Set")

    f1 = pd.DataFrame({
        "패턴": ["Edge-Ring", "Center", "Near-full", "none", "Random",
                 "Edge-Loc", "Donut", "Scratch", "Loc"],
        "F1": ["0.983", "0.965", "0.936", "0.936", "0.930", "0.911", "0.910", "0.876", "0.861"],
    })
    html_table(f1, hl=len(f1) - 1)
    cap("표 3. 클래스별 F1 (가장 낮은 패턴 강조 · Near-full은 테스트 샘플 22장으로 수가 적음)")

    for name, title in [("confusion_matrix.png", "그림 9. 혼동 행렬"),
                        ("training_curves.png", "그림 10. 학습 곡선")]:
        if os.path.exists(name):
            st.image(name, caption=title)
        else:
            cap(f"{name} 파일을 app.py와 같은 폴더에 넣으면 여기에 표시돼요.")

    with st.expander("CNN 구조 코드 보기"):
        st.code(inspect.getsource(WaferCNN), language="python")
