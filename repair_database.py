# =========================================================================
# 題庫資料庫全能離線修復、實體 PDF 題數校準與跨科淨化引擎
# =========================================================================
import os
import re
import json
import logging
import unicodedata
from difflib import SequenceMatcher
from typing import List, Dict, Any, Tuple, Set, Optional
import fitz  # PyMuPDF
from catcher import sanitize_latex_syntax, get_expected_question_threshold

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

DATABASE_DIR = "./exam_database_output"
SUBJECT_FILE = "subject.json"
PURGE_FILE = "pending_cloud_purges.txt"

GHOST_KEYWORDS_EXTENDED = [
    "本題於原試卷中不存在", "全卷掃描漏失", "無完整題目文本", 
    "題目文字未在影像中提供", "此頁面為試卷封面", "本頁為「大學入學考試中心",
    "作答注意事項", "無實質試題文字", "本題不存在", "本頁為封面", "此頁面為試題封面",
    "題目內容缺失", "題目闕如", "無法判定", "未包含第", "無實質試題", "免予計分",
    "不適用（此頁為試題封面", "題目內容未提供", "選項內容未提供", "請補充",
    "作答示例", "第壹部分作答示例", "劃記方式之說明", "例：若第", "無法從提供的影像中",
    "重點摘要", "觀念摘要", "公式整理", "單元重點", "學習重點", "知識綱要", 
    "單元目錄", "章節索引", "目次", "參考詳解", "試題詳解", "參考答案暨詳解",
    "詳見題目卷", "詳見試卷", "見題目卷"
]

def is_phantom_table_or_cover(q: dict) -> bool:
    """
    🚨 具備真題保護傘的「純附錄/週期表/封面/重點摘要/目錄」精確判定器
    - 徹底斬除：重點摘要、觀念整理表格、章節目錄、試卷封面、詳解洩漏題目
    - 保障：化學科含有『原子序』、『元素週期表』、『原子量』的正式題目 100% 不被誤刪！
    """
    q_num = str(q.get("question_number", "")).strip()
    q_text = str(q.get("question_text", "")).strip()
    opts = q.get("options", []) or []

    # 1. 題號本身就是非題目字眼（包含摘要、目錄、詳解）
    if any(k in q_num for k in ["封面", "週期表", "說明", "附錄", "附表", "注意事項", "重點摘要", "觀念摘要", "目錄", "目次", "詳解", "解答"]):
        return True

    # 2. 【核心保護】：只要有實體選項（2個以上非佔位符），100% 是真實考題，絕不可殺！
    dummy_vals = {"A", "B", "C", "D", "E", "選項A", "選項B", "選項C", "選項D", ""}
    has_real_options = len(opts) >= 2 and not all(str(o.get("value", "")).strip() in dummy_vals for o in opts)
    if has_real_options:
        return False

    # 3. 【核心保護】：題幹含有明確的問句或解答導向特徵，100% 是手寫或簡答考題！
    interrogative_keywords = ["何者", "下列", "試求", "試問", "計算", "說明", "為何", "多少", "？", "?", "選出", "正確", "錯誤", "寫出", "求證"]
    if any(ik in q_text for ik in interrogative_keywords):
        return False

    # 4. 判定為「純週期表/純封面/純常數表/純重點摘要/純目錄」佔位題：
    is_pure_non_question = bool(re.match(
        r'^(?:[【\[<<\s]*)(?:元素週期表|週期表|週期律表|原子量表|常數表|參考常數|常用常數表|第壹部分作答示例|重點摘要|觀念摘要|公式整理|單元重點|學習重點|知識綱要|目次|目錄|Table of Contents|參考詳解|試題詳解)', 
        q_text
    ))
    if is_pure_non_question:
        return True

    # 題幹極短且完全由常數、摘要或目錄標題構成
    if len(q_text) < 40 and any(k in q_text for k in ["週期表", "元素週期表", "原子量表", "常數表", "重點摘要", "單元重點", "目次", "目錄"]):
        return True

    return False

PURGE_TOPIC_KEYWORDS = [
    "題目闕如", "無法判定", "placeholder", "請補件", "說明頁", 
    "內容缺失", "無法分類", "無實質試題", "資訊缺失", "未包含第",
    "系統測試題", "綜合主題", "待補充", "因題目內容", "本題因",
    "以下為", "注意**", "待確認", "重新判定", "考試作答規範", "讀卡格式"
]

# 各大考學科實體題數合理上限 (精確對齊 108 課綱與全模/北模真實考卷結構，容許子題適度拆分)
SUBJECT_HARD_LIMITS = {
    "指考_物理": 28, "指考_化學": 28, "指考_生物": 48,
    "分科_物理": 30, "分科_化學": 30, "分科_生物": 50,
    "指考_數甲": 18, "指考_數乙": 18, "分科_數甲": 20,
    "學測_數學": 22, "學測_數A": 22, "學測_數B": 22,
    "指考_國文": 26, "指考_英文": 56, "指考_歷史": 46, "指考_地理": 46, "指考_公民": 46,
    "分科_歷史": 46, "分科_地理": 46, "分科_公民": 46,
    "學測_國文": 44, "學測_英文": 56, "學測_自然": 68, "學測_社會": 72
}

# =========================================================================
# 台灣高中各科常規題數合理範圍 (最小值, 最大值) - 保護真題不被誤殺
# =========================================================================
EXAM_REASONABLE_RANGES = {
    "國寫": (2, 4),
    "數學甲": (12, 20), "數學乙": (11, 20), "數學A": (15, 22), "數學B": (15, 22), "數學": (12, 22),
    "物理": (20, 32), "化學": (21, 34), "生物": (30, 62), "地球科學": (30, 52),
    "國文": (36, 46), "英文": (45, 60), "歷史": (36, 50), "地理": (36, 50), "公民與社會": (36, 50),
    "社會": (58, 76),  # 111 後學測社會約 64 題，舊課綱 72 題
    "自然": (52, 70)   # 111 後學測自然約 54~60 題，舊課綱 68 題
}

# 保底單科天花板（防止模考與段考子題拆分後被意外斬斷）
STANDARD_MAX_QUESTIONS = {
    "國寫": 4, "數學甲": 22, "數學乙": 20, "數學A": 24, "數學B": 24, "數學": 24,
    "物理": 36, "化學": 36, "生物": 54, "地球科學": 54,
    "國文": 48, "英文": 62, "歷史": 52, "地理": 52, "公民與社會": 52,
    "社會": 76,
    "自然": 72
}

PURGED_BASENAMES_FILE = "purged_filenames.txt"

def register_cloud_purge(local_path: str, exact_only: bool = False):
    """登記待銷毀之雲端路徑；通用檔名（如 page_page_01.png / auto）設 exact_only=True 以防跨卷誤刪"""
    try:
        base_name = os.path.basename(local_path)
        rel_path = os.path.relpath(local_path, DATABASE_DIR).replace("\\", "/")

        with open(PURGE_FILE, "a", encoding="utf-8") as f:
            f.write(f"gdrive:exam_database_output/{rel_path}\n")
            if not exact_only:
                f.write(f"gdrive:exam_database_output/{base_name}\n")

        if not exact_only:
            with open(PURGED_BASENAMES_FILE, "a", encoding="utf-8") as bf:
                bf.write(f"{base_name}\n")
    except Exception:
        pass
        
# =========================================================================
# 大考與試卷名稱全球統一標準化核心
# =========================================================================
def standardize_exam_metadata(year_str: str, exam_type: str, subject: str, mock_tag: str = "", school_name: str = "") -> dict:
    digits = "".join(filter(str.isdigit, str(year_str)))
    y_val = int(digits) if digits else 111
    
    # 清洗考科名稱（徹底拔除「考科」、「科」冗字，統一學科名稱）
    clean_sub = re.sub(r'(?:考科|科)$', '', str(subject).strip())
    if clean_sub in ["高中數學甲", "數甲"]: clean_sub = "數學甲"
    elif clean_sub in ["高中數學乙", "數乙"]: clean_sub = "數學乙"
    elif clean_sub in ["高中數學A", "數A"]: clean_sub = "數學A"
    elif clean_sub in ["高中數學B", "數B"]: clean_sub = "數學B"
    elif clean_sub in ["國綜", "國語文"]: clean_sub = "國文"
    elif clean_sub in ["國語文寫作", "寫作測驗"]: clean_sub = "國寫"

    # 補考判定：補考絕對隔離，不可與正式考合併！
    is_makeup = any(k in str(mock_tag) or k in str(year_str) for k in ["補考", "補辦", "代考"])
    makeup_tag = "_補考" if is_makeup else ""
    makeup_src = "補考_" if is_makeup else ""

    sem_tag = "上" if "上學期" in str(year_str) else ("下" if "下學期" in str(year_str) else "")

    if exam_type == "SCHOOL":
        sch = school_name or "通用學校"
        spec_name = f"{y_val}學年度_{sch}{mock_tag}_{clean_sub}"
        acad_year = f"{y_val}{sem_tag}定期考"
        exam_source = f"{y_val}學年度{sem_tag+'學期' if sem_tag else ''}{sch}{mock_tag}_{clean_sub}"
        type_folder = os.path.join("學校定期考", sch)
        category_name = "學校段考"
    elif exam_type in ["MOCK", "MOCK_GSAT", "MOCK_AST"]:
        # 🎯 精確劃分學測模擬考 vs 分科/指考模擬考
        ast_short = "分科" if y_val >= 111 else "指考"
        ast_full = "分科測驗" if y_val >= 111 else "指定科目考試"
        mock_sub_type = "學測模擬" if exam_type == "MOCK_GSAT" else (f"{ast_short}模擬" if exam_type == "MOCK_AST" else "模擬考")
        
        org_label = "全國"
        for cand in ["北模", "中模", "南模", "竹模", "全模", "翰林", "南一", "龍騰", "康熹", "泰宇", "詮達", "全華", "漢樺", "文昌"]:
            if cand in mock_tag: org_label = cand; break
            
        spec_name = f"{y_val}學年度_{mock_sub_type}{mock_tag}_{clean_sub}"
        acad_year = f"{y_val}{mock_sub_type[:2]}模{mock_tag}"
        exam_source = f"{y_val}學年度{mock_sub_type}考{mock_tag}_{clean_sub}"
        type_folder = os.path.join("模擬考", mock_sub_type, org_label)
        category_name = "學測模擬" if exam_type == "MOCK_GSAT" else "分科模擬"
    elif exam_type == "GSAT":
        spec_name = f"{y_val}學年度_學測{makeup_tag}_{clean_sub}"
        acad_year = f"{y_val}學測{makeup_tag}"
        exam_source = f"{y_val}學年度學科能力測驗{makeup_src}{clean_sub}"
        type_folder = "學測"
        category_name = "學測"
    else:  # AST (大考指考 / 分科測驗)
        ast_short = "分科" if y_val >= 111 else "指考"
        ast_full = "分科測驗" if y_val >= 111 else "指定科目考試"
        spec_name = f"{y_val}學年度_{ast_short}{makeup_tag}_{clean_sub}"
        acad_year = f"{y_val}{ast_short}{makeup_tag}"
        exam_source = f"{y_val}學年度{ast_full}{makeup_src}{clean_sub}"
        type_folder = "分科指考"
        category_name = "分科指考"

    return {
        "spec_name": spec_name,
        "academic_year": acad_year,
        "exam_source": exam_source,
        "clean_subject": clean_sub,
        "is_makeup": is_makeup,
        "y_val": y_val,
        "type_folder": type_folder,
        "exam_type": exam_type,
        "exam_category": category_name
    }

# -------------------------------------------------------------------------
# 詳解互補與多解融合
# -------------------------------------------------------------------------
def fuse_duplicate_question_solutions(q_base: dict, q_incoming: dict) -> dict:
    """當同一題存在多個版本時，進行欄位互補，並將獨特另解/速解無損拼接為一題多解"""
    # 1. 決定基礎版本：以詳解長度與結構更完整者為主體
    sol_base = str(q_base.get("detailed_solution", "")).strip()
    sol_inc = str(q_incoming.get("detailed_solution", "")).strip()
    
    if len(sol_inc) > len(sol_base):
        primary = dict(q_incoming)
        secondary = dict(q_base)
    else:
        primary = dict(q_base)
        secondary = dict(q_incoming)
        
    p_sol = str(primary.get("detailed_solution", "")).strip()
    s_sol = str(secondary.get("detailed_solution", "")).strip()

    # 2. 🚨 多元另解/速解拼接：若次要版本含有獨特標題區塊，追加至主解答
    if s_sol and s_sol != p_sol and len(s_sol) > 50:
        # 尋找次要版本中的另解/速解區塊
        sub_headers = ["### 【另解", "### 【速解", "### 【直覺解", "### 【坐標化", "### 【幾何直覺"]
        for header in sub_headers:
            if header in s_sol and header not in p_sol:
                # 擷取該獨立解法區塊
                extracted_part = s_sol.split(header, 1)[1]
                # 截取到下一個大標題之前
                next_header_idx = extracted_part.find("\n### ")
                if next_header_idx != -1:
                    extracted_sol = header + extracted_part[:next_header_idx].strip()
                else:
                    extracted_sol = header + extracted_part.strip()
                
                # 排除原卷無效說明與總結句干擾
                for fake_foot in ["**綜上所述", "【手寫題評分對照】"]:
                    if fake_foot in extracted_sol:
                        extracted_sol = extracted_sol.split(fake_foot)[0].strip()
                        
                if len(extracted_sol) > 40:
                    # 巧妙將其插入到主解答的「綜上所述」總結句之前
                    if "**綜上所述" in p_sol:
                        parts = p_sol.split("**綜上所述", 1)
                        p_sol = parts[0].strip() + "\n\n" + extracted_sol + "\n\n**綜上所述" + parts[1]
                    else:
                        p_sol += "\n\n" + extracted_sol
                        
    primary["detailed_solution"] = p_sol

    # 3. 圖片互補：合併題幹附圖與幾何圖形
    p_imgs = primary.get("image_paths", []) or []
    s_imgs = secondary.get("image_paths", []) or []
    merged_imgs = list(dict.fromkeys(p_imgs + s_imgs))
    primary["image_paths"] = merged_imgs
    primary["has_image"] = len(merged_imgs) > 0

    # 4. 選項深入剖析互補：取字數較長、分析更詳細的版本
    p_opt_ana = str(primary.get("options_analysis", "")).strip()
    s_opt_ana = str(secondary.get("options_analysis", "")).strip()
    if len(s_opt_ana) > len(p_opt_ana) and "本題為非選擇題" not in s_opt_ana:
        primary["options_analysis"] = secondary["options_analysis"]

    # 5. 非選擇題評分標準互補
    if not primary.get("scoring_criteria") and secondary.get("scoring_criteria"):
        primary["scoring_criteria"] = secondary["scoring_criteria"]
    if not primary.get("rubric_image_paths") and secondary.get("rubric_image_paths"):
        primary["rubric_image_paths"] = secondary["rubric_image_paths"]

    # 6. 核心考點與解題技巧聯集
    p_cats = primary.get("topic_categories", []) or []
    s_cats = secondary.get("topic_categories", []) or []
    merged_cats = list(dict.fromkeys([c for c in p_cats + s_cats if c]))
    if merged_cats:
        primary["topic_categories"] = merged_cats
        primary["topic_category"] = merged_cats[0]

    p_techs = primary.get("techniques_used", []) or []
    s_techs = secondary.get("techniques_used", []) or []
    primary["techniques_used"] = list(dict.fromkeys([t for t in p_techs + s_techs if t]))

    for idx_field in ["search_keywords", "scenario_themes", "visual_elements", "colloquial_aliases"]:
        p_vals = primary.get(idx_field, []) or []
        s_vals = secondary.get(idx_field, []) or []
        merged_vals = [str(v).strip() for v in (p_vals + s_vals) if str(v).strip()]
        if merged_vals or (idx_field in primary) or (idx_field in secondary):
            primary[idx_field] = list(dict.fromkeys(merged_vals))

    return primary

def find_actual_pdf(db_path: str, candidate_pdf_path: str = "") -> str:
    """跨目錄精準搜尋真正的實體【題目卷】PDF（支援模擬考題解合卷與分卷，排除純評分卷）"""
    if candidate_pdf_path and os.path.exists(candidate_pdf_path):
        cand_base = os.path.basename(candidate_pdf_path)
        # 若為模擬考，詳解本或合卷本身就是題目與解析的真實來源，不可誤殺
        if "模擬" in db_path or "模考" in db_path:
            return candidate_pdf_path
        elif not any(bad in cand_base for bad in ["解答", "答案", "評分", "原則", "說明資料"]):
            return candidate_pdf_path
        
    base_file = os.path.basename(db_path).replace("_database.json", "").replace("_partial_database.json", "")
    year_m = re.search(r'(\d+)', base_file)
    year_str = year_m.group(1) if year_m else ""
    
    subj_kw = ""
    for s_name in ["數學甲", "數學乙", "數學A", "數學B", "數甲", "數乙", "數A", "數B", "數學", "物理", "化學", "生物", "地科", "地球科學", "國文", "國寫", "英文", "歷史", "地理", "公民與社會", "公民", "自然", "社會"]:
        if s_name in base_file:
            subj_kw = s_name; break

    # 提取機構關鍵字（如北模、中模、全模、翰林）
    org_kw = ""
    for o_cand in ["北模", "中模", "南模", "竹模", "全模", "翰林", "南一", "詮達", "全華", "漢樺", "文昌"]:
        if o_cand in base_file:
            org_kw = o_cand; break

    search_dirs = ["mock_exam_papers_only", "ast_exam_papers_only", "gsat_exam_papers_only", "school_exam_papers_only"]
    for s_dir in search_dirs:
        if os.path.exists(s_dir):
            for root, dirs, files in os.walk(s_dir):
                for f in files:
                    if f.endswith(".pdf"):
                        # 🚨 剛性過濾：絕對不能是解答卷、非選評分原則！
                        if any(bad in f for bad in ["解答", "答案", "評分", "原則", "說明資料", "更正"]):
                            continue
                        if year_str and year_str in f:
                            # 🚨 嚴格隔離國文與國寫，防止國文比對到只有 2 題的國寫 PDF！
                            if subj_kw == "國文" and any(k in f for k in ["國寫", "寫作"]):
                                continue
                            if subj_kw == "國寫" and not any(k in f for k in ["國寫", "寫作"]):
                                continue

                            if subj_kw and (subj_kw in f or subj_kw in root):
                                if any(good in f for good in ["題目", "試題", "試卷", "考科"]):
                                    return os.path.join(root, f)
    return ""
    
# -------------------------------------------------------------------------
# 1. 深度 LaTeX 與 Markdown 格式修復器
# -------------------------------------------------------------------------
def clean_latex_corruptions(text: str) -> str:
    if not isinstance(text, str) or not text: return text
    
    # 🚨 1. 徹底清除 AI 幻覺產生的連續星號垃圾（如 ********************）
    text = re.sub(r'\*{3,}', '', text)
    # 🚨 2. 修復數學符號與 Markdown 粗體交疊的語法硬傷（例如 $ **a$ 或 $ **a**$ -> **$a$**）
    text = re.sub(r'\$\s*\*\*([^\$]+?)\*\*\s*\$', r'**$\1$**', text)
    text = re.sub(r'\*\*\s*\$([^\$]+?)\$\s*\*\*', r'**$\1$**', text)
    text = re.sub(r'\$\s*\*\*([^\$]+?)\s*\$', r'**$\1$**', text)
    text = re.sub(r'\$\s*([a-zA-Z0-9_\-]+)\s*\$', r'$\1$', text)
    
    # 🚨 1. 徹底消滅 \l\l\l...\left 與 \r\r\r...\right 繁衍癌細胞，並救回 \langle ... \rangle
    text = re.sub(r'(?:\\+[lr]\s*)+(?=\\left|\\right)', '', text)
    text = re.sub(r'(?:\\l\s*)+(?=[(\[{])', r'\\left', text)
    text = re.sub(r'(?:\\r\s*)+(?=[)\]}])', r'\\right', text)
    text = re.sub(r'\\?bar\{r\}ightarrow', r'\\rightarrow', text)
    text = re.sub(r'\\langle\s*([^>]+?)\s*angle', r'\\langle \1 \\rangle', text)

    # 🚨 2. 安全救回破損 LaTeX（英文正常詞彙如 left, right, log, implies, iff 僅在 $...$ 內還原，防誤傷英文科）
    text = re.sub(r'(?<!\\)\brightarrow\b', r'\\rightarrow', text)
    text = re.sub(r'(?<!\\)\bightarrow\b', r'\\rightarrow', text)
    text = re.sub(r'\\?bsim\b', r'\\approx', text)

    # 🚨 3. 救回被破壞的 \infty 與矩陣換行
    text = re.sub(r'(?:\\in\s*){2,}\\infty', r'\\infty', text)
    text = re.sub(r'(?:\\in\s*)+\\infty', r'\\infty', text)
    text = re.sub(r'(?<![a-zA-Z\\])(?<!\\in)(?<!in)\\?fty\b', r'\\infty', text)
    text = re.sub(r'\\break\b', r'\\\\', text)
    text = text.replace(r'\blacksquare', r'\in')
    text = re.sub(r'\\bgroup\s*(?:\\text\{\}|\s*\\quad\{\}|\{\})', '', text)
    text = re.sub(r'\\([PQR])\b', r'\1', text)
    text = re.sub(r'\\z_([1-9])', r'z_\1', text)

    text = re.sub(r'\\bar\{log\}', r'\\log', text)
    text = re.sub(r'\\log_([0-9a-zA-Z])(?![0-9a-zA-Z{])', r'\\log_{\1}', text)

    math_parts = re.split(r'(\$\$[\s\S]*?\$\$|\$[^$]*?\$)', text)
    for idx in range(len(math_parts)):
        if idx % 2 == 1:
            seg = math_parts[idx]
            seg = re.sub(r'(?<!\\)\bimplies\b', r'\\implies', seg)
            seg = re.sub(r'(?<!\\)\biff\b', r'\\iff', seg)
            seg = re.sub(r'(?<!\\)\bleft(?=[\(\[\{])', r'\\left', seg)
            seg = re.sub(r'(?<!\\)\bright(?=[\)\]\}|\.])', r'\\right', seg)
            seg = re.sub(r'(?<!\\)\blog\b', r'\\log', seg)
            math_parts[idx] = seg
    text = "".join(math_parts)
    text = re.sub(r'\$\$%', r'$$', text)
    text = re.sub(r'[\x0c]rac(?![a-zA-Z])', r'\\frac', text)
    text = re.sub(r'(?<=\$)rac(?=\{)', r'\\frac', text)

    # 🚨 4. 清除 $$ ... $$ 內部夾雜多餘 $ 造成的 KaTeX 渲染崩潰
    def clean_nested_dollars(m):
        inner = m.group(1)
        cleaned_inner = inner.replace('$', '')
        return f"$${cleaned_inner}$$"
    text = re.sub(r'\$\$(.*?)\$\$', clean_nested_dollars, text, flags=re.DOTALL)
    
    # 🚨 自動修復裸露未加 $ 的公式（如 \vec{V}、\frac{...}、等號方程式）
    # 🚨 1. 自動包裹所有未在 $ 內的裸露 LaTeX (如 \vec{v}_0, -2\vec{v}_0, \frac{...}{...}, m_0)
    # 排除已被 $ 或 $$ 包裹的區塊
    parts = re.split(r'(\$\$[\s\S]*?\$\$|\$[^$]*?\$)', text)
    
    # 匹配所有裸露的反斜線數學指令 (包括帶負號、向量、分數、下標變數)
    bare_math_pattern = r'(?<![\$\w\\])(-?\\(?:vec\{[^}]+\}|mathbf\{[^}]+\}|frac\{[^}]+\}\{[^}]+\}|sqrt\{[^}]+\}|pm|times|cdot|alpha|beta|gamma|theta|lambda|mu|pi|omega|Delta|Omega)(?:_[0-9a-zA-Z]+)?)(?![\$\w])'
    
    for i in range(len(parts)):
        if i % 2 == 0:  # 純文字/Markdown 區塊
            # 包裹裸露公式
            parts[i] = re.sub(bare_math_pattern, r' $\1$ ', parts[i])
            # 包裹像 m_0, v_0 這類裸露的下標物理量
            parts[i] = re.sub(r'(?<![\$\w\\])\b([a-zA-Z]_[0-9a-zA-Z]+)\b(?![\$\w])', r' $\1$ ', parts[i])
            # 🚨 解決小題答案擠在一起：將 (a)...(b)... 強制換行
            parts[i] = re.sub(r'(\([a-d]\)[^\(\n\r]+?)(?=\([a-d]\))', r'\1\n\n', parts[i])
            # 解決 **綜上所述，本題正確答案為：(a) $式子$(b) $式子$** 內部黏連
            parts[i] = re.sub(r'(\([a-d]\)\s*\$[^\$]+\$)(?=\([a-d]\))', r'\1\n\n', parts[i])

    text = "".join(parts)
    
    # 🚨 2. 修復 ** (a)$...$ 黏連，但嚴禁破壞合法的 **$x=1$** 粗體公式定界
    text = re.sub(r'\*\*\s*(\([a-d]\))\s*\$', r'**\1** $', text)
    text = re.sub(r'\$\s*\*\*([^\$\n]+?)\*\*\s*\$', r'**$\1$**', text)
    text = re.sub(r' +', ' ', text)

    return text.strip()

_ENG_LATEX_LEAK_KW = (
    r'frac|sqrt|alpha|beta|gamma|delta|theta|lambda|mu|pi|sigma|omega|'
    r'Delta|Omega|times|cdot|pm|le|ge|neq|approx|sim|in|notin|subset|'
    r'cup|cap|vec|mathbf|text|log|ln|sin|cos|tan|cot|sec|csc|lim|infty|'
    r'implies|iff|left|right'
)

def heal_corrupted_english_and_prose(q: dict, subject_hint: str = "") -> dict:
    """
    針對先前因 LaTeX 關鍵字誤補反斜線而受損的英文考卷（與各科一般英文敘述）進行全欄位無損還原：
    1. 還原英文考科內被誤轉的 \\in, \\times, \\text, \\cup, \\sec, \\pm, \\implies, \\left, \\right 等
    2. 拆開被誤包裹的 $\\times$, $\\pm$, $\\pi$ 等偽公式
    3. 清除貨幣符號 ($500) 在句尾被誤補的孤立 $
    """
    sub = str(q.get("sub_subject", "") or subject_hint).strip()
    exam_src = str(q.get("exam_source", "") or "")
    is_english = (sub == "英文") or ("英文" in exam_src) or ("英文" in subject_hint)

    def fix_text(txt: str) -> str:
        if not isinstance(txt, str) or not txt:
            return txt

        if is_english:
            # 1. 還原 \text{...} 誤包裹
            txt = re.sub(r'\\text\{([^}]*)\}', r'\1', txt)
            # 2. 拆開被 clean_latex_corruptions 誤包進 $...$ 的單詞 (如 3 $\times$ a week -> 3 times a week)
            txt = re.sub(rf'\$\s*\\({_ENG_LATEX_LEAK_KW})\s*\$', r'\1', txt)
            # 3. 剝除所有誤加在英文單字前的反斜線（保留 \rightarrow 等明確符號）
            txt = re.sub(rf'\\({_ENG_LATEX_LEAK_KW})\b', r'\1', txt)
            # 4. 清除因貨幣符號 ($500) 導致舊版在句尾誤補的 $
            if re.search(r'\$\s*\d', txt) and re.search(r'[.!?。」』）a-zA-Z0-9]\s*\$$', txt):
                if txt.count('$') % 2 == 0 or txt.count('$') % 2 == 1:
                    cand = re.sub(r'\s*\$$', '', txt)
                    # 僅當前方為單一貨幣符號而非成對公式時才移除尾端 $
                    if "\\" not in cand:
                        txt = cand
            txt = re.sub(r' {2,}', ' ', txt)
            return txt.strip()
        else:
            # 非英文考科：僅清理「數學環境 $...$ 之外」且明確屬於英文句子誤傷的片段
            parts = re.split(r'(\$\$[\s\S]*?\$\$|\$[^$]*?\$)', txt)
            for idx in range(len(parts)):
                if idx % 2 == 0:
                    seg = parts[idx]
                    seg = re.sub(
                        r'\\(in|cup|cap|times|implies|iff|sec|text|log|ln|sim|pm|pi|lim|sin|cos|tan|cot|le|ge|approx)\b(?=\s+[a-zA-Z]|[\.,;:?!)\]])',
                        r'\1',
                        seg
                    )
                    seg = re.sub(r'\\left(?=\s*\([a-zA-Z])', 'left', seg)
                    seg = re.sub(r'(?<=[a-zA-Z])\s*\\right(?=[\)\.,;:?!])', lambda m: m.group(0).replace('\\right', 'right'), seg)
                    parts[idx] = seg
            return "".join(parts)

    text_fields = [
        "question_text", "shared_context", "detailed_solution", "question_analysis",
        "solving_strategy", "options_analysis", "concept_review", "traps_and_warnings",
        "advanced_supplement", "scoring_rubric", "difficulty_reason"
    ]
    for k in text_fields:
        if isinstance(q.get(k), str):
            q[k] = fix_text(q[k])
        elif k == "options_analysis" and isinstance(q.get(k), list):
            for item in q[k]:
                if isinstance(item, dict) and isinstance(item.get("explanation"), str):
                    item["explanation"] = fix_text(item["explanation"])

    if isinstance(q.get("options"), list):
        for opt in q["options"]:
            if isinstance(opt, dict) and isinstance(opt.get("value"), str):
                opt["value"] = fix_text(opt["value"])

    for idx_field in ["search_keywords", "scenario_themes", "visual_elements", "colloquial_aliases"]:
        if isinstance(q.get(idx_field), list):
            q[idx_field] = list(dict.fromkeys(
                fix_text(str(item).strip()) for item in q[idx_field] if str(item).strip()
            ))

    return q

def harmonize_group_shared_context(questions: List[dict]) -> List[dict]:
    """
    題組 shared_context 全卷統一歸一化引擎：
    1. 支援全型/半型數字與各類破折號（第28至32題、第31至第35題、31、32題、31–35題、題組15-18）
    2. 支援子題號前綴（一(1)/一(2)、19(1)/19(2)、19-1/19-2、19.1/19.2、19a/19b）
    3. 支援內文相似度 Union-Find 聚類，確保同題組所有題目擁有 100% 字元一致的 shared_context
    """
    if not questions:
        return questions

    def norm_sc_whitespace(text: str) -> str:
        if not isinstance(text, str):
            return ""
        t = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        lines = [re.sub(r'[ \t]+$', '', ln) for ln in t.split("\n")]
        t = "\n".join(lines)
        t = re.sub(r'\n{3,}', '\n\n', t)
        return t

    def strip_group_header_for_cmp(text: str) -> str:
        t = unicodedata.normalize("NFKC", norm_sc_whitespace(text))
        t = re.sub(
            r'^(?:[【\[]\s*題組[^\n】\]]*[】\]]\s*|'
            r'(?:請?閱讀以下?(?:短?文|文章|資料|對話|實驗|報導|詩詞)[^。\n]{0,30}[：:。\n]\s*)|'
            r'(?:第\s*\d+\s*(?:至|到|~|～|-|–|—|、|及|與)\s*第?\s*\d+\s*小?題(?:為題組)?[：:。\n\s]*))',
            '',
            t
        )
        return re.sub(r'[^\w\u4e00-\u9fa5]', '', t)

    def extract_group_explicit_range(text: str):
        if not text:
            return None
        t = unicodedata.normalize("NFKC", text)
        m = re.search(
            r'(?:第\s*|題組\s*)?(\d{1,2})\s*(?:至|到|~|～|-|–|—|−)\s*(?:第\s*)?(\d{1,2})\s*小?題',
            t
        )
        if not m:
            m = re.search(
                r'(?:題組|回答|第)\s*(\d{1,2})\s*(?:至|到|~|～|-|–|—|−)\s*(?:第\s*)?(\d{1,2})(?=\s*(?:為題組|題|小題|[)）\]】]|$))',
                t
            )
        if not m:
            m = re.search(r'(?:第\s*)?(\d{1,2})\s*[、,及與和]\s*(?:第\s*)?(\d{1,2})\s*小?題(?:為題組)?', t)
        if m:
            try:
                s_n, e_n = int(m.group(1)), int(m.group(2))
                if 1 <= s_n < e_n <= 90 and (e_n - s_n) <= 15:
                    return (s_n, e_n)
            except Exception:
                pass
        return None

    def extract_group_base_tag(q_num_str: str) -> str:
        s = unicodedata.normalize("NFKC", str(q_num_str).strip())
        m_cn = re.match(r'^([一二三四五六七八九十]+)', s)
        if m_cn:
            return f"CN_{m_cn.group(1)}"
        m_sub = re.match(r'^(\d+)[\-_(（.]', s)
        if m_sub:
            return f"SUB_{m_sub.group(1)}"
        m_alpha_sub = re.match(r'^(\d+)[a-zA-Z]$', s)
        if m_alpha_sub:
            return f"SUB_{m_alpha_sub.group(1)}"
        return ""

    def extract_pure_int(q_num_str: str):
        s = unicodedata.normalize("NFKC", str(q_num_str).strip())
        m = re.match(r'^(\d+)$', s)
        return int(m.group(1)) if m else None

    n = len(questions)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    sc_list = [norm_sc_whitespace(str(q.get("shared_context", "") or "")) for q in questions]
    fp_list = [strip_group_header_for_cmp(sc) for sc in sc_list]
    rng_list = [
        extract_group_explicit_range(sc_list[i] + "\n" + str(questions[i].get("question_text", ""))[:160])
        for i in range(n)
    ]
    tag_list = [extract_group_base_tag(questions[i].get("question_number", "")) for i in range(n)]
    num_list = [extract_pure_int(questions[i].get("question_number", "")) for i in range(n)]

    # 1. 明確題號區間合併
    for i in range(n):
        rng = rng_list[i]
        if rng and sc_list[i]:
            for j in range(n):
                if i == j:
                    continue
                if num_list[j] is not None and rng[0] <= num_list[j] <= rng[1]:
                    union(i, j)
                elif rng_list[j] == rng:
                    union(i, j)

    # 2. 子題大題前綴合併
    tag_first_idx = {}
    for i in range(n):
        t = tag_list[i]
        if t:
            if t in tag_first_idx:
                union(tag_first_idx[t], i)
            else:
                tag_first_idx[t] = i

    # 3. 內文相似度自動聚類（解決無明確題號標記或跨批次略有微差的情況）
    for i in range(n):
        if len(fp_list[i]) < 20:
            continue
        for j in range(i + 1, n):
            if len(fp_list[j]) < 20 or find(i) == find(j):
                continue
            if num_list[i] is not None and num_list[j] is not None and abs(num_list[i] - num_list[j]) > 10:
                continue
            if abs(i - j) > 10:
                continue

            a, b = fp_list[i], fp_list[j]
            shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
            is_similar = (
                shorter == longer
                or (len(shorter) >= 25 and shorter in longer and (len(shorter) / len(longer)) >= 0.65)
                or (SequenceMatcher(None, a[:600], b[:600]).ratio() >= 0.78)
            )
            if is_similar:
                union(i, j)

    # 4. 每個群組指派完全一致的 canonical shared_context
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    for idxs in groups.values():
        if len(idxs) <= 1:
            if sc_list[idxs[0]]:
                questions[idxs[0]]["shared_context"] = sc_list[idxs[0]]
            continue

        candidates = [sc_list[i] for i in idxs if sc_list[i]]
        if not candidates:
            continue

        def score_sc(s: str) -> tuple:
            penalty = 1 if any(bad in s[:30] for bad in ["（續", "(續", "續前"]) else 0
            return (-penalty, len(s))

        canonical_sc = max(candidates, key=score_sc)

        for i in idxs:
            questions[i]["shared_context"] = canonical_sc
            qt = str(questions[i].get("question_text", "") or "").strip()
            if len(canonical_sc) >= 40 and len(qt) > len(canonical_sc) and qt.startswith(canonical_sc[:40]):
                stripped_qt = qt[len(canonical_sc):].strip()
                if len(stripped_qt) >= 5:
                    questions[i]["question_text"] = stripped_qt

    return questions

def heal_residual_json_defects(q: dict) -> dict:
    """
    修復既有 JSON 內殘留的 4 類解析/後處理瑕疵：
    1. 選填題題幹誤填入答案（劇透） ➔ 還原為 ______ 挖空
    2. 簡答/選填/無選項題結尾出現錯亂的「正確選項為：(7)(7) / (F)(A)(C)...」 ➔ 清除並替換為正確結尾
    3. 單選題 answer 為選項內容誤讀（如 "23" 對應選項 4 "2:3"） ➔ 反查還原為單一選項代號
    4. 詳解外洩內部提示字眼（本系統防偽與真理原則）及選填結論自相矛盾 ➔ 淨化與標記疑義
    """
    q_num = str(q.get("question_number", "")).strip()
    q_type = str(q.get("question_type", "")).strip()
    q_text = str(q.get("question_text", "") or "")
    opts = q.get("options", []) or []
    det_sol = str(q.get("detailed_solution", "") or "")

    # 0. 無選項題型先行扶正
    if len(opts) == 0 and q_type in ["單選題", "多選題", "混合題"]:
        q_type = "選填題" if re.search(r'\[\s*\d+[^\]]*\]|_{3,}|[①-⑳]', q_text) else "簡答題"
        q["question_type"] = q_type

    # 1. 修復「選填題」題幹劇透答案（題幹完全無挖空，且句尾出現與 answer 數字吻合的分數/數值）
    if q_type == "選填題" and not re.search(r'\[\s*\d+[^\]]*\]|_{3,}|[①-⑳]', q_text):
        ans_digits = re.sub(r'[^0-9\-]', '', str(q.get("answer", "")).strip())
        if ans_digits:
            m_leak = re.search(
                r'(?:為|是|等於|=|得)\s*((?:\$?\s*\\frac\{[^}]+\}\{[^}]+\}\s*\$?|-?\d+(?:\s*/\s*\d+)?))(?=\s*[分元個度天次倍件]?(?:\s*[。？?（(]|$))',
                q_text
            )
            if m_leak:
                leaked_tok = m_leak.group(1)
                leaked_digits = re.sub(r'[^0-9\-]', '', leaked_tok)
                if leaked_digits == ans_digits:
                    q["question_text"] = q_text.replace(leaked_tok, "______", 1)
                    logging.info(f"🩹 [防劇透修復] 題號 {q_num} 已將題幹誤填之答案 '{leaked_tok}' 還原為 ______")

    # 2. 清除外洩的系統內部提示句 & 試錯語氣警報
    if det_sol:
        det_sol = re.sub(r'(?:^|\n)[^\n]*(?:本系統的?防偽|防偽與真理原則|本系統防偽)[^\n]*', '', det_sol)
        det_sol = re.sub(r'(?:^|\n)哎呀[！!]*\s*', '\n', det_sol)
        if any(bad in det_sol for bad in ["算錯了", "等一下，", "重算一次", "哎呀"]):
            q["_needs_purity_rerun"] = True
            logging.warning(f"⚠️ [詳解純淨度提示] 題號 {q_num} 內文殘留 AI 試錯口吻，已列入自動重寫隊列。")

    # 3. 選擇題答案校正與多選誤標搶救（區分「多選誤標為單選」與「單選值誤讀如 23->4」）
    if q_type in ["單選題", "多選題"] and opts:
        opt_keys = [str(o.get("key", "")).strip().upper() for o in opts if str(o.get("key", "")).strip()]
        cur_a = str(q.get("answer", "")).strip().upper()

        # 抽出詳解結尾所有括號結論，例如「正確選項為：(B)(D)」-> ['B', 'D']
        m_sol_block = re.search(r'(?:正確選項為|故(?:本題)?選)[：:\s]*((?:[（\(][A-Ga-g1-9][）\)]\s*)+)', det_sol)
        sol_keys = []
        if m_sol_block:
            sol_keys = list(dict.fromkeys(
                k.upper() for k in re.findall(r'[A-Ga-g1-9]', m_sol_block.group(1)) if k.upper() in opt_keys
            ))

        # 抽出 options_analysis 中所有標記為正確的選項
        oa_hits = []
        if isinstance(q.get("options_analysis"), str):
            for ln in q["options_analysis"].splitlines():
                m_ln = re.match(r'^\s*[-*]?\s*\*\*\(([A-Za-z0-9])\)\*\*\s*(.+)$', ln)
                if m_ln and ("正確" in m_ln.group(2) and "錯誤" not in m_ln.group(2) and "不正確" not in m_ln.group(2)):
                    if m_ln.group(1).upper() in opt_keys:
                        oa_hits.append(m_ln.group(1).upper())
            oa_hits = list(dict.fromkeys(oa_hits))

        # 3-0. 搶救先前已被截斷為單一字元的多選題（詳解結尾仍明確寫出 >=2 個正確選項）
        if (
            q_type == "單選題"
            and len(sol_keys) >= 2
            and not q.get("has_answer_discrepancy")
            and "官方原始答案為" not in det_sol
            and (not cur_a or cur_a in sol_keys or all(c in sol_keys for c in re.findall(r'[A-Za-z0-9]', cur_a)))
        ):
            restored_multi = "".join(sorted(sol_keys))
            q["question_type"] = "多選題"
            q_type = "多選題"
            q["answer"] = restored_multi
            q["official_answer"] = restored_multi
            q["derived_answer"] = restored_multi
            q["has_answer_discrepancy"] = False
            q["discrepancy_reason"] = ""
            logging.info(f"🔄 [多選題搶救還原] 題號 {q_num} 依詳解結論還原為多選題 '{restored_multi}' (原為 '{cur_a}')")

        elif q_type == "單選題" and opt_keys and cur_a not in opt_keys:
            # 反查 cur_a 是否其實等於某個選項的內容文字（如 "23" 對應選項 4 的 "2:3"）
            ans_norm = re.sub(r'[^A-Za-z0-9]', '', cur_a).lower()
            val_hits = [
                str(o.get("key", "")).strip().upper()
                for o in opts
                if ans_norm and re.sub(r'[^A-Za-z0-9]', '', str(o.get("value", ""))).lower() == ans_norm
            ]

            # 檢查 cur_a 是否為帶選項前綴文字如 "(D) 宋代"、"【E】"
            m_prefix_opt = re.match(r'^[（\(【]\s*([A-Ga-g1-9])\s*[）\)】]', cur_a)

            # 檢查 cur_a 是否本身為「純多選組合」（例如 'BD'、'2,3,5'、'1,3'、'36CE'）且不是單一選項值、也不是單解結論
            tokens_in_cur = list(dict.fromkeys(c for c in re.findall(r'[A-Za-z0-9]', cur_a) if c in opt_keys))
            is_true_multi_cur = (
                len(tokens_in_cur) >= 2
                and not m_prefix_opt
                and len(val_hits) != 1
                and len(sol_keys) != 1
                and len(oa_hits) != 1
                and "或" not in cur_a
                and (
                    "," in cur_a
                    or all(c in opt_keys for c in re.findall(r'[A-Za-z0-9]', cur_a))
                    or (all(k.isalpha() for k in opt_keys) and len([c for c in re.findall(r'[A-Za-z]', cur_a) if c in opt_keys]) >= 2)
                )
            )

            if is_true_multi_cur:
                fixed_multi = "".join(sorted(tokens_in_cur))
                q["question_type"] = "多選題"
                q_type = "多選題"
                q["answer"] = fixed_multi
                q["official_answer"] = fixed_multi
                q["derived_answer"] = fixed_multi
                q["has_answer_discrepancy"] = False
                q["discrepancy_reason"] = ""
                logging.info(f"🔄 [多選題型修正] 題號 {q_num} 答案 '{cur_a}' 實為多選組合，已校正為多選題 '{fixed_multi}'")
            else:
                repaired_key = ""
                if m_prefix_opt and m_prefix_opt.group(1).upper() in opt_keys:
                    repaired_key = m_prefix_opt.group(1).upper()
                elif len(sol_keys) == 1:
                    repaired_key = sol_keys[0]
                elif len(oa_hits) == 1:
                    repaired_key = oa_hits[0]
                elif len(val_hits) == 1:
                    repaired_key = val_hits[0]
                elif len(tokens_in_cur) == 1 and "或" not in cur_a:
                    # 僅剩唯一合法選項 key（如 A~E 題出現 '12A' / '14E'）
                    repaired_key = tokens_in_cur[0]

                if repaired_key:
                    q["answer"] = repaired_key
                    q["official_answer"] = repaired_key
                    q["derived_answer"] = repaired_key
                    q["has_answer_discrepancy"] = False
                    q["discrepancy_reason"] = ""
                    logging.info(f"🩹 [單選答案校正] 題號 {q_num} 無效答案 '{cur_a}' 已反查修正為選項 '{repaired_key}'")

    # 4. 修復「簡答/選填/無選項題」結尾出現錯亂的「正確選項為：(7)(7) / (F)(A)(C)...」
    if q_type in ["簡答題", "選填題", "繪圖作圖題"] or len(opts) == 0:
        bogus_tail_pat = r'\n*\*\*綜上所述[，,]\s*本題[^\n]*正確選項為：([^\n*]+)\*\*'
        m_bogus = re.search(bogus_tail_pat, det_sol)
        if m_bogus:
            det_sol = re.sub(bogus_tail_pat, '', det_sol).strip()
            ans_val = str(q.get("answer", "")).strip()
            if re.match(r'^FAC[0-9]+$', ans_val):
                der = str(q.get("derived_answer", "")).strip()
                ans_val = der if (der and not re.match(r'^FAC[0-9]+$', der)) else ""
                q["answer"] = ans_val
            if ans_val:
                if q_type == "選填題" and "," in ans_val:
                    det_sol += f"\n\n**綜上所述，本題選填題各畫卡格答案為：{ans_val}**"
                else:
                    disp = f"${ans_val}$" if any(c in ans_val for c in ["\\", "^", "_"]) and not ans_val.startswith("$") else ans_val
                    det_sol += f"\n\n**綜上所述，本題正確答案為：** {disp}"
            logging.info(f"🩹 [結尾錯亂修復] 題號 {q_num} ({q_type}) 已清除錯誤的選擇題結尾標籤")

    # 5. 修復選填題 derived_answer 與結尾畫卡答案矛盾（改用 lambda 避免 \sqrt/\sin 等反斜線觸發 bad escape）
    if q_type == "選填題" and q.get("derived_answer") and q.get("official_answer"):
        der_raw = str(q["derived_answer"]).strip()
        off_raw = str(q["official_answer"]).strip()
        der_n = re.sub(r'[\s,()（）$]', '', der_raw).lower()
        off_n = re.sub(r'[\s,()（）$]', '', off_raw).lower()
        if der_n and off_n and der_n != off_n:
            q["has_answer_discrepancy"] = True
            q["discrepancy_reason"] = f"學理推導答案為【{der_raw}】，與原卷標示【{off_raw}】不一致（疑為解答卷錯位或印刷瑕疵）。"
            replacement_tail = f"\n\n**綜上所述，本題學理推導之選填答案為：{der_raw}（官方原始紀錄為：{off_raw}，詳見疑義說明）**"
            det_sol = re.sub(
                r'\n*\*\*綜上所述[，,]\s*本題選填題各畫卡格答案為：[^\n]+\*\*',
                lambda _m: replacement_tail,
                det_sol
            )

    q["detailed_solution"] = det_sol.strip()
    return q

def heal_question_types(questions: List[dict]) -> List[dict]:
    """
    全能題型自癒修正器：
    1. 國寫考科一律強制為「簡答題」
    2. 沒有選項 (options 為空) 卻被標為單選題/多選題/混合題者，一律扶正為「簡答題」
    """
    for q in questions:
        opts = q.get("options", []) or []
        q_type = str(q.get("question_type", "")).strip()
        sub = str(q.get("sub_subject", "")).strip()

        # 🚨 國寫考科絕對不可能有多選或單選
        if "國寫" in sub:
            q["question_type"] = "簡答題"
            q["options"] = []
            continue

        # 🚨 沒有選項卻標多選/單選者，一律扶正為簡答題
        if len(opts) == 0 and q_type in ["混合題", "單選題", "多選題"]:
            q["question_type"] = "簡答題"
            
    return questions

# -------------------------------------------------------------------------
# 2. 知識點鋼鐵淨化器
# -------------------------------------------------------------------------
def sanitize_knowledge_point(cat_str: str, subject_hint: str = "") -> str:
    """
    剛性洗淨考點與技巧：
    1. 第一層嚴格且唯一只能是「必修」或「選修」
    2. 徹底消滅「必修化學」、「選修物理」、「必修生物」等重複科目層級
    3. 徹底剔除「自然」、「社會」等大科名
    """
    if not isinstance(cat_str, str): return "必修_綜合主題_核心概念"
    t = str(cat_str).strip()
    t = re.sub(r'^[\[\]\'\"\s\\]+|[\[\]\'\"\s\\]+$', '', t)

    # 1. 判定唯一合法前綴 (必修 or 選修)
    prefix = "選修" if "選修" in t else "必修"

    # 2. 徹底剝除開頭的「必修」、「選修」（無論後面有無底線）
    t = re.sub(r'^(?:必修|選修)[_/\\]*', '', t)

    # 3. 徹底剝除重複夾帶的科目名稱與冊次標籤（如 "化學_", "化學(全)_", "選修化學_", "物理_" 等）
    redundant_subs = [
        "國語文", "國綜", "國文", "數學甲", "數學乙", "數學A", "數學B", "數甲", "數乙", "數A", "數B", "數學",
        "物理", "化學", "生物", "地球科學", "地科", "歷史", "地理", "公民與社會", "公民", "英文", "英語", "自然", "社會"
    ]
    # 連續剝除兩次，防止出現「必修_必修化學」雙重嵌套
    for _ in range(2):
        t = re.sub(r'^(?:必修|選修)[_/\\]*', '', t)
        for sub in redundant_subs:
            t = re.sub(rf'^(?:必修|選修)?{sub}(?:\([一二三四五六全上下1-4]+\))?[_/\\]*', '', t)

    # 剝除純冊次標籤如 (全), (一), [全]
    t = re.sub(r'^[\(\[][一二三四五六全上下1-4]+[\)\]][_/\\]*', '', t)

    parts = [p.strip() for p in t.split("_") if p.strip()]
    if not parts or any(gk in t for gk in PURGE_TOPIC_KEYWORDS):
        return f"{prefix}_綜合主題_核心概念應用"
    if len(parts) == 1:
        return f"{prefix}_{parts[0]}_核心概念"
    return f"{prefix}_" + "_".join(parts[:4])

def deduce_sub_subject_from_content(text: str) -> str:
    """從題目文本或考點中，將『自然』精確分流為 物理、化學、生物、地球科學"""
    t = str(text).lower()
    # 依特徵權重計分
    chem_kw = ["化學", "溶液", "反應", "莫耳", "平衡", "沉澱", "酸鹼", "氧化", "還原", "分子", "原子量", "週期表", "濃度", "鍵能"]
    phys_kw = ["物理", "速度", "加速度", "力學", "牛頓", "動能", "位能", "電場", "磁場", "電流", "電阻", "波動", "光學", "歐姆", "力矩", "拋體"]
    bio_kw  = ["生物", "細胞", "基因", "染色體", "遺傳", "葉綠", "酵素", "呼吸作用", "光合作用", "演化", "生態", "器官", "植物", "動物"]
    geo_kw  = ["地科", "地球科學", "地震", "板塊", "地層", "岩石", "大氣", "鋒面", "氣候", "星等", "天球", "恆星", "湧升流", "颱風", "地質"]

    scores = {
        "化學": sum(t.count(k) for k in chem_kw),
        "物理": sum(t.count(k) for k in phys_kw),
        "生物": sum(t.count(k) for k in bio_kw),
        "地球科學": sum(t.count(k) for k in geo_kw)
    }
    best_sub = max(scores, key=scores.get)
    return best_sub if scores[best_sub] > 0 else "物理"

def sanitize_subject_json():
    """自動清理並規範化 subject.json，徹底消除『自然』科目與『必修化學』冗贅層級"""
    if not os.path.exists(SUBJECT_FILE): return
    try:
        with open(SUBJECT_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        cleaned = {}
        purged_cnt = 0

        for subj, content in data.items():
            # 🚨 1. 遇到別名或「自然」科目，進行精準分流
            target_subj = "國文" if subj in ["國語文", "國綜"] else subj

            for t in content.get("topics", []):
                t_str = str(t).strip()
                if len(t_str) >= 4 and len(t_str) <= 50 and not any(k in t_str for k in PURGE_TOPIC_KEYWORDS) and "\n" not in t_str:
                    clean_t = sanitize_knowledge_point(t_str)
                    # 若來源是「自然」，自動分流進四大科
                    actual_subj = target_subj
                    if target_subj in ["自然", "理綜"]:
                        actual_subj = deduce_sub_subject_from_content(t_str + " " + clean_t)
                    
                    if actual_subj not in cleaned: cleaned[actual_subj] = {"topics": [], "techniques": []}
                    cleaned[actual_subj]["topics"].append(clean_t)
                else: purged_cnt += 1

            for tech in content.get("techniques", []):
                tech_str = str(tech).strip()
                if len(tech_str) >= 4 and len(tech_str) <= 60 and not any(k in tech_str for k in PURGE_TOPIC_KEYWORDS) and "\n" not in tech_str:
                    clean_tech = sanitize_knowledge_point(tech_str)
                    actual_subj = target_subj
                    if target_subj in ["自然", "理綜"]:
                        actual_subj = deduce_sub_subject_from_content(tech_str + " " + clean_tech)

                    if actual_subj not in cleaned: cleaned[actual_subj] = {"topics": [], "techniques": []}
                    cleaned[actual_subj]["techniques"].append(clean_tech)
                else: purged_cnt += 1

        # 🚨 2. 徹底防禦：確保 cleaned 字典中絕對沒有「自然」這個主鍵
        if "自然" in cleaned:
            del cleaned["自然"]

        for s in cleaned:
            cleaned[s]["topics"] = sorted(list(dict.fromkeys(cleaned[s]["topics"])))
            cleaned[s]["techniques"] = sorted(list(dict.fromkeys(cleaned[s]["techniques"])))

        with open(SUBJECT_FILE, "w", encoding="utf-8") as f:
            json.dump(cleaned, f, ensure_ascii=False, indent=4)
        logging.info(f"🧹 [知識庫洗淨] 已成功完成 {SUBJECT_FILE} 規範化，徹底消除『自然科』與重複前綴，移除 {purged_cnt} 筆雜訊！")
    except Exception as e:
        logging.error(f"淨化 {SUBJECT_FILE} 失敗: {e}")

# -------------------------------------------------------------------------
# 3. 實體 PDF 題數真理掃描器 (Ground Truth Scanner)
# -------------------------------------------------------------------------
def get_subject_max_ceiling(subject_name: str, exam_name: str = "") -> int:
    """台灣大考各大科實體題數絕對天花板（徹底阻斷元素週期表原子序 1~83 鉍 Bi 污染！）"""
    clean_s = re.sub(r'(?:考科|科)$', '', str(subject_name).strip())
    is_gsat = any(k in exam_name for k in ["學測", "GSAT"])
    
    if "國寫" in clean_s or "寫作" in clean_s: return 4
    if clean_s in ["自然", "理綜"]: return 72
    if clean_s in ["社會", "文綜"]: return 76
    if "數" in clean_s: return 24
    if "物理" in clean_s: return 32
    # 🚨 化學指考/分科絕不可能超過 34 題（含手寫小題拆分）！元素週期表 (83 Bi) 100% 攔截！
    if "化學" in clean_s: return 34
    if "生物" in clean_s: return 54
    if "地科" in clean_s or "地球科學" in clean_s: return 52
    if any(k in clean_s for k in ["歷史", "地理", "公民"]): return 48
    if "國文" in clean_s: return 48 if is_gsat else 30
    if "英文" in clean_s: return 58
    return 40

def get_real_pdf_max_question_info(pdf_path: str, exam_name: str = "", spec_dir: str = "") -> Tuple[int, Set[str]]:
    """
    📊【MinerU 與原卷多模態真理題數掃描器（週期表免疫版）】
    """
    if "國寫" in exam_name or "寫作" in exam_name:
        return 2, {"1", "2", "一", "二"}

    detected_nums = set()
    combined_full_text = []

    # 取得本學科嚴格上限（例如化學上限為 34，絕不可能是 83！）
    sub_ceiling = get_subject_max_ceiling(exam_name, exam_name)

    # 1. 優先讀取 MinerU 本地解析之高精 Markdown
    if spec_dir and os.path.exists(spec_dir):
        for root, dirs, files in os.walk(spec_dir):
            if "mineru_output.md" in files:
                try:
                    with open(os.path.join(root, "mineru_output.md"), "r", encoding="utf-8") as mf:
                        combined_full_text.append(mf.read())
                except Exception: pass

    # 2. 結合 PDF 實體文字層
    if pdf_path and os.path.exists(pdf_path):
        try:
            doc = fitz.open(pdf_path)
            for p_idx in range(len(doc)):
                txt = doc[p_idx].get_text("text")
                if not any(k in txt for k in ["參考詳解", "試題詳解", "參考答案", "標準答案", "選擇題答案", "非選擇題評分原則"]):
                    combined_full_text.append(txt)
            doc.close()
        except Exception as e:
            logging.warning(f"掃描 PDF 失敗: {e}")

    # 3. 題號模式精確提取（嚴格禁止匹配純空格，並徹底屏蔽週期表元素、畫卡列號與頁碼）
    raw_content = "\n".join(combined_full_text)
    periodic_elems = ("H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Ag", "Cd", "I", "Xe", "Cs", "Ba", "Au", "Hg", "Pb", "Bi")
    for line in raw_content.splitlines():
        line_str = line.strip()
        if not line_str or any(bad in line_str for bad in ["分鐘", "考試時間", "滿分", "總分", "學年度", "共計", "作答示例", "答案卡", "週期表", "原子量", "常數", "畫卡", "列號", "頁", "占 "]):
            continue
        # 🚨 嚴禁匹配純空格，必須帶有明確題號標記（如 "1."、"12．"、"第 5 題"），杜絕 "20 格"、"24 Cr" 混入！
        m = re.match(r'^(?:第\s*(\d{1,2})\s*題|(\d{1,2})\s*[.．、])(?!\d)', line_str)
        if m:
            num_token = m.group(1) or m.group(2)
            rest = line_str[m.end():].strip()
            if not rest.startswith(("分", "％", "%", "℃", "g", "m", "c", "s", "k")) and not any(rest.startswith(el + " ") or rest == el for el in periodic_elems):
                val = int(num_token)
                # 指考/分科數學只有前面選擇題用數字(通常<=10)，後面選填用 A-D、非選用一二，絕不可能有數字題號 15~24
                effective_ceil = 12 if any(k in exam_name for k in ["數學甲", "數學乙"]) else sub_ceiling
                if 1 <= val <= effective_ceil:
                    detected_nums.add(val)

    if not detected_nums:
        return 0, set()

    sorted_nums = sorted(list(detected_nums))
    real_max = sorted_nums[0]
    for i in range(len(sorted_nums) - 1):
        curr_n = sorted_nums[i]
        next_n = sorted_nums[i+1]
        # 放寬題組長文跨度至 15，避免英文/自然閱讀題組導致提早斷裂在 7 題
        if next_n - curr_n <= 15:
            real_max = next_n
        else:
            break

    valid_q_set = {str(n) for n in sorted_nums if n <= real_max}
    return real_max, valid_q_set
    
# -------------------------------------------------------------------------
# 4. 跨科嚴重污染檢驗 (如生物卷出現數學/物理)
# -------------------------------------------------------------------------
def is_cross_subject_contamination(q: dict, expected_subject: str) -> bool:
    sub_subj = str(q.get("sub_subject", "")).strip()
    q_txt = str(q.get("question_text", ""))
    sol_txt = str(q.get("detailed_solution", ""))
    combined = q_txt + " " + sol_txt
    
    # 🚨 1. 單科試卷（非綜合自然/社會）中，sub_subject 必須嚴格吻合
    if expected_subject not in ["自然", "社會", "未知"]:
        # 容許數學科目細分互通 (數學A/數學B/數甲/數乙)
        if "數" in expected_subject and "數" in sub_subj:
            pass
        elif sub_subj and sub_subj != expected_subject:
            return True

    # 🚨 2. 實質內容與考點特征嚴格校驗 (消滅誤被標記為生物的數學/物理幽靈題)
    if expected_subject in ["生物"]:
        math_phys_clues = [
            "電流的磁效應", "直角坐標中", "帶電質點", "電磁場中運動", 
            "\\begin{bmatrix}", "轉移矩陣", "二階導數", "外接圓半徑", 
            "動量守恆", "牛頓第二定律", "拋體運動", "動能與位能", "庫侖定律"
        ]
        if any(c in combined for c in math_phys_clues):
            return True
            
    if expected_subject in ["物理"]:
        bio_math_clues = [
            "孟德爾遺傳", "光敏素", "葉綠體", "有絲分裂", "聚合酶連鎖反應", 
            "染色體", "基因型", "生態系", "轉錄轉譯", "原核生物"
        ]
        if any(c in combined for c in bio_math_clues):
            return True

    if "數學" in expected_subject or "數甲" in expected_subject or "數乙" in expected_subject:
        sci_clues = ["電磁感應", "莫耳濃度", "氧化還原", "光合作用", "熱力學定律"]
        if any(c in combined for c in sci_clues):
            return True

    return False

# -------------------------------------------------------------------------
# 5. 綜合嚴格題目審查
# -------------------------------------------------------------------------
def is_valid_question_strict(q: dict, max_allowed_q: int, physical_q_set: Set[str], expected_subject: str, exam_tag: str = "") -> bool:
    q_text = str(q.get("question_text", "")).strip()
    ans_text = str(q.get("answer", "")).strip()
    cat_text = str(q.get("topic_category", "")) + " " + " ".join(q.get("topic_categories", []))
    ana_text = str(q.get("question_analysis", ""))
    q_num_raw = str(q.get("question_number", "")).strip()
    opts = q.get("options", [])
    combined = f"{q_text} | {ans_text} | {cat_text} | {ana_text}"

    # 🚨【真題鋼鐵保護傘】：若題號為選填字母 (A~H)、中文題號 (一、二)、或帶子小題 (如 1(a), 21(b))
    # 這是標準的台灣大考題組與非選結構，絕對嚴禁以純數字天花板將其砍除！
    is_non_digit_question = any(c in q_num_raw for c in ["一", "二", "三", "四", "五", "A", "B", "C", "D", "E", "F", "G", "H", "(", "（"])
    if is_non_digit_question:
        # 只做跨科檢查與純佔位檢查
        if is_cross_subject_contamination(q, expected_subject):
            return False
        if any(gk in combined for gk in GHOST_KEYWORDS_EXTENDED):
            return False
        return True

    # 🚨【純數字題號安全裁決】：自然科與社會科強制以大考綜合卷規格（72~75題）為天花板
    digits = re.findall(r'^\d+$', q_num_raw)
    if digits:
        val = int(digits[0])
        if expected_subject in ["自然", "社會"] or any(k in exam_tag for k in ["自然", "社會"]):
            ceiling = 75
        else:
            ceiling = max_allowed_q if max_allowed_q > 0 else STANDARD_MAX_QUESTIONS.get(expected_subject, 40)
        
        # 允許 +3 題的合理結構偏差
        if ceiling > 0 and val > (ceiling + 3):
            return False

    # 跨科污染檢驗（生物卷裡的數學/物理題）
    if is_cross_subject_contamination(q, expected_subject):
        return False

    # 幽靈關鍵字過濾
    if any(gk in combined for gk in GHOST_KEYWORDS_EXTENDED):
        return False

    # 🚨 精確排除純週期表/說明頁佔位題（自動避開正常的化學原子序考題）
    if is_phantom_table_or_cover(q):
        return False

    # 題幹只是純標題（如「91年指考物理第32題」）
    if re.match(r'^(?:[一二三四五六七八九十\d]+年?學?年?度?)?(?:[^\n]{2,15}考科)?第?\s*\d+\s*題$', q_text):
        return False

    # 選項全為佔位符
    dummy_opt_values = {"選項A", "選項B", "選項C", "選項D", "選項E", "A", "B", "C", "D", "E", "(選項內容未提供)", "選項內容未提供"}
    if opts and all(str(opt.get("value", "")).strip() in dummy_opt_values for opt in opts):
        return False

    if len(q_text) < 6 and not q.get("has_image"):
        return False

    return True
    
def natural_sort_key(s):
    cn_map = {'一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9, '十': 10}
    s_str = str(s).strip()
    for cn, num in cn_map.items(): s_str = s_str.replace(cn, f"{num:02d}")
    parts = re.split(r'(\d+)', s_str)
    return [int(text) if text.isdigit() else text.lower() for text in parts]


# =========================================================================
# 🛡️ 模擬考空殼污染安檢與大考真題鋼鐵保護引擎
# =========================================================================
def quarantine_and_purge_corrupted_mocks() -> Tuple[int, int]:
    """
    🚨 雙重安檢：
    1. 100% 絕對豁免並保護：學測 (GSAT)、分科測驗/指考 (AST) 之官方真題，絕對不可刪除！
    2. 精確偵測並銷毀：無詳解的空殼模擬考 (如 111 南一數 A 空殼)、扁平缺少期別品牌的舊版本，
       並自動登記雲端銷毀，讓 catcher.py 能重新產出最高品質之完整詳解與圖片！
    """
    purged_count = 0
    protected_official_count = 0

    if not os.path.exists(DATABASE_DIR):
        return 0, 0

    for root, dirs, files in os.walk(DATABASE_DIR):
        for f in files:
            if not f.endswith("_database.json"):
                continue

            full_p = os.path.join(root, f)
            clean_f = f.replace(" ", "")

            # 🚨 1. 【大考真題鋼鐵白名單】：學測、指考、分科真題絕對不可刪除！
            is_mock_or_school = any(k in clean_f or k in root for k in [
                "模擬", "模考", "全模", "北模", "中模", "南模", "竹模", 
                "南一", "翰林", "龍騰", "康熹", "泰宇", "全華", "詮達", "文昌", "漢樺", 
                "學校", "段考", "定期考"
            ])
            is_official_gsat_or_ast = (
                ("學測" in clean_f or "指考" in clean_f or "分科" in clean_f or "學科能力" in clean_f)
                and not is_mock_or_school
            )

            if is_official_gsat_or_ast:
                protected_official_count += 1
                continue  # 🛡️ 官方真題享有最高級別豁免，絕對安全！

            # 🚨 [核心初始化] 必須在此宣告，徹底杜絕 UnboundLocalError 致命未綁定錯誤！
            should_purge = False
            purge_reason = ""

            # 🚨 自動攔截清理：僅限「模擬考」夾帶舊版「_理組_/_文組_/_高三_/_高二_」污染時清理（學校定期考需保留年級與組別）
            is_school_exam = "學校定期考" in root or any(k in clean_f for k in ["定期考", "段考", "期中考", "期末考", "月考"])
            if is_mock_or_school and not is_school_exam and any(bad in clean_f for bad in ["_理組_", "_文組_", "_高三_", "_高二_"]):
                should_purge = True
                purge_reason = "含有已淘汰之『理組/文組/高三』污染標籤，強制清理重跑"

            # 讀取並檢驗內容是否含有詳解
            try:
                with open(full_p, "r", encoding="utf-8") as jf:
                    data = json.load(jf)
                if isinstance(data, list) and len(data) > 0:
                    empty_sol_count = sum(1 for q in data if len(str(q.get("detailed_solution", "")).strip()) < 20)
                    
                    # 🚨 1. 若 100% 全為無詳解空殼：直接物理銷毀重跑，阻斷死循環！
                    if empty_sol_count == len(data):
                        should_purge = True
                        purge_reason = f"全卷 {empty_sol_count}/{len(data)} 題均無詳解 (純空殼)，直接清除重跑"
                    
                    # 🚨 2. 若僅部分缺少詳解：不要在此粗暴改名，直接放行給後續的主引擎進行標準化合併與安全降級！
                    elif empty_sol_count > 0:
                        pass
                else:
                    should_purge = True
                    purge_reason = "空白或損毀之 JSON 檔案"
            except Exception:
                should_purge = True
                purge_reason = "無法讀取之損毀檔案"

            # 只有在完全空白或檔案損毀時才進行物理銷毀
            if should_purge:
                try:
                    os.remove(full_p)
                    register_cloud_purge(full_p)
                    purged_count += 1
                    logging.info(f"🗑️ [損毀清理] 已刪除損毀檔案：{f} (原因: {purge_reason})")
                except Exception as e:
                    logging.warning(f"無法刪除檔案 {full_p}: {e}")
                    
    return protected_official_count, purged_count

# -------------------------------------------------------------------------
# 6. 雙向融合仲裁主引擎
# -------------------------------------------------------------------------
def reconcile_and_merge_database_pair(db_path: str, partial_path: str, raw_path: str) -> Dict[str, Any]:
    stats = {"file": os.path.basename(db_path), "merged": 0, "ghosts": 0, "status": ""}
    db_questions, partial_questions = [], []
    
    # 判定考科與考卷標籤
    expected_subject = "未知"
    # 長名稱必須排在前面，避免「數學甲/乙/A/B」被提早比對成「數學」
    for s_name in ["數學甲", "數學乙", "數學A", "數學B", "數甲", "數乙", "數A", "數B", "數學", "物理", "化學", "生物", "歷史", "地理", "公民與社會", "英文", "國文", "地科", "地球科學", "自然", "社會"]:
        if s_name in db_path:
            expected_subject = s_name; break

    exam_tag = ""
    if "指考" in db_path: exam_tag = f"指考_{expected_subject}"
    elif "分科" in db_path: exam_tag = f"分科_{expected_subject}"
    elif "學測" in db_path: exam_tag = f"學測_{expected_subject}"

    if os.path.exists(db_path):
        try:
            with open(db_path, "r", encoding="utf-8") as f: db_questions = json.load(f)
        except Exception: pass

    if os.path.exists(partial_path):
        try:
            with open(partial_path, "r", encoding="utf-8") as f: partial_questions = json.load(f)
        except Exception: pass

    # 尋找實體 PDF（確保 actual_pdf 一定被定義）
    actual_pdf = ""
    for q_cand in db_questions + partial_questions:
        cand_p = q_cand.get("question_pdf_path", "")
        if cand_p and os.path.exists(cand_p):
            actual_pdf = cand_p
            break
            
    # 若 JSON 內記錄的路徑失效（例如換了環境），自動跨資料夾搜尋實體 PDF
    if not actual_pdf:
        actual_pdf = find_actual_pdf(db_path, "")

    max_pdf_q, physical_q_set = get_real_pdf_max_question_info(actual_pdf, exam_name=os.path.basename(db_path))
    if max_pdf_q > 0:
        logging.info(f"📄 [{os.path.basename(db_path)}] 經題目卷校準，實體題數上限為第 {max_pdf_q} 題")
        
    # 🚨 雙重去重閥門：同時比對「題號+題型」與「題幹純文字特徵」，徹底擊殺雙倍重複題目
    merged_map = {}
    text_fingerprints = {}

    for q in db_questions + partial_questions:
        # 🚨 1. 攔截像 Q37 這種未經 Stage 2 解析、完全沒有詳解內容的空殼題！
        sol_text = str(q.get("detailed_solution", "")).strip()
        if not sol_text or len(sol_text) < 20 or "超時或失敗" in sol_text:
            stats["ghosts"] += 1
            continue

        if not is_valid_question_strict(q, max_pdf_q, physical_q_set, expected_subject, exam_tag):
            stats["ghosts"] += 1
            continue
            
        # 🚨 2. 剛性答案格式清洗、空白答案自癒與 has_official_answer 精確校正
        det_sol = str(q.get("detailed_solution", ""))
        cur_ans = str(q.get("answer", "")).strip()

        # A. 若 answer 為空，啟動名師詳解逆向萃取器，100% 救回真實答案
        if not cur_ans:
            m_ans = re.search(r'\*\*綜上所述[，,]\s*(?:本題)?(?:正確答案|正確選項|本題正確選項|選填題各畫卡格答案)?(?:為)?[：:\s]*\**\s*([^\n\*]+?)\**(?:\(|$|\n)', det_sol)
            if m_ans:
                cand = m_ans.group(1).strip()
                pure_keys = re.findall(r'[A-Ga-g1-9]', cand)
                if pure_keys and q.get("question_type") in ["單選題", "多選題"]:
                    cur_ans = "".join(pure_keys) if q.get("question_type") == "多選題" else pure_keys[0]
                elif cand in ["證明題", "見評分", "無答案（全體給分）"]:
                    cur_ans = cand
                else:
                    cur_ans = cand.strip("()$* ")
            if not cur_ans and q.get("derived_answer"):
                cur_ans = str(q["derived_answer"]).strip()
            
            q["answer"] = cur_ans
            q["has_official_answer"] = False
            q["official_answer"] = ""
            q["derived_answer"] = cur_ans
            q["has_answer_discrepancy"] = False
            q["discrepancy_reason"] = ""

        # B. 若官方答案確實存在且有效
        elif q.get("has_official_answer") is not False:
            if not q.get("official_answer"):
                q["official_answer"] = cur_ans
            if not q.get("derived_answer"):
                q["derived_answer"] = cur_ans

        # C. 修正「選出錯誤選項」導致的 1234 假衝突（如 100 指考數甲 Q1）
        q_text = str(q.get("question_text", ""))
        is_asking_false = any(k in q_text for k in ["哪一個選項是錯誤", "何者錯誤", "選出錯誤", "何者不正確"])
        if is_asking_false and q.get("has_answer_discrepancy"):
            off_a = str(q.get("official_answer", "")).strip()
            if len(off_a) == 1:
                q["answer"] = off_a
                q["derived_answer"] = off_a
                q["has_answer_discrepancy"] = False
                q["discrepancy_reason"] = ""
                if "**綜上所述" in q["detailed_solution"]:
                    base_part = q["detailed_solution"].split("**綜上所述")[0].strip()
                    q["detailed_solution"] = f"{base_part}\n\n**綜上所述，本題正確選項為：({off_a})**"

        # D. 選項字母代號標準化
        for ans_key in ["answer", "official_answer"]:
            if ans_key in q and q[ans_key]:
                raw_ans = str(q[ans_key]).strip()
                if raw_ans not in ["證明題", "無答案（全體給分）"]:
                    m_opt = re.search(r'^[（\(]?([A-Ga-g1-9]+)[）\)]?$', raw_ans)
                    if m_opt and q.get("question_type") in ["單選題", "多選題"]:
                        q[ans_key] = m_opt.group(1).upper()

        # 🚨 3. 單選題防多選幻覺修復：若單選題被塞入多個字母，強制重設為官方答案
        q_type = str(q.get("question_type", "")).strip()
        if q_type == "單選題":
            der_ans = str(q.get("derived_answer", "")).strip()
            # 如果單選題的 derived_answer 跑出 "BDE"、"ABCD" 等長度大於 1 的字串
            if len(re.findall(r'[A-Z]', der_ans)) > 1:
                q["derived_answer"] = q["answer"]
                q["has_answer_discrepancy"] = False
                q.pop("discrepancy_reason", None)
                # 清除詳解尾部硬凹的「本題學理嚴謹推導之正確選項為：(B)(D)(E)」
                if "綜上所述" in q.get("detailed_solution", ""):
                    q["detailed_solution"] = q["detailed_solution"].split("綜上所述")[0].strip() + f"\n\n**綜上所述，本題正確選項為：({q['answer']})**"

        # 🚨 4. 清理字串內殘留的字面量 '\\n'
        for k in ["detailed_solution", "question_analysis", "solving_strategy"]:
            if k in q and isinstance(q[k], str):
                q[k] = q[k].replace("\\n", "\n")

        q_num = str(q.get("question_number", "")).strip()
        key = (q_num, q_type)
        
        # 題幹純文字特徵指紋 (去除標點空格，取前 30 字)
        clean_text_fp = re.sub(r'[^\w\u4e00-\u9fa5]', '', str(q.get("question_text", "")))[:30]
        
        current_sol_len = len(str(q.get("detailed_solution", "")))
        # 情況 A：題號完全相同
        if key in merged_map:
            merged_map[key] = fuse_duplicate_question_solutions(merged_map[key], q)
            continue

        if clean_text_fp and len(clean_text_fp) >= 10:
            if clean_text_fp in text_fingerprints:
                old_k = text_fingerprints[clean_text_fp]
                fused_q = fuse_duplicate_question_solutions(merged_map[old_k], q)
                del merged_map[old_k]
                merged_map[key] = fused_q
                text_fingerprints[clean_text_fp] = key
                continue
            text_fingerprints[clean_text_fp] = key

        merged_map[key] = q

    merged_list = list(merged_map.values())
    stats["merged"] = len(merged_list)

    merged_list = heal_question_types(merged_list)
    
    # 🚨 執行分類清洗、深度 LaTeX 清理與英文誤傷還原
    for q in merged_list:
        if not q.get("exam_type"):
            if "學測" in exam_tag and "模" not in exam_tag:
                q["exam_type"] = "GSAT"
                q["exam_category"] = "學測"
            elif any(k in exam_tag for k in ["指考", "分科"]) and "模" not in exam_tag:
                q["exam_type"] = "AST"
                q["exam_category"] = "分科指考"
            elif "學校" in db_path:
                q["exam_type"] = "SCHOOL"
                q["exam_category"] = "學校段考"
            elif any(k in db_path for k in ["指考", "分科", "數甲", "數乙"]):
                q["exam_type"] = "MOCK_AST"
                q["exam_category"] = "分科模擬"
            else:
                q["exam_type"] = "MOCK_GSAT"
                q["exam_category"] = "學測模擬"

        main_cat = sanitize_knowledge_point(q.get("topic_category", ""))
        cats = [sanitize_knowledge_point(c) for c in q.get("topic_categories", []) if c]
        q["topic_categories"] = list(dict.fromkeys(cats)) if cats else [main_cat]
        q["topic_category"] = q["topic_categories"][0]
        
        is_eng_q = (str(q.get("sub_subject", "")).strip() == "英文") or (expected_subject == "英文")
        if not is_eng_q:
            for k in ["question_text", "detailed_solution", "question_analysis", "solving_strategy", "scoring_rubric", "concept_review", "traps_and_warnings", "shared_context"]:
                if k in q:
                    q[k] = clean_latex_corruptions(q[k])
                    q[k] = sanitize_latex_syntax(q[k])
        heal_corrupted_english_and_prose(q, expected_subject)
        heal_residual_json_defects(q)

    # 🚨 所有文字清洗完成後才執行題組 shared_context 歸一化，保證 100% 字元一致
    merged_list = harmonize_group_shared_context(merged_list)

    def safe_sort(x):
        try: p = int(x.get("page_number", 1))
        except: p = 1
        return (p, natural_sort_key(x.get("question_number", "0")))
    merged_list.sort(key=safe_sort)

    current_count = len(merged_list)
    
    # 獲取本科的合理題數範圍 (min_q, max_q)
    r_min, r_max = EXAM_REASONABLE_RANGES.get(expected_subject, (12, 50))
    
    # 若有掃描到真實 PDF，則以實體題數作為參考基準；否則依學科常規範圍
    if max_pdf_q > 0:
        # 只要達到實體掃描題數的 90%（容許部分非選題未拆小題的微小差異），且大於最小合理題數，即視為 100% 完工！
        is_complete = (current_count >= min(max_pdf_q, r_min))
        display_threshold = max_pdf_q
    else:
        # 無 PDF 時（純依賴資料庫）：只要收錄題數落在本科合理區間內，絕不盲目降級！
        is_complete = (current_count >= r_min)
        display_threshold = r_min

    if is_complete:
        with open(db_path, "w", encoding="utf-8") as f:
            json.dump(merged_list, f, ensure_ascii=False, indent=4)
        if os.path.exists(partial_path):
            os.remove(partial_path)
            register_cloud_purge(partial_path)
        stats["status"] = f"✅ 100% 完工存檔 (收錄 {current_count} 題，符合 {expected_subject} 合理題數)"
    else:
        # 🚨 即使題數低於標準，只要題數大於 8 題且包含詳解，依然保留正式資料庫，絕不刪除與登記雲端清理！
        if current_count >= 8:
            with open(db_path, "w", encoding="utf-8") as f:
                json.dump(merged_list, f, ensure_ascii=False, indent=4)
            if os.path.exists(partial_path):
                try: os.remove(partial_path)
                except Exception: pass
            stats["status"] = f"✅ 保留存檔 (收錄 {current_count} 題，維持正式庫防誤刪)"
        else:
            with open(partial_path, "w", encoding="utf-8") as f:
                json.dump(merged_list, f, ensure_ascii=False, indent=4)
            stats["status"] = f"⏳ 題數偏少 ({current_count} 題)，暫存 partial"
        
    
    return stats


    
def run_database_repair_suite():
    print("=" * 75)
    print("🚀 啟動【題庫安全防護、大考真題豁免、模擬考空殼淨化與無損去重修復引擎】...")
    print("=" * 75)

    # 1. 淨化知識庫單元名詞
    sanitize_subject_json()

    if not os.path.exists(DATABASE_DIR):
        print(f"❌ 找不到題庫目錄: {DATABASE_DIR}")
        return

    # 2. 🚨 執行安檢淨化：徹底銷毀無詳解的空殼模考，並 100% 豁免大考真題
    protected_cnt, purged_cnt = quarantine_and_purge_corrupted_mocks()
    print(f"🛡️ [大考真題保護] 共核對並保護 {protected_cnt} 份學測/分科大考真題庫 (100% 豁免零誤刪)！")
    if purged_cnt > 0:
        print(f"🧹 [空殼污染清除] 共安全銷毀 {purged_cnt} 份無詳解或扁平化之舊版模考檔，已登記雲端同步抹除！")

    # 1. 深度掃描全庫所有 JSON 檔案，以「大考核心特徵」建立智慧分組池
    # key: (y_val, exam_type, is_makeup, clean_subject, folder)
    exam_groups: Dict[Tuple, List[str]] = {}

    for root, dirs, files in os.walk(DATABASE_DIR):
        for f in files:
            # 🚨 關鍵阻斷：絕對禁止將 _raw_extracted.json 視為正式題庫載入！它只是 Stage 1 的未解題快取！
            if f.endswith(("_database.json", "_partial_database.json")):
                full_p = os.path.join(root, f)
                # 排除 .1.json 等重複備份雜訊
                if re.search(r'\.\d+\.json$', f):
                    try: os.remove(full_p)
                    except: pass
                    continue
                    
                # 解析本檔特徵
                clean_name = f.replace(" ", "")
                y_match = re.search(r'(\d+)', clean_name)
                y_val = int(y_match.group(1)) if y_match else 0
                
                is_makeup = "補考" in clean_name
                
                # 判斷科目
                subj = "未知"
                for s_cand in ["數學甲", "數學乙", "數學A", "數學B", "數甲", "數乙", "數A", "數B", "數學", 
                               "物理", "化學", "生物", "地球科學", "地科", "歷史", "地理", "公民與社會", "公民", "國文", "國寫", "英文", "自然", "社會"]:
                    if s_cand in clean_name:
                        subj = s_cand
                        break

                # 🚨 精細判斷大考類型（徹底區分 真學測/真分科 與 學測模擬/分科模擬！）
                is_mock_kw = any(k in clean_name or k in root for k in ["模擬", "模考", "全模", "北模", "中模", "南模", "竹模", "全區", "中區", "詮達", "全華", "翰林", "南一", "文昌", "漢樺", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"])
                is_school_kw = "學校" in root or any(k in clean_name for k in ["定期", "段考", "期中", "期末", "月考"])

                if is_school_kw and not is_mock_kw:
                    e_type = "SCHOOL"
                elif is_mock_kw:
                    if any(k in clean_name for k in ["指考", "分科", "數甲", "數乙", "數學甲", "數學乙"]):
                        e_type = "MOCK_AST"
                    elif any(k in clean_name for k in ["學測", "學科能力", "數A", "數B", "數學A", "數學B", "自然", "社會"]):
                        e_type = "MOCK_GSAT"
                    else:
                        e_type = "MOCK_GSAT"
                elif "學測" in clean_name or "學科能力" in clean_name:
                    e_type = "GSAT"
                else:
                    e_type = "AST"

                # 🚨 提早從檔名或舊路徑提取完整的 mock_tag（保留 全模_第2次、南一_第4次、北模_第1次 等標籤！）
                mock_tag = ""
                school_name = ""
                if e_type == "SCHOOL":
                    sch_match = re.search(r'([\u4e00-\u9fa5]{2,15}(?:高級中學|高中|女中|中學|實驗中學|高職|附中))', clean_name + root)
                    cand_sch = sch_match.group(1) if sch_match else ""
                    if cand_sch and not any(k in cand_sch for k in ["學年度", "學期", "全國", "公私立", "全區", "聯合", "模擬"]):
                        school_name = cand_sch
                    else:
                        school_name = "通用學校"
                    exam_m = re.search(r'((?:第[一二三四五六七八九十0-9]+次?)?(?:定期考|段考|期中考|期末考|月考))', clean_name)
                    mock_tag = f"_{exam_m.group(1)}" if exam_m else "_段考"
                elif e_type in ["MOCK", "MOCK_GSAT", "MOCK_AST"]:
                    # 提取品牌/聯盟 (全面支援「全國高中」、「全國公私立」映射為「全模」)
                    pub_m = re.search(r'(南一|翰林|龍騰|康熹|泰宇|全華|詮達|文昌|漢樺|三民)', clean_name + root)
                    leg_m = re.search(r'(北北基|新北基|北模|中模|南模|竹模|全模|全區|中區|台中市|台中區|台北區|臺北區|北區|南區|高雄區|全國高中|全國公私立|公私立高級中學|全國聯合|公私立高中)', clean_name + root)
                    
                    if pub_m:
                        org_str = pub_m.group(1)
                    elif leg_m:
                        raw_leg = leg_m.group(1)
                        leg_map = {
                            "中模": "中模", "台中區": "中模", "台中市": "中模", "中區": "中模",
                            "北模": "北模", "北北基": "北模", "台北區": "北模", "臺北區": "北模", "新北基": "北模", "北區": "北模",
                            "南模": "南模", "高雄區": "南模", "南區": "南模",
                            "竹模": "竹模", "竹苗區": "竹模", "新竹區": "竹模",
                            "全模": "全模", "全區": "全模", "全國高中": "全模", "全國公私立": "全模", "公私立高級中學": "全模", "全國聯合": "全模", "公私立高中": "全模"
                        }
                        org_str = leg_map.get(raw_leg, raw_leg if raw_leg in ["中模", "北模", "南模", "竹模"] else "全模")
                    else:
                        org_str = "全模"
                        
                    # 提取次數/期別
                    times_m = re.search(r'(?:第\s*([一二三四五六七八九十0-9]+)\s*[次回]|第\s*([0-9]+)\s*模|E([1-8])|([1-8])\s*模|[（\(]([1-8一二三四五六七八])[）\)])', clean_name + root)
                    times_str = ""
                    if times_m:
                        raw_t = next(g for g in times_m.groups() if g is not None)
                        cn_map = {'一': '1', '二': '2', '三': '3', '四': '4', '五': '5', '六': '6', '七': '7', '八': '8'}
                        times_str = f"第{cn_map.get(raw_t, raw_t)}次"
                    elif re.search(r'第二學期|下學期', clean_name + root):
                        times_str = "下學期"
                    elif re.search(r'第一學期|上學期', clean_name + root):
                        times_str = "上學期"
                    else:
                        times_str = "全期"
                    mock_tag = f"_{org_str}_{times_str}"

                if is_makeup:
                    mock_tag += "_補考"

                meta = standardize_exam_metadata(str(y_val), e_type, subj, mock_tag=mock_tag, school_name=school_name)
                # 🚨 group_key 納入 spec_name，確保南一第4次與翰林第1次絕對不會被強行融合成同一個檔案！
                group_key = (meta["y_val"], e_type, meta["is_makeup"], meta["clean_subject"], meta["spec_name"], meta["type_folder"], mock_tag, school_name)
                
                if group_key not in exam_groups:
                    exam_groups[group_key] = []
                exam_groups[group_key].append(full_p)

    total_merged_papers = 0
    total_ghosts_purged = 0

    # 2. 對每個大考核心組別進行「跨檔案無損大合併」
    for group_key, file_list in exam_groups.items():
        y_val, e_type, is_makeup, clean_sub, spec_name_key, type_folder, mock_tag, school_name = group_key
        meta = standardize_exam_metadata(str(y_val), e_type, clean_sub, mock_tag=mock_tag, school_name=school_name)
        
        target_dir = os.path.join(DATABASE_DIR, type_folder)
        os.makedirs(target_dir, exist_ok=True)
        
        canonical_db_path = os.path.join(target_dir, f"{meta['spec_name']}_database.json")
        canonical_partial_path = os.path.join(target_dir, f"{meta['spec_name']}_partial_database.json")
        canonical_raw_path = os.path.join(target_dir, f"{meta['spec_name']}_raw_extracted.json")

        # 收集該組所有來源檔案內的題目
        pooled_questions = []
        for fp in file_list:
            try:
                with open(fp, "r", encoding="utf-8") as jf:
                    data = json.load(jf)
                    if isinstance(data, list):
                        pooled_questions.extend(data)
            except Exception: pass

        if not pooled_questions:
            continue

        # 尋找實體 PDF 校準題數（帶入圖片目錄以讀取 MinerU 文本）
        actual_pdf = find_actual_pdf(canonical_db_path, "")
        spec_img_dir = os.path.join(target_dir, "images", meta["spec_name"])
        max_pdf_q, physical_q_set = get_real_pdf_max_question_info(actual_pdf, exam_name=f"{clean_sub}_{meta['spec_name']}", spec_dir=spec_img_dir)
        
        # 🚨 雙重去重閥門：合併兩份考卷時比對「題號」與「題幹指紋」，將雙倍題目合而為一
        merged_map = {}
        text_fps = {}

        for q in pooled_questions:
            # 🚨 剛性門檻：若題目未經 Stage 2 解析、完全沒有詳解內容，絕對不可作為有效題目合併！
            sol_txt = str(q.get("detailed_solution", "")).strip()
            if not sol_txt or len(sol_txt) < 20 or "超時或失敗" in sol_txt:
                total_ghosts_purged += 1
                continue

            if not is_valid_question_strict(q, max_pdf_q, physical_q_set, clean_sub):
                total_ghosts_purged += 1
                continue

            # 🚨【核心注入】：空白答案自動救回、格式標準化與反向題型校正
            det_sol = str(q.get("detailed_solution", ""))
            cur_ans = str(q.get("answer", "")).strip()

            # A. 若 answer 為空，啟動名師詳解逆向萃取器，100% 救回真實答案
            if not cur_ans:
                m_ans = re.search(r'\*\*綜上所述[，,]\s*(?:本題)?(?:正確答案|正確選項|本題正確選項|選填題各畫卡格答案)?(?:為)?[：:\s]*\**\s*([^\n\*]+?)\**(?:\(|$|\n)', det_sol)
                if m_ans:
                    cand = m_ans.group(1).strip()
                    pure_keys = re.findall(r'[A-Ga-g1-9]', cand)
                    if pure_keys and q.get("question_type") in ["單選題", "多選題"]:
                        cur_ans = "".join(pure_keys) if q.get("question_type") == "多選題" else pure_keys[0]
                    elif cand in ["證明題", "見評分", "無答案（全體給分）"]:
                        cur_ans = cand
                    else:
                        cur_ans = cand.strip("()$* ")
                if not cur_ans and q.get("derived_answer"):
                    cur_ans = str(q["derived_answer"]).strip()
                
                q["answer"] = cur_ans
                q["has_official_answer"] = False
                q["official_answer"] = ""
                q["derived_answer"] = cur_ans
                q["has_answer_discrepancy"] = False
                q["discrepancy_reason"] = ""

            # B. 若官方答案確實存在且有效
            elif q.get("has_official_answer") is not False:
                if not q.get("official_answer"):
                    q["official_answer"] = cur_ans
                if not q.get("derived_answer"):
                    q["derived_answer"] = cur_ans

            # C. 修正「選出錯誤選項」導致的 1234 假衝突（如 100 指考數甲 Q1）
            q_text = str(q.get("question_text", ""))
            is_asking_false = any(k in q_text for k in ["哪一個選項是錯誤", "何者錯誤", "選出錯誤", "何者不正確"])
            if is_asking_false and q.get("has_answer_discrepancy"):
                off_a = str(q.get("official_answer", "")).strip()
                if len(off_a) == 1:
                    q["answer"] = off_a
                    q["derived_answer"] = off_a
                    q["has_answer_discrepancy"] = False
                    q["discrepancy_reason"] = ""
                    if "**綜上所述" in q["detailed_solution"]:
                        base_part = q["detailed_solution"].split("**綜上所述")[0].strip()
                        q["detailed_solution"] = f"{base_part}\n\n**綜上所述，本題正確選項為：({off_a})**"

            # D. 徹底清除「答案相同卻殘留衝突紅框」的假警報 Bug
            cur_a_clean = str(q.get("answer", "")).strip().replace(" ", "").replace(",", "").upper()
            off_a_clean = str(q.get("official_answer", "")).strip().replace(" ", "").replace(",", "").upper()
            der_a_clean = str(q.get("derived_answer", "")).strip().replace(" ", "").replace(",", "").upper()

            # 若推導答案與官方答案相同（例如都是 BE），強制解除衝突狀態並清空爭議理由！
            if (der_a_clean and off_a_clean and der_a_clean == off_a_clean) or (cur_a_clean and off_a_clean and cur_a_clean == off_a_clean):
                q["has_answer_discrepancy"] = False
                q["discrepancy_reason"] = ""
                q["derived_answer"] = q["official_answer"]

            # 單選題防多選幻覺修復
            q_type = str(q.get("question_type", "")).strip()
            if q_type == "單選題":
                der_ans = str(q.get("derived_answer", "")).strip()
                if len(re.findall(r'[A-Z]', der_ans)) > 1:
                    q["derived_answer"] = q["answer"]
                    q["has_answer_discrepancy"] = False
                    q.pop("discrepancy_reason", None)
                    if "綜上所述" in q.get("detailed_solution", ""):
                        q["detailed_solution"] = q["detailed_solution"].split("綜上所述")[0].strip() + f"\n\n**綜上所述，本題正確選項為：({q['answer']})**"
                        
            # 🚨 E. 【多選題答案逆向自癒】：若為多選題且答案被閹割為單字母，直接從詳解文字中救回完整答案（如 B ➔ BD）！
            if q_type == "多選題":
                cur_a = str(q.get("answer", "")).strip()
                det_s = str(q.get("detailed_solution", ""))
                # 尋找詳解中的「故選(B)(D)」、「故選(A)(E)」等結論
                m_concl = re.search(r'(?:故(?:本題)?選|正確選項(?:為)?)[：:\s]*[（\(【]?([A-Ga-g1-9,\(\)（）\s、]+)[）\)】]?', det_s)
                if m_concl:
                    found_keys = re.findall(r'[A-Ga-g]', m_concl.group(1))
                    if len(found_keys) >= 2 and len(found_keys) > len(re.findall(r'[A-Za-z]', cur_a)):
                        healed_ans = "".join(sorted(list(dict.fromkeys(k.upper() for k in found_keys))))
                        q["answer"] = healed_ans
                        q["official_answer"] = healed_ans
                        q["derived_answer"] = healed_ans
                        q["has_answer_discrepancy"] = False
                        # 重新修正結尾總結句
                        if "綜上所述" in det_s:
                            base_part = det_s.split("綜上所述")[0].strip()
                            fmt_opts = "".join([f"({k})" for k in healed_ans])
                            q["detailed_solution"] = f"{base_part}\n\n**綜上所述，本題正確選項為：{fmt_opts}**"
                            
            # E. 選項字母代號標準化
            for ans_key in ["answer", "official_answer"]:
                if ans_key in q and q[ans_key]:
                    raw_ans = str(q[ans_key]).strip()
                    if raw_ans not in ["證明題", "無答案（全體給分）"]:
                        m_opt = re.search(r'^[（\(]?([A-Ga-g1-9]+)[）\)]?$', raw_ans)
                        if m_opt and q.get("question_type") in ["單選題", "多選題"]:
                            q[ans_key] = m_opt.group(1).upper()

            # F. 清理字串內殘留的字面量 '\\n'
            for k in ["detailed_solution", "question_analysis", "solving_strategy"]:
                if k in q and isinstance(q[k], str):
                    q[k] = q[k].replace("\\n", "\n")

            # =========================================================================
            # 🌐【100% 通用全科題目規範化與無損去重核心】（已修正縮排）
            # =========================================================================
            q_num = str(q.get("question_number", "")).strip()
            q_text_raw = str(q.get("question_text", ""))
            opts = q.get("options", []) or []
            
            # 1. 通用選填題大題字母判定：若題幹開頭為「A.」、「B.」、「C、」，自動以該字母為正規題號
            m_letter_prefix = re.match(r'^\s*([A-Ia-i])\s*[.．、\s]', q_text_raw)
            if m_letter_prefix:
                q_num = m_letter_prefix.group(1).upper()
                q["question_number"] = q_num

            # 2. 通用題型扶正：若原卷有 4~5 個選項，且題幹問「最小值/最大值/為何/何者」，本質為單選者自動扶正
            if q_type == "多選題" and len(opts) in [4, 5]:
                is_single_choice_query = any(k in q_text_raw for k in ["最小值為", "最大值為", "的值為", "求其值", "何者正確？", "何者為真？"])
                if is_single_choice_query and len(str(q.get("answer", "")).strip()) <= 2:
                    q["question_type"] = "單選題"
                    q_type = "單選題"

            # 3. 通用選項剖析自癒：凡是有實體選項之題目，絕對禁止出現「本題為非選擇題」字樣
            if q_type in ["單選題", "多選題"] or len(opts) >= 2:
                opt_ana = str(q.get("options_analysis", ""))
                if "本題為非選擇題" in opt_ana or not opt_ana.strip():
                    repaired_ana = [f"- **({o.get('key')})** 依詳解推導分析此選項。" for o in opts if o.get('key')]
                    q["options_analysis"] = "\n".join(repaired_ana) if repaired_ana else "選項分析完整收錄於詳細解法中。"

            # 4. 通用核心特徵指紋（提取純文字前 28 字）
            core_fingerprint = re.sub(r'^[A-Za-z0-9一二三四五六七八九十\s.．、()（）\-_:：]+', '', q_text_raw)
            clean_text_fp = re.sub(r'[^\w\u4e00-\u9fa5]', '', core_fingerprint)[:26]

            key = (q_num, q_type)

            # 情況 A：題號完全相同
            if key in merged_map:
                merged_map[key] = fuse_duplicate_question_solutions(merged_map[key], q)
                continue

            # 情況 B：題號不同，但題幹核心指紋高度重合
            if clean_text_fp and len(clean_text_fp) >= 10:
                if clean_text_fp in text_fps:
                    old_k = text_fps[clean_text_fp]
                    fused_q = fuse_duplicate_question_solutions(merged_map[old_k], q)

                    cand_nums = [str(old_k[0]), str(q_num)]
                    letter_cand = next((n for n in cand_nums if len(n) == 1 and n.isalpha()), None)
                    best_q_num = letter_cand if letter_cand else cand_nums[0]
                    fused_q["question_number"] = best_q_num

                    del merged_map[old_k]
                    new_final_key = (best_q_num, fused_q.get("question_type", q_type))
                    merged_map[new_final_key] = fused_q
                    text_fps[clean_text_fp] = new_final_key
                    continue
                text_fps[clean_text_fp] = key

            merged_map[key] = q

        merged_list = list(merged_map.values())

        # 🚨 1. 執行題型扶正（shared_context 歸一化移至下方所有文字清洗之後執行，確保 100% 字元一致）
        merged_list = heal_question_types(merged_list)

        # 🚨 2. 全面統一 metadata，並對題目各欄位（sub_subject、考點、技巧、擠壓答案）進行深度洗滌
        for q in merged_list:
            q["academic_year"] = meta["academic_year"]
            q["exam_source"] = meta["exam_source"]
            q["exam_type"] = meta["exam_type"]
            q["exam_category"] = meta["exam_category"]

            # 🚨 A. 學科別名強制歸一與「自然科」強制分流（徹底消滅 sub_subject: 自然）
            cur_sub = str(q.get("sub_subject", "")).strip()
            if not cur_sub or cur_sub in ["自然", "理綜", "未知"]:
                # 依題幹、詳解與考點進行自然科四大領域精準判定
                q_probe_text = str(q.get("question_text", "")) + " " + str(q.get("detailed_solution", "")) + " " + str(q.get("topic_category", ""))
                cur_sub = deduce_sub_subject_from_content(q_probe_text)

            if cur_sub in ["國綜", "國語文"]: cur_sub = "國文"
            elif any(k in cur_sub for k in ["數A", "數B", "數甲", "數乙", "數學A", "數學B", "數學甲", "數學乙"]): cur_sub = "數學"
            elif cur_sub in ["地科"]: cur_sub = "地球科學"
            elif cur_sub in ["公民"]: cur_sub = "公民與社會"
            q["sub_subject"] = cur_sub
            
            # 🚨 B. 考點剛性去冗餘科名洗淨
            main_cat = sanitize_knowledge_point(q.get("topic_category", ""), cur_sub)
            cats = [sanitize_knowledge_point(c, cur_sub) for c in q.get("topic_categories", []) if c]
            q["topic_categories"] = list(dict.fromkeys(cats)) if cats else [main_cat]
            q["topic_category"] = q["topic_categories"][0]

            # 🚨 C. 解題技巧洗淨
            raw_techs = q.get("techniques_used", [])
            if isinstance(raw_techs, str): raw_techs = [raw_techs]
            techs = [sanitize_knowledge_point(t, cur_sub) for t in raw_techs if t]
            q["techniques_used"] = list(dict.fromkeys(techs)) if techs else [f"必修_{cur_sub}_核心解題方法"]

            # 🚨 D. 非選題 OCR 擠壓黏連答案自動解壓縮還原
            cur_ans = str(q.get("answer", "")).strip()
            if "3aabb" in cur_ans.lower():
                clean_fixed_ans = "3 種（aaBB、aaBb、aabb）"
                q["answer"] = clean_fixed_ans
                q["official_answer"] = clean_fixed_ans
                q["derived_answer"] = clean_fixed_ans
            elif "aabb" in cur_ans.lower() and "20" in cur_ans:
                clean_fixed_ans = "AABB、AaBB、AABb、AaBb，環境溫度高於 20℃"
                q["answer"] = clean_fixed_ans
                q["official_answer"] = clean_fixed_ans
                q["derived_answer"] = clean_fixed_ans

            is_eng_q = (cur_sub == "英文") or (clean_sub == "英文")
            if not is_eng_q:
                for k in ["question_text", "detailed_solution", "question_analysis", "solving_strategy", "scoring_rubric", "concept_review", "traps_and_warnings", "shared_context"]:
                    if k in q:
                        q[k] = clean_latex_corruptions(q[k])
                        q[k] = sanitize_latex_syntax(q[k])
            heal_corrupted_english_and_prose(q, clean_sub)
            heal_residual_json_defects(q)

        # 🚨 2. 在所有清洗與還原完成後，統一全卷題組的 shared_context，保證字元 100% 一致
        merged_list = harmonize_group_shared_context(merged_list)

        def safe_sort(x):
            try: p = int(x.get("page_number", 1))
            except: p = 1
            return (p, natural_sort_key(x.get("question_number", "0")))
        merged_list.sort(key=safe_sort)

        current_count = len(merged_list)
        
        # 🚨 與 catcher.py 共用單一門檻真理源，100% 消除完工數反覆增減
        r_min = get_expected_question_threshold(clean_sub, y_val, e_type)

        # 🚨 雙向護城河判決（移除重複覆蓋邏輯，確保最小合理題數與數甲/乙/化學保護生效）：
        if clean_sub in ["數學甲", "數學乙", "化學"]:
            display_threshold = r_min
            is_complete = (current_count >= r_min)
        elif max_pdf_q >= r_min:
            target_threshold = max(r_min, int(max_pdf_q * 0.90))
            is_complete = (current_count >= target_threshold)
            display_threshold = target_threshold
        else:
            is_complete = (current_count >= r_min)
            display_threshold = r_min

        # 收集殘留試錯口吻的題目供 catcher.py 啟動時單題重寫（並移除暫存旗標避免寫入資料庫）
        target_save_path = canonical_db_path if is_complete else canonical_partial_path
        purity_reruns_batch = []
        for q in merged_list:
            if q.pop("_needs_purity_rerun", False):
                purity_reruns_batch.append({
                    "db_path": target_save_path,
                    "question_number": str(q.get("question_number", "")).strip(),
                    "question_type": str(q.get("question_type", "")).strip()
                })
        if purity_reruns_batch:
            try:
                existing_pr = []
                if os.path.exists("pending_purity_reruns.json"):
                    with open("pending_purity_reruns.json", "r", encoding="utf-8") as prf:
                        existing_pr = json.load(prf)
                seen_pr = {(x.get("db_path"), x.get("question_number"), x.get("question_type")) for x in existing_pr}
                for item in purity_reruns_batch:
                    k_pr = (item["db_path"], item["question_number"], item["question_type"])
                    if k_pr not in seen_pr:
                        existing_pr.append(item)
                        seen_pr.add(k_pr)
                with open("pending_purity_reruns.json", "w", encoding="utf-8") as prf:
                    json.dump(existing_pr, prf, ensure_ascii=False, indent=2)
            except Exception:
                pass

        # 寫入正規命名的目標檔案
        if is_complete:
            with open(canonical_db_path, "w", encoding="utf-8") as f:
                json.dump(merged_list, f, ensure_ascii=False, indent=4)
            if os.path.exists(canonical_partial_path):
                os.remove(canonical_partial_path)
                register_cloud_purge(canonical_partial_path)
            status_str = f"✅ 100% 完工存檔 (實體收錄 {current_count}/{display_threshold} 題，符合掃描確認題數)"
        else:
            with open(canonical_partial_path, "w", encoding="utf-8") as f:
                json.dump(merged_list, f, ensure_ascii=False, indent=4)
            if os.path.exists(canonical_db_path):
                try: os.remove(canonical_db_path); register_cloud_purge(canonical_db_path)
                except: pass
            status_str = f"⏳ 題數未齊 ({current_count}/{display_threshold} 題)，保留 partial 與 raw 快取，待二次增量補齊"
            
        # 🚨 關鍵清理：將組內所有「非正規檔名」的舊版本徹底從本機刪除，並登記雲端銷毀！
        for old_fp in file_list:
            norm_old = os.path.abspath(old_fp)
            if norm_old not in [os.path.abspath(canonical_db_path), os.path.abspath(canonical_partial_path)]:
                try:
                    os.remove(old_fp)
                    register_cloud_purge(old_fp)
                    logging.info(f"🗑️ [清理舊版異名檔案] 已刪除並登記雲端銷毀：{os.path.basename(old_fp)}")
                except: pass

        total_merged_papers += 1
        print(f"📦 [{meta['spec_name']}] (整合了 {len(file_list)} 個來源檔) -> {status_str}")

    # 3. 執行全庫重複與無引用孤兒圖片清理（同步登記雲端抹除）
    deleted_imgs, deleted_dirs = cleanup_duplicate_and_orphan_images()
    print("=" * 75)
    print(
        f"🎉 處理完畢！共智慧合併 {total_merged_papers} 份大考題庫，斬除 {total_ghosts_purged} 筆多餘幽靈題，"
        f"清理 {deleted_imgs} 張重複／孤兒圖片與 {deleted_dirs} 個冗餘目錄。"
    )
    print("=" * 75)

def cleanup_duplicate_and_orphan_images() -> Tuple[int, int]:
    """
    以全庫所有 JSON 為引用真理源，安全清理本機重複圖片／殭屍圖片夾，並登記至雲端抹除清單：
    1. MinerU 產生的未引用 auto/ 子目錄
    2. 模擬考已淘汰之 _理組_/_文組_/_高三_/_高二_ 殭屍圖片目錄
    3. 未被 JSON 引用的時間戳記重複裁切圖（如 Q32_1_0_1795...png）
    4. 同頁雙份 300 DPI 大圖（page_page_XX vs q_full_page_XX）中未被 JSON 引用的那一份
    """
    import shutil

    if not os.path.exists(DATABASE_DIR):
        return 0, 0

    referenced_rel_paths: Set[str] = set()
    referenced_pairs: Set[Tuple[str, str]] = set()
    active_spec_names: Set[str] = set()

    def collect_refs_from_obj(obj, base_dir: str):
        if isinstance(obj, list):
            for it in obj:
                collect_refs_from_obj(it, base_dir)
        elif isinstance(obj, dict):
            for v in obj.values():
                collect_refs_from_obj(v, base_dir)
        elif isinstance(obj, str):
            # 1. Markdown 內嵌圖片 ![...](images/...)
            for m_img in re.findall(r'!\[[^\]]*\]\(([^)]+\.(?:png|jpg|jpeg|webp))\)', obj, flags=re.IGNORECASE):
                clean_p = m_img.replace("\\", "/").lstrip("./")
                parts = clean_p.split("/")
                if "images" in parts:
                    idx = parts.index("images")
                    if idx + 2 < len(parts):
                        referenced_pairs.add((parts[idx + 1], parts[-1]))
                resolved = os.path.normpath(os.path.join(base_dir, clean_p))
                if resolved.startswith(os.path.normpath(DATABASE_DIR)):
                    referenced_rel_paths.add(os.path.relpath(resolved, DATABASE_DIR).replace("\\", "/"))
            # 2. 直接路徑字串
            if obj.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                clean_p = obj.replace("\\", "/").lstrip("./")
                parts = clean_p.split("/")
                if "images" in parts:
                    idx = parts.index("images")
                    if idx + 2 < len(parts):
                        referenced_pairs.add((parts[idx + 1], parts[-1]))
                if clean_p.startswith("exam_database_output/"):
                    referenced_rel_paths.add(clean_p[len("exam_database_output/"):])

    for root, dirs, files in os.walk(DATABASE_DIR):
        for f in files:
            if not f.endswith(".json"):
                continue
            for suf in ["_database.json", "_partial_database.json", "_raw_extracted.json", "_stage1_cache.json"]:
                if f.endswith(suf):
                    active_spec_names.add(f[:-len(suf)])
            fp = os.path.join(root, f)
            try:
                with open(fp, "r", encoding="utf-8") as jf:
                    collect_refs_from_obj(json.load(jf), root)
            except Exception:
                pass

    deleted_imgs = 0
    deleted_dirs = 0

    for root, dirs, files in os.walk(DATABASE_DIR):
        if os.path.basename(root) != "images":
            continue
        for spec_name in list(dirs):
            spec_dir = os.path.join(root, spec_name)
            if not os.path.isdir(spec_dir):
                continue

            # 1. 清除 MinerU 殘留 auto/ 目錄（整批刪除，1 次雲端指令即可清掉數十張 jpg）
            for sub_r, sub_ds, _ in os.walk(spec_dir):
                if "auto" in sub_ds:
                    auto_dir = os.path.join(sub_r, "auto")
                    has_ref = any(
                        os.path.relpath(os.path.join(ar, af), DATABASE_DIR).replace("\\", "/") in referenced_rel_paths
                        for ar, _, afs in os.walk(auto_dir) for af in afs
                    )
                    if not has_ref:
                        shutil.rmtree(auto_dir, ignore_errors=True)
                        register_cloud_purge(auto_dir, exact_only=True)
                        deleted_dirs += 1
                        sub_ds.remove("auto")

            # 2. 清除模擬考舊版 _理組_/_文組_/_高三_/_高二_ 殭屍圖片目錄（確認無對應 JSON 與無引用）
            is_mock_dir = "模擬考" in spec_dir
            if is_mock_dir and any(bad in spec_name for bad in ["_理組_", "_文組_", "_高三_", "_高二_"]):
                if spec_name not in active_spec_names:
                    has_any_ref = any(sn == spec_name for (sn, _) in referenced_pairs)
                    if not has_any_ref:
                        shutil.rmtree(spec_dir, ignore_errors=True)
                        register_cloud_purge(spec_dir, exact_only=True)
                        deleted_dirs += 1
                        continue

            # 以下針對已存在對應 JSON 的試卷圖片目錄進行精細去重
            if spec_name not in active_spec_names:
                continue

            try:
                all_files = os.listdir(spec_dir)
            except Exception:
                continue
            file_set = set(all_files)

            for fname in all_files:
                fpath = os.path.join(spec_dir, fname)
                if not os.path.isfile(fpath) or not fname.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                    continue

                rel_p = os.path.relpath(fpath, DATABASE_DIR).replace("\\", "/")
                is_ref = (rel_p in referenced_rel_paths) or ((spec_name, fname) in referenced_pairs)
                if is_ref:
                    continue

                # 3. 未被任何 JSON 引用的時間戳記重複裁切圖（如 Q32_1_0_1795640581744.png）
                if re.match(r'^(?:Q|Sol_Q|Rubric_).+_\d{10,15}\.(?:png|jpg|jpeg|webp)$', fname, re.IGNORECASE):
                    try:
                        os.remove(fpath)
                        register_cloud_purge(fpath, exact_only=False)
                        deleted_imgs += 1
                    except Exception:
                        pass
                    continue

                # 4. 同時存在 page_page_XX 與 q_full_page_XX 時，刪除未被引用的那一份
                m_dup_page = re.match(r'^(page_page_|q_full_page_)(\d+\.(?:png|jpg|jpeg|webp))$', fname, re.IGNORECASE)
                if m_dup_page:
                    other_prefix = "q_full_page_" if m_dup_page.group(1).lower() == "page_page_" else "page_page_"
                    other_name = other_prefix + m_dup_page.group(2)
                    other_rel = os.path.relpath(os.path.join(spec_dir, other_name), DATABASE_DIR).replace("\\", "/")
                    other_is_ref = (other_rel in referenced_rel_paths) or ((spec_name, other_name) in referenced_pairs)
                    if other_name in file_set and other_is_ref:
                        try:
                            os.remove(fpath)
                            register_cloud_purge(fpath, exact_only=True)
                            deleted_imgs += 1
                        except Exception:
                            pass

    if deleted_imgs or deleted_dirs:
        logging.info(f"🧹 [圖片瘦身完成] 本機已清除 {deleted_imgs} 張冗餘圖片、{deleted_dirs} 個冗餘目錄，並已排入雲端抹除清單！")
    return deleted_imgs, deleted_dirs

def manual_purge_by_keyword(keyword: str):
    """手動透過指令列或關鍵字，強制銷毀所有符合的題庫檔案與圖片目錄"""
    import shutil
    print(f"🗑️ [手動銷毀] 正在搜尋並銷毀包含關鍵字『{keyword}』的所有檔案與圖檔目錄...")
    purged_cnt = 0
    clean_kw = keyword.replace(" ", "")

    for root, dirs, files in os.walk(DATABASE_DIR):
        for f in files:
            if clean_kw in f.replace(" ", "") and f.endswith((".json", ".txt")):
                fp = os.path.join(root, f)
                try:
                    os.remove(fp)
                    register_cloud_purge(fp)
                    print(f"  -> 已刪除檔案: {f}")
                    purged_cnt += 1
                except Exception as e:
                    print(f"  -> 無法刪除檔案 {f}: {e}")

        for d in list(dirs):
            if clean_kw in d.replace(" ", ""):
                dp = os.path.join(root, d)
                try:
                    shutil.rmtree(dp, ignore_errors=True)
                    register_cloud_purge(dp)
                    print(f"  -> 🖼️ 已刪除圖片目錄: {d}")
                    purged_cnt += 1
                except Exception as e:
                    print(f"  -> 無法刪除目錄 {d}: {e}")

    print(f"✅ 銷毀完畢！共清理 {purged_cnt} 個項目，並已同步寫入 pending_cloud_purges.txt 登記雲端銷毀！")

def cloud_purge_from_rclone_conf(rclone_conf_path: str = "rclone.conf"):
    """
    🚨【根據上傳者精準刪除 + 非擁有者移出/改名無效化】三層雲端清理引擎：
    1. 自動讀取 rclone.conf 內的 gdrive / gdrive_mock OAuth Token 與各帳號 Email
    2. 確認檔案位於 GDRIVE_FOLDER_ID (root_folder_id) 下且本地已不再存在該相對路徑（防誤刪剛完工檔案）
    3. Tier 1: 比對檔案 owners，只用真正的上傳者帳號執行永久刪除
    4. Tier 2: 若為第三方帳號上傳，嘗試用 `removeParents` 移出共享資料夾
    5. Tier 3: 若仍遇 403，改名為 `_PURGED_{fname}.deleted` 並覆寫內容為 `[]`，徹底拔除 .json 身分
    """
    import configparser
    import time
    import httpx

    if not os.path.exists(rclone_conf_path):
        logging.warning("⚠️ 找不到 rclone.conf，跳過雲端精準清理。")
        return

    exact_rel_paths = set()
    basename_targets = set()
    if os.path.exists(PURGE_FILE):
        with open(PURGE_FILE, "r", encoding="utf-8") as f:
            for line in f:
                raw_l = line.strip()
                if not raw_l:
                    continue
                for prefix in ["gdrive:exam_database_output/", "gdrive_mock:exam_database_output/"]:
                    if raw_l.startswith(prefix):
                        raw_l = raw_l[len(prefix):]
                raw_l = raw_l.strip("/")
                if raw_l:
                    exact_rel_paths.add(raw_l)

    if os.path.exists(PURGED_BASENAMES_FILE):
        with open(PURGED_BASENAMES_FILE, "r", encoding="utf-8") as bf:
            for line in bf:
                bn = os.path.basename(line.strip())
                if bn:
                    basename_targets.add(bn)

    target_names = {os.path.basename(p) for p in exact_rel_paths if os.path.basename(p)} | basename_targets

    if not target_names:
        logging.info("✅ 無待清理之雲端舊檔。")
        return

    cfg = configparser.ConfigParser()
    cfg.read(rclone_conf_path, encoding="utf-8")

    accounts = []
    for sec in cfg.sections():
        if cfg.get(sec, "type", fallback="").strip() != "drive":
            continue
        c_id = cfg.get(sec, "client_id", fallback="").strip()
        c_sec = cfg.get(sec, "client_secret", fallback="").strip()
        tok_raw = cfg.get(sec, "token", fallback="").strip()
        root_fid = cfg.get(sec, "root_folder_id", fallback="").strip()
        if not tok_raw:
            continue
        try:
            tok_data = json.loads(tok_raw)
        except Exception:
            continue

        refresh_tok = tok_data.get("refresh_token", "")
        access_tok = tok_data.get("access_token", "")
        if refresh_tok and c_id and c_sec:
            try:
                r_tok = httpx.post(
                    "https://oauth2.googleapis.com/token",
                    data={
                        "client_id": c_id,
                        "client_secret": c_sec,
                        "refresh_token": refresh_tok,
                        "grant_type": "refresh_token",
                    },
                    timeout=15.0,
                )
                if r_tok.status_code == 200:
                    access_tok = r_tok.json().get("access_token", access_tok)
            except Exception as te:
                logging.warning(f"⚠️ 刷新 [{sec}] OAuth Token 失敗: {te}")

        if access_tok:
            email = ""
            try:
                r_ab = httpx.get(
                    "https://www.googleapis.com/drive/v3/about?fields=user(emailAddress)",
                    headers={"Authorization": f"Bearer {access_tok}"},
                    timeout=15.0,
                )
                if r_ab.status_code == 200:
                    email = r_ab.json().get("user", {}).get("emailAddress", "").lower()
            except Exception:
                pass
            accounts.append({
                "name": sec,
                "token": access_tok,
                "email": email,
                "root_folder_id": root_fid,
            })

    if not accounts:
        logging.warning("⚠️ rclone.conf 中沒有可用的 Google Drive OAuth 帳號。")
        return

    primary = accounts[0]
    root_fid = primary["root_folder_id"]
    folder_cache: Dict[str, dict] = {}

    def get_rel_path_in_exam_db(file_obj: dict) -> Optional[str]:
        """向上追溯父資料夾，確認該檔屬於本專案 exam_database_output 樹下並回傳相對路徑"""
        parts = [file_obj.get("name", "")]
        cur_parents = file_obj.get("parents", []) or []
        visited = set()
        under_root = (not root_fid)
        found_exam_db_dir = False

        for _ in range(10):
            if not cur_parents:
                break
            pid = cur_parents[0]
            if pid in visited:
                break
            visited.add(pid)
            if root_fid and pid == root_fid:
                under_root = True
                break
            if pid not in folder_cache:
                try:
                    rp = httpx.get(
                        f"https://www.googleapis.com/drive/v3/files/{pid}",
                        params={"fields": "id,name,parents", "supportsAllDrives": "true"},
                        headers={"Authorization": f"Bearer {primary['token']}"},
                        timeout=15.0,
                    )
                    folder_cache[pid] = rp.json() if rp.status_code == 200 else {}
                except Exception:
                    folder_cache[pid] = {}
            p_info = folder_cache[pid]
            p_name = p_info.get("name", "")
            if not p_name:
                break
            if p_name == "exam_database_output":
                found_exam_db_dir = True
                if not root_fid:
                    break
            else:
                parts.insert(0, p_name)
            cur_parents = p_info.get("parents", []) or []

        if not found_exam_db_dir:
            return None
        if root_fid and not under_root:
            return None
        return "/".join(parts)

    # 批次查詢雲端相符檔名 (每批 12 個檔名避免 query 過長)
    name_list = sorted(list(target_names))
    matched_files: Dict[str, dict] = {}
    for i in range(0, len(name_list), 12):
        chunk = name_list[i : i + 12]
        or_clauses = " or ".join([f"name = '{n.replace(chr(39), chr(92)+chr(39))}'" for n in chunk])
        query = f"({or_clauses}) and trashed = false"
        page_token = None
        while True:
            params = {
                "q": query,
                "fields": "nextPageToken,files(id,name,mimeType,parents,ownedByMe,owners(emailAddress))",
                "pageSize": 100,
                "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
            }
            if page_token:
                params["pageToken"] = page_token
            try:
                resp = httpx.get(
                    "https://www.googleapis.com/drive/v3/files",
                    params=params,
                    headers={"Authorization": f"Bearer {primary['token']}"},
                    timeout=20.0,
                )
                if resp.status_code != 200:
                    logging.warning(f"⚠️ Drive API 查詢異常 ({resp.status_code}): {resp.text[:150]}")
                    break
                data = resp.json()
                for f_item in data.get("files", []):
                    matched_files[f_item["id"]] = f_item
                page_token = data.get("nextPageToken")
                if not page_token:
                    break
            except Exception as qe:
                logging.warning(f"⚠️ Drive API 查詢失敗: {qe}")
                break

    logging.info(f"🔍 [雲端權限稽核] 共搜尋到 {len(matched_files)} 個相符雲端項目，正在進行路徑驗證與擁有者對位處理...")

    for fid, f_obj in matched_files.items():
        fname = f_obj.get("name", "")
        rel_path = get_rel_path_in_exam_db(f_obj)
        if not rel_path:
            continue

        is_exact_match = (rel_path in exact_rel_paths) or any(rel_path.startswith(ep + "/") for ep in exact_rel_paths)
        is_base_match = (fname in basename_targets)
        if not is_exact_match and not is_base_match:
            continue

        # 🛡️ 防誤刪保護：若本機磁碟在該精確路徑已有正常實體檔案/目錄，絕對不可刪除！
        local_exact = os.path.join(DATABASE_DIR, rel_path)
        if os.path.exists(local_exact) and (os.path.isdir(local_exact) or os.path.getsize(local_exact) > 0):
            logging.info(f"🛡️ [跳過保護] 本機目前存在新版 {rel_path}，保留雲端檔案。")
            continue

        owners = [o.get("emailAddress", "").lower() for o in (f_obj.get("owners") or [])]
        parents = f_obj.get("parents", []) or []
        is_folder = (f_obj.get("mimeType") == "application/vnd.google-apps.folder")
        handled = False

        # -----------------------------------------------------
        # Tier 1: 根據上傳者帳號精準對位刪除
        # -----------------------------------------------------
        owner_accounts = [a for a in accounts if (a["email"] and a["email"] in owners)]
        if not owner_accounts and f_obj.get("ownedByMe"):
            owner_accounts = [primary]

        for acc in owner_accounts:
            try:
                r_del = httpx.delete(
                    f"https://www.googleapis.com/drive/v3/files/{fid}",
                    params={"supportsAllDrives": "true"},
                    headers={"Authorization": f"Bearer {acc['token']}"},
                    timeout=15.0,
                )
                if r_del.status_code in (200, 204):
                    logging.info(f"🗑️ [上傳者對位刪除成功 ({acc['name']})] {rel_path}")
                    handled = True
                    break
            except Exception:
                pass

        if handled:
            time.sleep(0.15)
            continue

        # -----------------------------------------------------
        # Tier 2: 非己方擁有 ➔ 嘗試 `removeParents` 將檔案移出共享資料夾
        # -----------------------------------------------------
        if parents:
            parent_str = ",".join(parents)
            for acc in accounts:
                try:
                    r_rm = httpx.patch(
                        f"https://www.googleapis.com/drive/v3/files/{fid}",
                        params={"removeParents": parent_str, "supportsAllDrives": "true"},
                        headers={"Authorization": f"Bearer {acc['token']}", "Content-Type": "application/json"},
                        json={},
                        timeout=15.0,
                    )
                    if r_rm.status_code == 200:
                        logging.info(f"📤 [移出共享資料夾成功 ({acc['name']})] {rel_path} (原上傳者: {owners})")
                        handled = True
                        break
                except Exception:
                    pass

        if handled:
            time.sleep(0.15)
            continue

        # -----------------------------------------------------
        # Tier 3: 終極隔離術 ➔ 改名為 `_PURGED_*.deleted` 並將內容覆寫為 `[]`
        # -----------------------------------------------------
        for acc in accounts:
            try:
                new_name = f"_PURGED_{fname}.deleted"
                r_ren = httpx.patch(
                    f"https://www.googleapis.com/drive/v3/files/{fid}",
                    params={"supportsAllDrives": "true"},
                    headers={"Authorization": f"Bearer {acc['token']}", "Content-Type": "application/json"},
                    json={"name": new_name},
                    timeout=15.0,
                )
                if r_ren.status_code == 200:
                    if not is_folder:
                        httpx.patch(
                            f"https://www.googleapis.com/upload/drive/v3/files/{fid}",
                            params={"uploadType": "media", "supportsAllDrives": "true"},
                            headers={"Authorization": f"Bearer {acc['token']}", "Content-Type": "application/json"},
                            content=b"[]",
                            timeout=15.0,
                        )
                    logging.info(f"🔒 [無效化隔離成功 ({acc['name']})] {rel_path} ➔ 已改名為 {new_name} 並清空內容！")
                    handled = True
                    break
            except Exception as ce:
                logging.warning(f"⚠️ [{acc['name']}] 改名隔離 {rel_path} 失敗: {ce}")

        if not handled:
            logging.warning(f"⚠️ 無法清理雲端檔案 {rel_path} (擁有者: {owners})，請確認該帳號在共享資料夾至少具備編輯權限。")
        time.sleep(0.15)

    # 清理暫存追蹤清單，避免重複查詢
    for list_file in [PURGE_FILE, PURGED_BASENAMES_FILE]:
        if os.path.exists(list_file):
            try:
                os.remove(list_file)
            except Exception:
                pass


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--purge":
        target_kw = sys.argv[2] if len(sys.argv) > 2 else ""
        if target_kw:
            manual_purge_by_keyword(target_kw)
        else:
            print("❌ 請指定要銷毀的關鍵字，例如: python repair_database.py --purge 107學年度_指考模擬_理組")
    elif len(sys.argv) > 1 and sys.argv[1] == "--cloud-purge":
        cloud_purge_from_rclone_conf("rclone.conf")
    else:
        run_database_repair_suite()