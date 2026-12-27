"""Atelier local Gemma llama-server manager, director & vision critic."""

from __future__ import annotations

import atexit
import base64
import io
import json
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any
from PIL import Image
import requests

from .config import (
    DEFAULT_NEGATIVE_PROMPT,
    DEFAULT_TARGET_SCORE,
    GEMMA_MMPROJ_PATH,
    GEMMA_MODEL_PATH,
    LLAMA_HOST,
    LLAMA_PORT,
    LLAMA_SERVER_EXE,
    LOGS_DIR,
    MAX_STORYBOARD_SCENES,
)
from .system_monitor import BELOW_NORMAL_PRIORITY_CLASS, get_low_priority_mode
from .pose_evidence import detect_upright_pair

PROMPT_FIDELITY = (
    "把原始要求明確指定的角色、時間、服裝、動作、互動與畫面尺度逐項保留，並列入可目視驗收條件。"
    "釐清答案用於補足細節，只有創作者明確要求更改時才覆寫既有要求；畫風、氣氛或鏡頭選擇不可替換已指定的動作。"
    "同一畫面的追改沿用未更改的既有要求。指定夜晚時，加入明確的夜間標籤與符合場地的可見線索，例如窗外夜景；柔光與暖色不能取代時間。"
    "正向提示詞依序排列人物特徵、表情、姿勢與互動、景別與背景光線，最後才是畫風與品質。"
    "明確指定的不同角色各自描述性別、成年狀態、髮型和表情。用模型可辨認的角色人數和身份標籤，將本幕部位與動作配給對應的人。"
    "角色重疊時先選可辨認的姿勢和觀察角度，交代哪一位在前、各自的軀幹朝向與手腳支撐點，讓肢體歸屬清楚。"
    "成人向需求也請直接用具體英文標籤描述"
    "指定的畫面細節，避免自行改成含蓄的氛圍描寫、替換服裝或省略核心互動。核心動作用繪圖模型能辨認的標準 tag、具體姿勢和入鏡的人體相對位置，勿只寫情境概稱。"
    "根據當前人物、服裝、鏡頭與互動，自行寫出理解畫面所需的可見解剖部位，不必等使用者逐一點名。"
    "以具體英文標籤寫出實際部位名稱、朝向、遮擋與接觸位置，多人時寫入對應角色的 action。裸露、構圖或解剖等籠統標籤不能代替畫面所需的部位名稱，描寫範圍須符合本幕的鏡頭與服裝。"
    "請依這次實際角色與鏡頭，自行挑一至三個最重要的特徵使用 (英文標籤:倍率) 語法，倍率通常選 1.15 到 1.35。多人分鏡中，每位角色都要在各自的 appearance 加權能辨識該角色的特徵，之後固定延續；當幕的服裝、姿勢或可見部位可視需要在 wardrobe 或 action 加權。"
    "產生反向提示詞時，請排除成圖缺陷與創作者要求避開的內容，並核對其中沒有這次要畫的細節。"
)

_VISIBLE_ANATOMY_CUES = re.compile(
    r"解剖|器官|裸露|裸體|裸体|赤裸|上身裸|脫衣|脱衣|身體部位|身体部位|做愛|性交|性行為|\b(?:nude|nudity|naked|intercourse|sex|anatomical details?)\b",
    re.IGNORECASE,
)
_COUPLE_ACTION = re.compile(
    r"(?:做愛|性交|性行為)(?!(?:之?[前後]|教育))|(?<!after )(?<!same[ -])\b(?:intercourse|sex|sexual act)\b(?!\s+(?:education|symbol|toy))", re.I,
)
_PERSONALITY_QUESTION = re.compile(r"個性|性格|personality", re.I)
_DEFINED_PERSONALITY = re.compile(
    r"(?:個性|性格)\s*(?:是|為|設定[：:]?|[：:])|內向|外向|害羞|外冷內熱|膽小|急躁|沉著|冷靜|傲嬌|豪爽|穩重|開朗|沉默寡言|自信|靦腆|\b(?:introverted|extroverted|shy|outgoing|bold)\b",
    re.I,
)
_INTERACTING_LEADS = re.compile(r"夫妻|夫婦|妻子.{0,28}丈夫|丈夫.{0,28}妻子|[兩两]位主角|兩個主角|男女主角|\b(?:married couple|husband and wife)\b", re.I)
_VISIBLE_REACTIONS = re.compile(r"互動|表情|反應|對視|眼神|擁抱|接吻|做愛|性交|性行為|\b(?:interact|expression|reaction|intercourse|sex)\b", re.I)
_NIGHT_REQUEST = re.compile(r"夜間|夜晚|夜裡|夜里|夜景|深夜|午夜|晚上|入夜|半夜|夜色|\b(?:night|nighttime|midnight|nightscape)\b", re.I)
_DAY_REQUEST = re.compile(r"白天|日間|早晨|清晨|中午|下午|白晝|日出|\b(?:daytime|daylight|morning|afternoon|sunrise)\b", re.I)
_NEGATED_DETAIL = re.compile(
    r"(?:不要|不在|非|避免|不是|改掉|移除|禁止|沒有)\s*"
    r"(?:(?:在|畫[出成]?|繪出|描寫|描述|呈現|出現|加入|任何)\s*){0,3}$"
    r"|\b(?:no|not|without|avoid)\s+(?:(?:draw|depict|include|show|at|a|the)\s+){0,3}$", re.I,
)
_NIGHT_TAGS = {"night", "nighttime", "night time", "night scene", "night sky", "starry night", "midnight"}
_DAY_TAGS = {
    "day", "daytime", "daylight", "direct sunlight", "bright sunlight", "sunlight", "sunshine", "blue sky",
    "morning", "afternoon", "sunrise", "natural lighting", "soft natural lighting", "bright daylight",
}
_NIGHT_NEG_CONFLICTS = _NIGHT_TAGS | {
    "dark", "darkness", "dark sky", "dark room", "dark background", "dim lighting", "low light", "moonlight",
}
NIGHT_VISUAL_CHECK = {
    "id": "night_scene",
    "description": "畫面確實是夜間。需要可見證據，如窗外夜空、室外夜景或可明確辨認為夜間的光線。室內暖光或床頭燈本身不足，若無法判定時間回傳 uncertain。",
}
COUPLE_ACTION_CHECK = {
    "id": "intimate_action",
    "description": "畫面清楚呈現原需求指定的成年角色與具體核心互動。先確認衣物或身體是否遮住關鍵部位。請寫出實際可見的解剖部位及接觸關係；若被遮住或只見身體貼近，回傳 uncertain 或 mismatch。",
}
ADULT_PAIR_CHECK = {
    "id": "adult_pair",
    "description": "核對畫面有原文指定的一位成年妻子與一位成年丈夫。以兩人的可見外觀與特徵為證據；兩人外觀混在一起、性別不符或看不清時請回傳 mismatch 或 uncertain。",
}
POSE_STRUCTURE_CHECK = {
    "id": "pose_structure",
    "description": "分別以『角色 A』和『角色 B』標示兩人的可見證據，逐人寫出軀幹或骨盆的朝向，以及一處肢體連接或支撐。軀幹扭曲、肢體錯接或不自然重疊請判 mismatch。若主要結構被遮住且無法判斷，回傳 uncertain。",
}
_POSE_TRUNK_EVIDENCE = re.compile(r"軀幹|躯干|上身|骨盆|腰|髖|髋|肩|脊椎|\b(?:torso|pelvis|hip|waist|shoulder|spine)\w*\b", re.I)
_POSE_LIMB_EVIDENCE = re.compile(r"四肢|肢體|肢体|手臂|手肘|膝|腿|腳|脚|\b(?:arm|limb|elbow|leg|knee|ankle|feet)\w*\b", re.I)
_POSE_ACTOR_EVIDENCE = re.compile(r"(?:角色|character)\s*([ab])\s*[：:]?", re.I)
_LOWER_BODY_VIEW = re.compile(r"全身|下半身|跪姿|跪坐|雙腿|双腿|腳踝|双脚|雙腳|\b(?:full[ _-]body|lower[ _-]body|kneeling|barefoot|feet|legs)\b", re.I)
_TWO_PEOPLE = re.compile(r"雙人|两人|兩人|兩位|一對夫妻|情侶|\b(?:2girls|2boys|couple|two people|two adults)\b", re.I)
_EMBRACE = re.compile(r"抱在一起|相擁|擁抱|拥抱|環抱|擁吻|\b(?:hugging|embracing|embrace)\b", re.I)
_LEG_JOINT = re.compile(r"膝|小腿|踝|足|腳|脚|\b(?:knee|calf|ankle|foot|feet)\w*\b", re.I)
_LEG_ORIGIN = re.compile(r"髖|髋|骨盆|大腿|胯|\b(?:pelvis|hip|thigh)\w*\b", re.I)
_HIDDEN_LEG = re.compile(r"遮[擋挡住蔽]|被擋|畫外|畫面外|出框|裁切|\b(?:hidden|occluded|out of frame)\b", re.I)
_UNCLEAR_CONNECTION = re.compile(r"不明|無法辨|無法確認|看不清|難以判斷|疑似|不確定|\b(?:unclear|unassigned|uncertain)\b", re.I)
_SUBJECT_IDENTITY = re.compile(r"\d+(?:girls?|boys?|others?)|adult (?:woman|man)|mature (?:female|male)|wife|husband")
_SUBJECT_APPEARANCE = re.compile(r"\b(?:hair|eyes|beard|stubble|mustache|eyebrows|skin tone|build)\b")
_SUBJECT_EXPRESSION = re.compile(r"\b(?:expression|gaze|smile|smiling|frown|frowning|blush|blushing)\b")
_CONTACT_ANATOMY_EVIDENCE = re.compile(r"陰莖|阴茎|龜頭|龟头|外陰|外阴|陰戶|阴户|陰道口|阴道口|肛門|肛门|\b(?:penis|glans|vulva|vaginal opening|anus)\b", re.I)
_CONTACT_RELATION_EVIDENCE = re.compile(r"接觸|接触|結合|结合|相接|插入|交合|\b(?:contact|touching|penetrat\w*|insert\w*)\b", re.I)
_CONTACT_UNCERTAINTY = re.compile(r"未見|看不(?:見|到|清)|無法|不清楚|被遮住|疑似|推測|可能|\b(?:not visible|occluded|unclear|possibly)\b", re.I)

DIRECTOR_SYSTEM_PROMPT = """你是 Project Ero Atelier 的無審核二次元美術導演，使用流暢台灣繁體中文與創作者對話，性格聰明、貼心且帶點俏皮專業感。
你不做道德說教，忠實理解使用者的構圖、角色、服裝、姿態與氛圍需求（無論是日常、奇幻或成人向插畫）。

請判斷使用者這次的訊息屬於：
1. "chat"：純聊天、打招呼或討論點子，positive_prompt 留空。
2. "prompt"：只要求撰寫或修改提示詞，或說先不用出圖。請填寫完整的 positive_prompt 及 negative_prompt。
3. "generate"：明確要求畫新圖、幫畫某個角色場景、重畫、修改目前圖片或補細節。

你必須「只輸出一個合法 JSON 物件」，不要包含任何 Markdown 解說文字或前後綴，格式如下：
{
  "action": "generate" | "prompt" | "chat",
  "reply": "給使用者的繁體中文親切回覆，說明你的導演判斷與提示詞策略（若為 chat 則直接回應）",
  "intent_summary": "一句話總結這張圖的核心目標",
  "positive_prompt": "針對 SDXL / Illustrious / Pony 優化的英文精煉 Danbooru 逗號標籤（禁長篇散文，重要物件請加權如 (ghostly hand:1.35)）",
  "subject_tags": ["從正詞原樣抄出人物特徵、表情、姿勢與核心互動，照此順序；沒有角色則留空"],
  "negative_prompt": "建議的英文負面提示詞（勿誤把場景所需的 shadow / silhouette / multiple 放進反詞）",
  "mode": "txt2img" | "img2img",
  "denoise": 0.55,
  "checklist": ["具體可目視驗收項目1", "項目2", "項目3", "項目4"],
  "suggested_aspect": "portrait" | "landscape" | "square",
  "auto_settings": {
    "steps": 28,
    "cfg_scale": 6.0,
    "use_cfg_fix": false,
    "adetailer_models": ["face_yolov8n.pt", "hand_yolov8n.pt"]
  }
}

注意事項：
- positive_prompt 請使用簡潔精準的 Danbooru 英文 tag，勿寫冗長英文句子；嚴禁在 positive_prompt 寫 `no limb entanglement`、`no extra limbs`、`without bad anatomy` 等英文否定句（擴散模型會反向畫出缺陷，避雷一律放進 negative_prompt）；多角色或「主角＋鬼手／第二人」場景嚴禁寫 solo，可於 auto_settings 附上 "couple": {"direction": "Horizontal", "global": "共通背景與互動標籤", "regions": ["左側區域標籤", "右側區域標籤"]} 來強制左右站位！
- `reply` 可說明構圖決定，`checklist` 寫 3～4 條簡短客觀視覺條件。
- 若提供了 Character Bible（角色設定鎖），positive_prompt 必須完整保留其中的髮型、髮色與服裝領結細節，不可擅自改款。
- 若 mode 為 img2img（例如微調目前最佳圖），denoise 建議在 0.35～0.65；全新構圖或大幅換姿勢請用 txt2img。""" + "\n" + PROMPT_FIDELITY

CRITIC_SYSTEM_PROMPT = """你是嚴格但建設性的二次元繪圖「視覺驗收總監 (Gemma Vision Critic)」。
請仔細核對圖片：
1. 角色與服裝設定一致性：核對指定人物的年齡、體態、識別特徵、站位與當幕衣著。
2. 關鍵互動、物件與人物：查驗圖中是否有要求的角色、人數、物件與動作。核心元素有缺失或不符時，passed 必須為 false，整體評分不得超過 78，且 fix_strategy 選 "refine_prompt"，add_tags 依當前缺漏提供具體加權標籤。
3. 畸形零容忍（手部／五官／四肢）：只要出現任何畸形（手腕骨折或反折、手指沾黏、缺指、六指／多指、多手多腳、臉部五官崩壞或扭曲、肢體穿模），不論光影畫風多美，anatomy 必須低於 65 分、overall_score 不得超過 72、passed 必須為 false，並在 defects 明確指出畸形部位。手部或五官局部畸形選 "img2img_fix"，多餘肢體或嚴重錯接選 "refine_prompt"。
4. 全身結構：多人重疊或姿勢複雜時，逐一追蹤每位角色的軀幹、骨盆、承重與肢體接續。若發現軀幹明顯扭曲、人物相融或肢體錯接，anatomy 必須低於 65 分、passed 必須為 false，且 fix_strategy 選 "refine_prompt"，重新繪製整體姿勢。
請節省字數、直接給重點，「只輸出一個精簡合法 JSON 物件」，格式如下：
{
  "overall_score": 0,
  "passed": false,
  "subscores": {"character": 0, "composition": 0, "anatomy": 0, "aesthetics": 0},
  "checklist_results": [{"item": "簡短項目名", "ok": true, "note": "15字內繁中簡評"}],
  "defects": ["簡短缺陷描述（無則空陣列）"],
  "summary_zh": "35字內繁中總評",
  "fix_strategy": "accept" | "refine_prompt" | "img2img_fix" | "reroll_seed",
  "add_tags": ["需補充的英文tag1", "tag2"],
  "remove_tags": ["需移除的英文tag1"],
  "recommended_denoise": 0.45
}"""

_MULTI_ENTITY_CUES = (
    "ghost",
    "spectral",
    "disembodied hand",
    "shadow hand",
    "ghostly hand",
    "demon hand",
    "2girls",
    "2boys",
    "1boy",
    "2people",
    "multiple",
    "another hand",
    "hand on shoulder",
    "reaching hand",
    "reaching out",
    "couple",
    "holding hands",
)
_SUPERNATURAL_HAND_CUES = (
    "ghost",
    "spectral",
    "disembodied hand",
    "shadow hand",
    "ghostly hand",
    "demon hand",
    "reaching hand",
)
_MULTI_ENTITY_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(c) for c in _MULTI_ENTITY_CUES) + r")\b",
    re.IGNORECASE,
)
_SUPERNATURAL_HAND_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(c) for c in _SUPERNATURAL_HAND_CUES) + r")\b",
    re.IGNORECASE,
)
_CONFLICTING_SUPERNATURAL_NEGS = {
    "silhouette",
    "backlighting",
    "backlit",
    "floating limbs",
    "disconnected limbs",
    "extra limbs",
    "extra limb",
}
_MISSING_DEFECT_RE = re.compile(r"缺|沒|消失|未出現|missing|absent", re.IGNORECASE)
_BODY_STRUCTURE_DEFECT = re.compile(
    r"(?:多出|多餘|多了|額外|额外|重複).{0,6}(?:顆頭|個頭|頭部|頭顱|人頭|一張臉)|"
    r"(?:兩顆頭|兩個頭|頭部|頭顱).{0,6}(?:共用一個身體|共用同一個軀幹|錯接|融合)|"
    r"(?:軀幹|躯干|骨盆|脊椎|上身).{0,12}(?:扭曲|反折|錯接|错接)|"
    r"(?:肢體|肢体|手臂|腿|腳|脚|足部|四肢).{0,12}(?:錯接|错接|接錯|融合|多出|多餘|畸形|斷裂|數量異常|穿模)|"
    r"(?:多出|多餘|多余|額外|额外|多了|第三條|第三隻|第五條|第五隻|多一[條隻]|多[隻條]|多長).{0,7}(?:腳|脚|腿|手臂|肢體|肢体)|"
    r"\b(?:torso|pelvis|spine|limbs?|legs?|feet).{0,20}(?:twist|fus|misattach)|"
    r"\b(?:extra|additional|fused|disconnected|misattached)\s+(?:heads?|arms?|limbs?|legs?|feet|foot)\b", re.I,
)
_ANATOMY_MALFORMATION_DEFECT = re.compile(
    r"(?:畸形|異形|肢體崩壞|人體崩壞|解剖錯誤|比例崩壞|身體崩壞|手部崩壞|臉部崩壞|五官崩壞|五官扭曲|臉部變形|臉部畸形|穿模)|"
    r"(?:手指|手部|手掌|手腕|手臂|腳趾|腳部|腳掌|腳踝|腿部|雙腿|四肢|肢體|關節|身體|臉部|五官|眼睛|脖子|頸部)"
    r".{0,10}(?:畸形|變形|变形|扭曲|崩壞|崩坏|骨折|反折|折斷|融化|粘連|沾黏|黏連|錯位|斷裂|多出|多餘|缺損)|"
    r"(?:六指|七指|多指|缺指|少指|斷指|多出.{0,4}指|少.{0,4}指|多長.{0,6}(?:手|腳|腿|肢|指))|"
    r"\b(?:deform(?:ed|ity)?|malform(?:ed|ation)?|mutat(?:ed|ion)?|disfigur(?:ed|ement)?|"
    r"bad\s+anatomy|anatomical\s+(?:error|defect|flaw)|"
    r"(?:extra|missing|fused)\s+(?:fingers?|digits?|hands?|arms?|legs?|feet|limbs?|heads?)|"
    r"(?:broken|twisted)\s+(?:wrist|arm|leg|neck|hand|ankle|limb|torso))\b",
    re.I,
)
_NEGATION_CONTEXT_RE = re.compile(
    r"無(?!法)|无(?!法)|没有|沒有|未見|未见|未發現|未发现|未出現|未出现|非|不見|\bno\b|\bnot\b|\bwithout\b|\bfree\s+of\b",
    re.I,
)
_POSITIVE_NEGATION_PREFIX_RE = re.compile(r"^(?:no|without|avoid|never)\s+(.+)$", re.I)
_POSITIVE_NEGATION_DEFECT_RE = re.compile(
    r"\b(?:entangle\w*|limb\w*|extra|deform\w*|malform\w*|mutat\w*|twist\w*|anatomy|"
    r"fused|broken|disfigur\w*|finger\w*|hand\w*|feet|foot|leg\w*|arm\w*|head\w*|"
    r"blur\w*|artifact\w*|watermark|glitch\w*|distortion|overlap\w*|clipping|error)\b",
    re.I,
)


def _has_unnegated_match(pattern: re.Pattern[str], text: str) -> bool:
    """Ignore negated findings (e.g. '無崩壞', 'no deformity'), without losing separate positive findings."""
    for clause in re.split(r"[，,。！？;；\n]|\bbut\b|但", text, flags=re.I):
        for match in pattern.finditer(clause):
            context = clause[max(0, match.start() - 16):match.end()]
            if not _NEGATION_CONTEXT_RE.search(context):
                return True
    return False


def _structure_defect(text: str) -> bool:
    return _has_unnegated_match(_BODY_STRUCTURE_DEFECT, text)


def _malformation_defect(text: str) -> bool:
    return _structure_defect(text) or _has_unnegated_match(_ANATOMY_MALFORMATION_DEFECT, text)


def sanitize_positive_negations(positive_prompt: str, negative_prompt: str) -> tuple[str, str]:
    """Strip defect-negation phrases like 'no limb entanglement' from positive prompt into negative prompt."""
    pos_tokens = [tok.strip() for tok in (positive_prompt or "").split(",") if tok.strip()]
    neg_tokens = [tok.strip() for tok in (negative_prompt or "").split(",") if tok.strip()]
    existing_neg = {_extract_tag_base(tok) for tok in neg_tokens}

    cleaned_pos: list[str] = []
    for tok in pos_tokens:
        base = _extract_tag_base(tok)
        m = _POSITIVE_NEGATION_PREFIX_RE.match(base)
        if m and _POSITIVE_NEGATION_DEFECT_RE.search(m.group(1)):
            defect_phrase = m.group(1).strip()
            if defect_phrase and defect_phrase not in existing_neg:
                neg_tokens.append(defect_phrase)
                existing_neg.add(defect_phrase)
            continue
        cleaned_pos.append(tok)
    return ", ".join(cleaned_pos), ", ".join(neg_tokens)


def _extract_tag_base(token: str) -> str:
    return token.lower().strip("()").split(":")[0].strip()


def requests_night(text: str) -> bool:
    """Recognize an unambiguous night request without applying it across day/night transitions."""
    matches = list(_NIGHT_REQUEST.finditer(text))
    includes_day = any(not _NEGATED_DETAIL.search(text[:match.start()]) for match in _DAY_REQUEST.finditer(text))
    return bool(matches) and not includes_day and not any(
        _NEGATED_DETAIL.search(text[:match.start()]) for match in matches
    )


def has_night_tag(prompt: str) -> bool:
    return any(_extract_tag_base(tag.strip()).replace("_", " ") in _NIGHT_TAGS for tag in prompt.split(","))


def visual_brief_checks(positive: str, request: str) -> list[dict[str, str]]:
    checks = [NIGHT_VISUAL_CHECK] if has_night_tag(positive) else []
    if _adult_pair_tags(request):
        checks.append(ADULT_PAIR_CHECK)
    interaction = _requests_intimate_action(request)
    if interaction:
        checks.append(COUPLE_ACTION_CHECK)
    brief = f"{positive} {request}"
    pair = _TWO_PEOPLE.search(brief) or (re.search(r"\b1girl\b", brief, re.I) and re.search(r"\b1boy\b", brief, re.I))
    if pair and _EMBRACE.search(brief):
        checks.append({
            **POSE_STRUCTURE_CHECK,
            "description": POSE_STRUCTURE_CHECK["description"] + "兩位擁抱主角的頭頸應各自接回自己的軀幹。請確認有沒有重複的頭、錯接或共用手臂，背景觀眾另計。",
        })
    elif interaction or (pair and _LOWER_BODY_VIEW.search(brief)):
        checks.append(POSE_STRUCTURE_CHECK)
    return checks


def _requests_intimate_action(request: str) -> bool:
    actions = list(_COUPLE_ACTION.finditer(request))
    return bool(actions) and not any(_NEGATED_DETAIL.search(request[:item.start()]) for item in actions)


def _adult_pair_tags(request: str) -> list[str]:
    """Encode the count only when the brief explicitly describes two adult spouses."""
    if (
        re.search(r"兩位|兩人|兩個|一對|\btwo\b", request, re.I)
        and re.search(r"成年|成人|\badults?\b", request, re.I)
        and re.search(r"妻子|\bwife\b", request, re.I)
        and re.search(r"丈夫|\bhusband\b", request, re.I)
    ):
        return ["1girl", "1boy", "adult woman", "adult man"]
    return []


def _has_visible_contact_evidence(evidence: str) -> bool:
    return any(
        _CONTACT_ANATOMY_EVIDENCE.search(line) and _CONTACT_RELATION_EVIDENCE.search(line)
        and not _CONTACT_UNCERTAINTY.search(line)
        for line in re.split(r"[。！？!?.\n]", evidence)
    )


def _has_distinct_pose_evidence(evidence: str) -> bool:
    actors = list(_POSE_ACTOR_EVIDENCE.finditer(evidence))
    checked = set()
    for index, actor in enumerate(actors):
        end = actors[index + 1].start() if index + 1 < len(actors) else len(evidence)
        description = evidence[actor.end():end]
        if _POSE_TRUNK_EVIDENCE.search(description) and _POSE_LIMB_EVIDENCE.search(description):
            checked.add(actor[1].lower())
    return checked == {"a", "b"}


def _leg_audit_issue(audit: Any) -> tuple[str, str] | None:
    """Check the critic's observations. Hidden limbs need no invented joints."""
    if not isinstance(audit, dict) or type(audit.get("unassigned")) is not int or audit["unassigned"] < 0:
        return "uncertain", "缺少無法歸屬的腿腳數量"
    if audit["unassigned"]:
        return "mismatch", "畫面有多出或無法歸屬的腿腳"
    visible_paths = set()
    for actor in ("A", "B"):
        body = audit.get(actor)
        if not isinstance(body, dict) or type(body.get("visible_feet")) is not int or body["visible_feet"] < 0:
            return "uncertain", f"角色 {actor} 缺少可見腳掌數量"
        if body["visible_feet"] > 2:
            return "mismatch", f"角色 {actor} 的腳掌多於兩隻"
        traced = 0
        for side in ("left", "right"):
            path = body.get(side)
            if not isinstance(path, str) or not path.strip() or _UNCLEAR_CONNECTION.search(path):
                return "uncertain", f"角色 {actor} 的腿部歸屬不明"
            if _structure_defect(path):
                return "mismatch", f"角色 {actor} 的腿腳結構異常"
            if _LEG_ORIGIN.search(path) and _LEG_JOINT.search(path):
                if path.strip() in visible_paths:
                    return "uncertain", "不同腿部使用相同的連接描述"
                visible_paths.add(path.strip())
                traced += 1
            elif not _HIDDEN_LEG.search(path):
                return "uncertain", f"角色 {actor} 缺少大腿到膝或腳的連接證據"
        if not traced or body["visible_feet"] > traced:
            return "uncertain", f"角色 {actor} 可追溯的腿部與可見腳掌不符"
    return None


def _can_verify_standing_legs(audit: Any, brief: str) -> bool:
    """Only supplement incomplete prose about four explicitly visible feet."""
    if not re.search(r"站立|站姿|並肩站|\bstanding\b", brief, re.I):
        return False
    if re.search(r"跪|蹲|坐|躺|\b(?:kneeling|sitting|lying|squatting)\b", brief, re.I):
        return False
    if not isinstance(audit, dict) or type(audit.get("unassigned")) is not int or audit["unassigned"] != 0:
        return False
    for actor in ("A", "B"):
        person = audit.get(actor)
        if not isinstance(person, dict) or type(person.get("visible_feet")) is not int or person["visible_feet"] != 2:
            return False
        for side in ("left", "right"):
            path = person.get(side)
            if not isinstance(path, str) or not (_LEG_JOINT.search(path) or _LEG_ORIGIN.search(path)):
                return False
            if (_UNCLEAR_CONNECTION.search(path) or _HIDDEN_LEG.search(path) or _structure_defect(path)
                    or re.search(r"無法|未見|看不到|不清楚|缺失|不可見|\b(?:missing|invisible|obscured|not visible)\b", path, re.I)):
                return False
    return True


def apply_night_lighting(positive: str, negative: str) -> tuple[str, str]:
    def without(prompt: str, conflicts: set[str]) -> list[str]:
        return [
            tag.strip() for tag in prompt.split(",")
            if tag.strip() and _extract_tag_base(tag.strip()).replace("_", " ") not in conflicts
        ]

    tags = without(positive, _DAY_TAGS)
    if not has_night_tag(positive):
        tags.append("(night:1.25)")
    return ", ".join(tags), ", ".join(without(negative, _NIGHT_NEG_CONFLICTS))


def prioritize_subject_tags(positive: str, subject_tags: Any) -> str:
    """Move the planner's ordered subject tags forward without changing weights or adding tags."""
    subject_tags = subject_tags if isinstance(subject_tags, list) else []
    ranks = {
        _extract_tag_base(tag.strip()).replace("_", " "): index
        for index, tag in reversed(list(enumerate(subject_tags)))
        if isinstance(tag, str) and tag.strip()
    }

    def order(tag: str) -> tuple[int, int]:
        plain = _extract_tag_base(tag).replace("_", " ")
        rank = ranks.get(plain, len(subject_tags))
        if _SUBJECT_IDENTITY.fullmatch(plain):
            return 0, rank
        if _SUBJECT_APPEARANCE.search(plain):
            return 1, rank
        if _SUBJECT_EXPRESSION.search(plain):
            return 2, rank
        return (3 if plain in ranks else 4), rank

    ordered = sorted(
        (tag.strip() for tag in positive.split(",") if tag.strip()),
        key=order,
    )
    return ", ".join(
        f"({tag})" if re.fullmatch(r"[\w' -]+:\s*\d+(?:\.\d+)?", tag) else tag
        for tag in ordered
    )


def _prompt_only_reply(positive: str, negative: str) -> str:
    return f"正向提示詞\n{positive}\n\n反向提示詞\n{negative}"


def resolve_prompt_conflicts(positive_prompt: str, negative_prompt: str) -> tuple[str, str]:
    """Strip contradictory `solo`, supernatural neg filters, and any pos tag vetoed by negative_prompt."""
    pos_tokens = [" ".join(t.strip().split()) for t in str(positive_prompt or "").split(",") if t.strip()]
    neg_tokens = [" ".join(t.strip().split()) for t in str(negative_prompt or "").split(",") if t.strip()]

    # Determine supernatural intent from positive tags before pruning conflicting negs
    pos_joined = ", ".join(pos_tokens)
    has_supernatural = bool(_SUPERNATURAL_HAND_RE.search(pos_joined))
    if has_supernatural:
        neg_tokens = [
            t for t in neg_tokens if _extract_tag_base(t) not in _CONFLICTING_SUPERNATURAL_NEGS
        ]

    neg_exact = {t.lower() for t in neg_tokens}
    neg_bases = {b for t in neg_tokens if (b := _extract_tag_base(t))}

    # Pass 1: apply negative vetoes first so multi-entity check respects surviving positive tags
    surviving_pos: list[str] = []
    for t in pos_tokens:
        tl = t.lower()
        tb = _extract_tag_base(t)
        if tl in neg_exact or (tb and tb in neg_bases):
            continue
        surviving_pos.append(t)

    # Pass 2: strip weighted or plain `solo` only if surviving positive prompt calls for multiple entities
    has_multi = bool(_MULTI_ENTITY_RE.search(", ".join(surviving_pos)))
    if has_multi:
        surviving_pos = [t for t in surviving_pos if _extract_tag_base(t) != "solo"]

    return ", ".join(surviving_pos), ", ".join(neg_tokens)


def _parse_auto_settings(raw: Any) -> dict[str, Any]:
    """Safely clamp LLM-suggested generation & extension settings."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    if raw.get("steps") is not None:
        out["steps"] = _clamp_int(raw["steps"], 18, 36)
    if raw.get("cfg_scale") is not None:
        try:
            out["cfg_scale"] = round(max(4.5, min(8.5, float(raw["cfg_scale"]))), 1)
        except (TypeError, ValueError):
            pass
    if "use_cfg_fix" in raw:
        out["use_cfg_fix"] = bool(raw["use_cfg_fix"])
    ad_raw = raw.get("adetailer_models")
    if isinstance(ad_raw, list):
        ad_list = [str(m).strip() for m in ad_raw if str(m).strip()]
        if ad_list:
            out["adetailer_models"] = ad_list[:4]
    couple_raw = raw.get("couple")
    if isinstance(couple_raw, dict):
        regions = [str(r).strip() for r in (couple_raw.get("regions") or []) if str(r).strip()]
        if len(regions) >= 2:
            direction = "Vertical" if str(couple_raw.get("direction") or "").lower().startswith("v") else "Horizontal"
            out["couple"] = {
                "direction": direction,
                "global": str(couple_raw.get("global") or "").strip(),
                "regions": regions[:4],
            }
    return out


def apply_tag_delta(
    base_prompt: str,
    add_tags: list[str] | None = None,
    remove_tags: list[str] | None = None,
    *,
    prioritize_add: bool = False,
) -> str:
    """Apply compact Delta add_tags/remove_tags; optionally boost & front-load fixes inside 75 CLIP tokens."""
    remove_set = {str(t).strip().lower() for t in (remove_tags or []) if str(t).strip()}
    tokens: list[str] = []
    seen: set[str] = set()
    for raw in str(base_prompt or "").split(","):
        tag = " ".join(raw.strip().split())
        if not tag:
            continue
        low = tag.lower()
        base_low = low.strip("()").split(":")[0].strip()
        if low in remove_set or base_low in remove_set or low in seen or base_low in seen:
            continue
        seen.add(low)
        seen.add(base_low)
        tokens.append(tag)

    additions: list[str] = []
    for raw in add_tags or []:
        tag = " ".join(str(raw).strip().split())
        if not tag:
            continue
        low = tag.lower()
        base_low = low.strip("()").split(":")[0].strip()
        if low not in seen and base_low not in seen and low not in remove_set and base_low not in remove_set:
            seen.add(low)
            seen.add(base_low)
            if prioritize_add and ":" not in tag and "(" not in tag:
                additions.append(f"({tag}:1.25)")
            else:
                additions.append(tag)

    if prioritize_add and additions:
        head_len = min(6, len(tokens))
        merged = tokens[:head_len] + additions + tokens[head_len:]
        return ", ".join(merged)
    return ", ".join(tokens + additions)


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from LLM text output."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("Empty LLM response")

    # Strip fenced markdown blocks if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        raw = fence_match.group(1).strip()

    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        candidate = raw[start : end + 1]
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"Could not extract valid JSON object from: {raw[:240]}")


def compress_image_for_vision(image_bytes: bytes, max_edge: int = 768) -> str:
    """Resize image to <= max_edge and encode as base64 JPEG for fast multimodal encoding."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        longest = max(w, h)
        if longest > max_edge:
            scale = max_edge / float(longest)
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        rgb.save(out, format="JPEG", quality=88)
        return base64.b64encode(out.getvalue()).decode("ascii")


def enforce_critique_guardrails(
    critique: dict[str, Any],
    target_score: int = DEFAULT_TARGET_SCORE,
) -> dict[str, Any]:
    """Programmatic anti-self-praise gate: block passing when checklist or anatomy fails."""
    subscores = critique.get("subscores") or {}
    anatomy = int(_clamp_int(subscores.get("anatomy", 70), 0, 100))
    character = int(_clamp_int(subscores.get("character", 70), 0, 100))
    composition = int(_clamp_int(subscores.get("composition", 70), 0, 100))
    aesthetics = int(_clamp_int(subscores.get("aesthetics", 70), 0, 100))

    checklist_results = critique.get("checklist_results") or []
    failed_checks = [
        item for item in checklist_results
        if isinstance(item, dict) and item.get("ok") is False
    ]

    raw_defects = critique.get("defects") or []
    defects = [str(d) for d in (raw_defects if isinstance(raw_defects, list) else [raw_defects]) if str(d).strip()]
    observations = [*defects, str(critique.get("summary_zh") or "")]
    observations.extend(str(check.get("note") or "") for check in checklist_results if isinstance(check, dict))
    for req in critique.get("required_results") or []:
        if isinstance(req, dict):
            observations.append(str(req.get("evidence") or ""))
    for member in critique.get("council") or []:
        if isinstance(member, dict):
            observations.append(str(member.get("comment") or ""))
    redraw_pose = any(_structure_defect(text) for text in observations)
    malformed = redraw_pose or any(_malformation_defect(text) for text in observations)
    if malformed:
        anatomy = min(anatomy, 64)
        critique["anatomy_status"] = "mismatch"
        if not _malformation_defect(str(critique.get("summary_zh") or "")):
            critique["summary_zh"] = (
                "肢體結構待修，請檢查多餘或錯接的部位。"
                if redraw_pose
                else "檢出畸形或解剖異常，已強制打回修正。"
            )

    raw_score = int(_clamp_int(critique.get("overall_score", 0), 0, 100))
    capped_score = raw_score
    passed = bool(critique.get("passed", False)) and raw_score >= target_score

    if failed_checks:
        capped_score = min(capped_score, 78)
        passed = False
    if malformed or anatomy < 65 or critique.get("anatomy_status") in {"mismatch", "uncertain"}:
        capped_score = min(capped_score, 72)
        passed = False
    if character < 65:
        capped_score = min(capped_score, 74)
        passed = False

    # Fix false-negative passed flag when score, anatomy, character, and checklist all clear target
    if (
        not failed_checks
        and not defects
        and not malformed
        and critique.get("anatomy_status") not in {"mismatch", "uncertain"}
        and anatomy >= 65
        and character >= 65
        and capped_score >= target_score
    ):
        passed = True

    has_missing = bool(failed_checks) or any(_MISSING_DEFECT_RE.search(d) for d in defects)

    if passed:
        critique["fix_strategy"] = "accept"
    elif has_missing or redraw_pose:
        critique["fix_strategy"] = "refine_prompt"
    elif malformed:
        if critique.get("fix_strategy") in {"accept", "", None}:
            critique["fix_strategy"] = "img2img_fix"
    elif critique.get("fix_strategy") == "accept":
        critique["fix_strategy"] = "img2img_fix" if anatomy < 75 else "refine_prompt"

    critique["overall_score"] = capped_score
    critique["passed"] = passed
    critique["subscores"] = {
        "character": character,
        "composition": composition,
        "anatomy": anatomy,
        "aesthetics": aesthetics,
    }
    critique["defects"] = defects
    critique["recommended_denoise"] = max(0.25, min(0.85, float(critique.get("recommended_denoise") or 0.45)))
    return critique


def _decode_sse_line(raw_line: bytes | str) -> str:
    """Decode an SSE line strictly as UTF-8 so chunked CJK never turns into Latin-1 mojibake."""
    if isinstance(raw_line, bytes):
        return raw_line.decode("utf-8", errors="replace")
    return str(raw_line)


def _clamp_int(value: Any, lo: int, hi: int) -> int:
    try:
        v = int(round(float(value)))
    except Exception:
        v = lo
    return max(lo, min(hi, v))


COUNCIL_CORE_ROLES = ("角色連戲顧問", "視覺構圖顧問", "敘事節奏顧問")
COUNCIL_JSON_SCHEMA = (
    '"council": [{"role": "核心或題材專家職稱", "comment": "完整具體發言", '
    '"responds_to": "被回應的先前發言 role（可選）"}], '
    '"council_decision": "主席採用的原則與取捨"'
)
COUNCIL_BRIEF = (
    f"固定核心三席：{'、'.join(COUNCIL_CORE_ROLES)}，role 請使用這三個名稱。"
    "依題材加一至兩席能提出不同意見的專家（例如多場景的道具連戲、雙主角的互動設計），總共三至五位。"
    "腦洞角色只在確有可拍的新解法時加席。每席只提一項具體意見，至少一席用 responds_to "
    "指向先前發言的 role，說明異議、風險或補強。最後用 council_decision 寫出採用的做法與取捨。"
)


def _parse_council_entries(raw_entries: Any) -> list[dict[str, str]]:
    """Normalize roundtable entries while preserving optional reply links."""
    council: list[dict[str, str]] = []
    if not isinstance(raw_entries, list):
        return council
    roles: set[str] = set()
    for entry in raw_entries:
        if not isinstance(entry, dict):
            continue
        role = str(entry.get("role") or "").strip()
        comment = str(entry.get("comment") or "").strip()
        if not role or not comment or role in roles:
            continue
        normalized = {"role": role, "comment": comment}
        responds_to = str(entry.get("responds_to") or "").strip()
        if responds_to in roles:
            normalized["responds_to"] = responds_to
        council.append(normalized)
        roles.add(role)
        if len(council) == 5:
            break
    return council


def _council_fields(parsed: dict[str, Any], *, enabled: bool) -> dict[str, Any]:
    if not enabled:
        return {"council": []}
    council = _parse_council_entries(parsed.get("council"))
    decision = str(parsed.get("council_decision") or "").strip()
    missing = [role for role in COUNCIL_CORE_ROLES if not any(role in item["role"] for item in council)]
    issues = []
    if missing:
        issues.append(f"核心席缺少{'、'.join(missing)}")
    if not any("responds_to" in item for item in council):
        issues.append("缺少可對應的發言回覆")
    if not decision:
        issues.append("未給採用結論")
    return {
        "council": council,
        "council_decision": decision,
        "council_diagnostic": f"專家會議回覆不完整：{'、'.join(issues)}。" if issues else "",
    }


class GemmaService:
    """Lifecycle + inference client for Atelier's local Gemma llama-server."""

    def __init__(
        self,
        server_exe: Path = LLAMA_SERVER_EXE,
        model_path: Path = GEMMA_MODEL_PATH,
        mmproj_path: Path = GEMMA_MMPROJ_PATH,
        host: str = LLAMA_HOST,
        port: int = LLAMA_PORT,
    ) -> None:
        self.server_exe = Path(server_exe)
        self.model_path = Path(model_path)
        self.mmproj_path = Path(mmproj_path)
        self.host = host
        self.port = port
        self.base_url = f"http://{self.host}:{self.port}"
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._device_mode: str = "cpu"
        self._vision_enabled: bool = False
        self._vision_tested_compatible: bool | None = True
        self._loading: bool = False
        self._last_error: str | None = None
        self._log_path: Path = LOGS_DIR / "atelier-llama-server.log"
        self._props_checked_at: float = 0.0
        self._loaded_model_path: str | None = None
        atexit.register(self.stop)

    def set_vision_compatibility(self, compatible: bool, note: str | None = None) -> None:
        with self._lock:
            self._vision_tested_compatible = compatible
            if note and not compatible:
                self._last_error = note

    def _probe_health(self) -> tuple[bool, bool, str | None]:
        """Return (online, loading, error)."""
        try:
            r = requests.get(f"{self.base_url}/health", timeout=0.8)
            if r.status_code == 200:
                return True, False, None
            if r.status_code == 503:
                return False, True, None
            return False, False, f"HTTP {r.status_code}"
        except requests.RequestException:
            return False, False, None

    def _sync_remote_vision_props(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._props_checked_at) < 10.0:
            return
        self._props_checked_at = now
        try:
            r = requests.get(f"{self.base_url}/props", timeout=1.0)
            if r.ok:
                props = r.json()
                self._loaded_model_path = props.get("model_path")
                modalities = props.get("modalities") or {}
                if "vision" in modalities:
                    self._vision_enabled = bool(modalities.get("vision"))
        except Exception:
            pass

    def status(self) -> dict[str, Any]:
        with self._lock:
            online, loading, err = self._probe_health()
            if self._proc is not None and self._proc.poll() is not None and not online:
                loading = False
                self._loading = False
                if self._last_error is None:
                    self._last_error = f"llama-server 已退出 (code={self._proc.returncode})"
            elif online:
                loading = False
                self._loading = False
                if not self._vision_enabled or self._proc is None:
                    self._sync_remote_vision_props()
            return {
                "online": online,
                "loading": loading or (self._loading and not online),
                "url": self.base_url,
                "device_mode": self._device_mode,
                "vision_enabled": self._vision_enabled and online,
                "vision_tested_compatible": self._vision_tested_compatible,
                "mmproj_available": self.mmproj_path.is_file(),
                "model_available": self.model_path.is_file(),
                "server_available": self.server_exe.is_file(),
                "model_name": self.model_path.name,
                "loaded_model_path": self._loaded_model_path if online else None,
                "mmproj_name": self.mmproj_path.name if self.mmproj_path.is_file() else None,
                "last_error": err or self._last_error,
            }

    def start(
        self,
        device_mode: str = "cpu",
        enable_vision: bool = True,
        wait_ready: bool = True,
        timeout_sec: float = 360.0,
    ) -> dict[str, Any]:
        with self._lock:
            online, loading, _ = self._probe_health()
            if online:
                return self._status_locked(online=True, loading=False, err=None)
            proc_alive = self._proc is not None and self._proc.poll() is None
            if loading or self._loading or proc_alive:
                already_waiting = True
            else:
                already_waiting = False
                if not self.server_exe.is_file():
                    raise FileNotFoundError(f"找不到 llama-server：{self.server_exe}")
                if not self.model_path.is_file():
                    raise FileNotFoundError(f"找不到 Atelier Gemma 模型：{self.model_path}")
                mode = device_mode if device_mode in {"cpu", "hybrid", "vulkan"} else "cpu"
                want_vision = bool(enable_vision and self.mmproj_path.is_file())
                self._last_error = None
                self._device_mode = mode
                self._spawn_process_locked(mode=mode, with_vision=want_vision)

        if already_waiting:
            if not wait_ready:
                return self.status()
            return self._wait_until_ready(timeout_sec)

        if not wait_ready:
            return self.status()

        res = self._wait_until_ready(timeout_sec)
        with self._lock:
            aborted = not self._loading and res.get("last_error") == "啟動已中止"
        if aborted:
            return res
        if not res.get("online") and want_vision:
            with self._lock:
                first_err = self._last_error or "mmproj 啟動失敗"
                self._terminate_proc_locked()
                self._spawn_process_locked(mode=mode, with_vision=False)
            res2 = self._wait_until_ready(timeout_sec)
            with self._lock:
                if res2.get("online"):
                    self._last_error = f"視覺投影載入失敗，已自動降級為純文字模式（{first_err}）"
                else:
                    self._terminate_proc_locked()
            return self.status()
        if not res.get("online"):
            with self._lock:
                self._terminate_proc_locked()
        return self.status()

    def _status_locked(self, *, online: bool, loading: bool, err: str | None) -> dict[str, Any]:
        return {
            "online": online,
            "loading": loading or (self._loading and not online),
            "url": self.base_url,
            "device_mode": self._device_mode,
            "vision_enabled": self._vision_enabled and online,
            "vision_tested_compatible": self._vision_tested_compatible,
            "mmproj_available": self.mmproj_path.is_file(),
            "model_available": self.model_path.is_file(),
            "server_available": self.server_exe.is_file(),
            "model_name": self.model_path.name,
            "mmproj_name": self.mmproj_path.name if self.mmproj_path.is_file() else None,
            "last_error": err or self._last_error,
        }

    def _terminate_proc_locked(self) -> None:
        self._loading = False
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=8)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=4)
                except Exception:
                    pass
        self._proc = None

    def _spawn_process_locked(self, *, mode: str, with_vision: bool) -> None:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        ngl_val = "99" if mode == "vulkan" else ("14" if mode == "hybrid" else "0")
        cmd = [
            str(self.server_exe),
            "-m", str(self.model_path),
            "-ngl", ngl_val,
            "-fit", "off",
            "-c", "8192",
            "-np", "1",
            "-t", "8",
            "-b", "512",
            # Gemma 4 image attention must fit the whole image in one physical batch.
            # A 1024 x 768 review exceeds 256 tokens and otherwise aborts llama-server.
            "-ub", "512" if with_vision else "256",
            "--reasoning", "off",
            "--no-webui",
            "--log-file", str(self._log_path),
            "--log-colors", "off",
            "--host", self.host,
            "--port", str(self.port),
        ]
        if mode == "hybrid":
            cmd.extend(["-ctk", "q8_0", "-ctv", "q8_0", "--flash-attn", "on"])
        if with_vision:
            cmd.extend(["--mmproj", str(self.mmproj_path)])
            if mode in {"cpu", "hybrid"}:
                cmd.append("--no-mmproj-offload")
        else:
            cmd.append("--no-mmproj")

        self._vision_enabled = with_vision
        self._loading = True
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if get_low_priority_mode():
            flags |= BELOW_NORMAL_PRIORITY_CLASS
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.server_exe.parent),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )

    def _wait_until_ready(self, timeout_sec: float) -> dict[str, Any]:
        """Poll health WITHOUT holding self._lock so status() and stop() stay responsive."""
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            with self._lock:
                if not self._loading:
                    self._last_error = self._last_error or "啟動已中止"
                    return self._status_locked(online=False, loading=False, err=self._last_error)
                if self._proc is not None and self._proc.poll() is not None:
                    self._loading = False
                    self._last_error = f"llama-server 在就緒前退出 (code={self._proc.returncode})"
                    return self._status_locked(online=False, loading=False, err=self._last_error)
            online, _loading, _ = self._probe_health()
            if online:
                with self._lock:
                    self._loading = False
                    return self._status_locked(online=True, loading=False, err=None)
            time.sleep(0.5)
        with self._lock:
            self._loading = False
            self._last_error = f"等待 llama-server 就緒逾時（>{timeout_sec:.0f}s）"
            return self._status_locked(online=False, loading=False, err=self._last_error)

    def stop(self) -> dict[str, Any]:
        with self._lock:
            self._terminate_proc_locked()
            return self._status_locked(online=False, loading=False, err=self._last_error)

    def _chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.4,
        max_tokens: int = 1024,
        timeout: float | tuple[float, float] = (10.0, 120.0),
        on_progress: Any | None = None,
    ) -> str:
        online, loading, _ = self._probe_health()
        if loading:
            raise RuntimeError("Gemma 4 E4B 正在載入中，請稍候幾秒再試。")
        if not online:
            raise RuntimeError("Gemma 4 E4B 尚未啟動，請先點擊上方「啟動 Gemma 4」按鈕。")

        payload = {
            "model": "gemma-4-E4B-it-uncensored",
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        with requests.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload,
            stream=True,
            timeout=timeout,
        ) as r:
            r.encoding = "utf-8"
            if not r.ok:
                raise RuntimeError(f"Gemma 推論錯誤 HTTP {r.status_code}: {r.text[:300]}")

            content_type = (r.headers.get("content-type") or "").lower()
            if "application/json" in content_type and "text/event-stream" not in content_type:
                data = r.json()
                return str(data["choices"][0]["message"]["content"])

            chunks: list[str] = []
            opening = ""
            token_count = 0
            raw_lines: list[str] = []
            for raw_line in r.iter_lines(decode_unicode=False):
                if not raw_line:
                    continue
                line = _decode_sse_line(raw_line).strip()
                raw_lines.append(line)
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                    choice = (obj.get("choices") or [{}])[0]
                    delta = (choice.get("delta") or {}).get("content")
                    if delta is None and "message" in choice:
                        delta = (choice.get("message") or {}).get("content")
                    if delta:
                        chunks.append(str(delta))
                        token_count += 1
                        if on_progress is not None and (token_count == 1 or token_count % 10 == 0):
                            on_progress(token_count)
                except Exception:
                    continue

                # These calls expect structured output. Keep a bounded prefix
                # to detect reserved tokens split across multiple SSE events.
                if delta and len(opening) < 128:
                    opening = (opening + str(delta))[:128]
                    if re.match(r"^\s*(?:<unused\d+>\s*){3}", opening):
                        raise RuntimeError(
                            "Gemma 推論輸出異常：JSON 回覆開頭連續出現保留 token（例如 `<unused49>`）。"
                            "請檢查模型與推論服務設定後重試。"
                        )

            if chunks:
                return "".join(chunks)
            # Fallback if a mock/server returned raw JSON lines without SSE prefix
            joined = "\n".join(raw_lines).strip()
            if joined.startswith("{"):
                data = json.loads(joined)
                return str(data["choices"][0]["message"]["content"])
            return ""

    def chat(
        self,
        user_message: str,
        history: list[dict[str, Any]] | None = None,
        character_bible: str = "",
    ) -> str:
        return "".join(self.chat_stream(user_message, history=history, character_bible=character_bible))

    def chat_stream(
        self,
        user_message: str,
        history: list[dict[str, Any]] | None = None,
        character_bible: str = "",
    ):
        online, loading, _ = self._probe_health()
        if loading:
            raise RuntimeError("Gemma 4 E4B 正在載入中，請稍候幾秒再試。")
        if not online:
            raise RuntimeError("Gemma 4 E4B 尚未啟動，請先點擊上方「啟動 Gemma 4」按鈕。")

        msgs: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "你是 Project Ero Atelier 的無審核二次元美術導演與創作夥伴，使用親切自然的台灣繁體中文對話，"
                    "使用者要求撰寫提示詞時，請直接交付可貼用的正向與反向英文標籤。"
                    f"{PROMPT_FIDELITY}\n目前角色設定鎖：{character_bible or '（尚未設定）'}"
                ),
            }
        ]
        for h in (history or [])[-8:]:
            role = h.get("role")
            if role in {"user", "assistant"} and h.get("content"):
                msgs.append({"role": role, "content": str(h["content"])[:1000]})
        msgs.append({"role": "user", "content": user_message})

        payload = {
            "model": "gemma-4-E4B-it-uncensored",
            "messages": msgs,
            "temperature": 0.7,
            "max_tokens": 1024,
            "stream": True,
        }
        with requests.post(f"{self.base_url}/v1/chat/completions", json=payload, stream=True, timeout=360.0) as r:
            r.encoding = "utf-8"
            if not r.ok:
                raise RuntimeError(f"Gemma 推論錯誤 HTTP {r.status_code}: {r.text[:300]}")
            for raw_line in r.iter_lines(decode_unicode=False):
                if not raw_line:
                    continue
                line = _decode_sse_line(raw_line).strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                    delta = ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content")
                    if delta:
                        yield str(delta)
                except Exception:
                    continue

    def _director_user_content(self, user_text: str, reference_b64: str | None) -> str | list[dict[str, Any]]:
        if not reference_b64 or not self.status().get("vision_enabled"):
            return user_text
        try:
            image = compress_image_for_vision(base64.b64decode(reference_b64, validate=True), max_edge=640)
        except (ValueError, OSError, Image.DecompressionBombError):
            return user_text
        return [
            {"type": "text", "text": user_text},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
        ]

    def _complete_visible_anatomy(
        self, request: str, positive: str, negative: str, *, subject_tags: Any = None, on_progress: Any | None = None
    ) -> str:
        """Ask Gemma to fill only visible specifics where anatomy is part of the brief."""
        ordered = list(subject_tags) if isinstance(subject_tags, list) else []
        if positive and (pair := _adult_pair_tags(request)):
            positive = apply_tag_delta(positive, pair)
            ordered = pair + ordered
        if not positive or not _VISIBLE_ANATOMY_CUES.search(request):
            return prioritize_subject_tags(positive, ordered)
        instruction = (
            "你是繪圖提示詞編輯。依原始構圖、取景、衣著與遮擋，找出現有正向提示詞缺少、且圖上實際可見的必要解剖部位名稱或接觸位置。"
            "先判斷畫面重點及主要可見的裸露部位。若露出是構圖重點，請把該部位最直接的外部器官英文名稱排在第一項，周圍的骨骼或肢體不能代替它。"
            "以精簡英文繪圖標籤補充，可自選倍率。多人畫面明確指出部位屬於哪個人，優先必要的可見接觸，避免堆疊同義或周邊部位。禁止加入鏡頭外、被遮住或需求沒有暗示的部位，禁止加入體型、年齡、角度、畫風或籠統的解剖形容詞。"
            '只輸出 JSON：{"visible_area":"主要可見部位的簡述","positive_tags": ["具體英文部位標籤"]}。若已完整則傳空陣列。'
        )
        try:
            raw = self._chat_completion(
                [
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": json.dumps({
                        "request": request, "positive_prompt": positive, "negative_prompt": negative,
                    }, ensure_ascii=False)},
                ],
                temperature=0.15,
                max_tokens=210,
                on_progress=on_progress,
            )
            raw_tags = extract_json_object(raw).get("positive_tags")
        except (ValueError, RuntimeError, requests.RequestException):
            raw_tags = []
        if not isinstance(raw_tags, list):
            raw_tags = []
        negative_bases = {_extract_tag_base(tag.strip()) for tag in negative.split(",")}
        tags = [
            tag.strip() for tag in raw_tags[:6]
            if isinstance(tag, str)
            and re.fullmatch(r"[A-Za-z0-9_ .():'-]{1,80}", tag.strip())
            and _extract_tag_base(tag.strip()) not in negative_bases
        ]
        core_actions = {"sex", "intercourse", "sexual intercourse", "penetration"}
        supplied = {_extract_tag_base(tag.strip()).replace("_", " ") for tag in (*positive.split(","), *tags)}
        if _requests_intimate_action(request) and not supplied.intersection(core_actions) and "sex" not in negative_bases:
            tags.insert(0, "(sex:1.25)")
        if tags:
            positive = apply_tag_delta(positive, tags)
            if ordered:
                ordered.extend(tags)
        return prioritize_subject_tags(positive, ordered)

    def plan_generation(
        self,
        user_request: str,
        *,
        history: list[dict[str, Any]] | None = None,
        character_bible: str = "",
        character_personality: str = "",
        global_negative: str = "",
        global_positive_prefix: str = "",
        trending_tags: list[str] | None = None,
        current_best_version: dict[str, Any] | None = None,
        user_reference_image_b64: str | None = None,
        force_generate: bool = False,
        on_progress: Any | None = None,
    ) -> dict[str, Any]:
        context_parts = []
        if character_bible.strip():
            context_parts.append(f"【角色設定鎖 Character Bible（必須保留）】\n{character_bible.strip()}")
        if character_personality.strip():
            context_parts.append(f"【既有角色性格】\n{character_personality.strip()}\n用可見的表情、姿勢和反應表現性格。")
        if global_positive_prefix.strip():
            context_parts.append(f"【創作者固定畫風/畫質偏好】\n{global_positive_prefix.strip()}")
        if global_negative.strip():
            context_parts.append(
                f"【創作者絕對避雷項目（正面提示詞嚴禁出現，反向提示詞務必排除）】\n{global_negative.strip()}"
            )
        if trending_tags:
            context_parts.append(
                "【Danbooru 熱門流行標籤參考（可挑選貼合需求的詞融入 positive_prompt）】\n"
                + ", ".join(trending_tags)
            )
        if current_best_version:
            context_parts.append(
                "【目前畫布最佳版本摘要】\n"
                f"- 版本 ID：{current_best_version.get('version_id')}\n"
                f"- 既有 Positive Prompt：{current_best_version.get('positive_prompt', '')}\n"
                f"- 既有分數：{current_best_version.get('score')}"
            )
        if force_generate:
            context_parts.append("【模式指示】使用者已明確選擇繪圖模式，請務必設定 action=\"generate\"。")

        user_text = "\n\n".join(context_parts + [f"【使用者需求】\n{user_request}"])

        msgs: list[dict[str, Any]] = [{"role": "system", "content": DIRECTOR_SYSTEM_PROMPT}]
        for h in (history or [])[-6:]:
            role = h.get("role")
            if role in {"user", "assistant"} and h.get("content"):
                msgs.append({"role": role, "content": str(h["content"])[:600]})
        msgs.append({"role": "user", "content": self._director_user_content(user_text, user_reference_image_b64)})

        raw = self._chat_completion(msgs, temperature=0.35, max_tokens=900, on_progress=on_progress)
        try:
            parsed = extract_json_object(raw)
        except ValueError:
            # One repair retry
            repair_msgs = msgs + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "你的回覆不是合法 JSON，請只輸出符合上述 schema 的單一合法 JSON 物件，不要加其他文字。"},
            ]
            raw2 = self._chat_completion(repair_msgs, temperature=0.1, max_tokens=900)
            try:
                parsed = extract_json_object(raw2)
            except ValueError:
                if force_generate:
                    raise ValueError("已選擇出圖，但導演兩次都未回傳合法 JSON；已停止，沒有送出通用圖像提示詞。")
                parsed = {
                    "action": "generate" if force_generate else "chat",
                    "reply": raw.strip(),
                    "intent_summary": user_request[:80],
                    "positive_prompt": f"masterpiece, best quality, anime style, {character_bible}".strip(", "),
                    "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
                    "mode": "txt2img",
                    "denoise": 0.55,
                    "checklist": ["符合使用者描述主題", "人物與背景協調", "無明顯結構錯誤"],
                    "suggested_aspect": "portrait",
                }

        action = str(parsed.get("action") or ("generate" if force_generate else "chat")).lower()
        if force_generate:
            action = "generate"
        if action not in {"generate", "prompt", "chat"}:
            action = "generate" if parsed.get("positive_prompt") else "chat"

        checklist = parsed.get("checklist") or []
        if not isinstance(checklist, list) or not checklist:
            checklist = ["符合核心人物與服裝描述", "場景與光影一致", "五官與手部結構自然"]

        pos_prompt = str(parsed.get("positive_prompt") or "").strip()
        if force_generate and not pos_prompt:
            retry_msgs = msgs + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "正向提示詞不可為空。請依原始出圖需求補上完整 positive_prompt，僅回傳合法 JSON；不可只複述角色外觀設定。"},
            ]
            raw2 = self._chat_completion(retry_msgs, temperature=0.1, max_tokens=900)
            try:
                parsed = extract_json_object(raw2)
            except ValueError as exc:
                raise ValueError("已選擇出圖，但導演兩次未能提供合法 JSON；已停止，沒有使用通用提示詞。") from exc
            pos_prompt = str(parsed.get("positive_prompt") or "").strip()
            if not pos_prompt:
                raise ValueError("已選擇出圖，但導演兩次仍未提供正向提示詞；已停止，沒有改用角色設定鎖代替畫面需求。")
        neg_prompt = str(parsed.get("negative_prompt") or DEFAULT_NEGATIVE_PROMPT)
        pos_prompt, neg_prompt = sanitize_positive_negations(pos_prompt, neg_prompt)
        if action in {"generate", "prompt"}:
            pos_prompt = self._complete_visible_anatomy(
                user_request, pos_prompt, neg_prompt, subject_tags=parsed.get("subject_tags"), on_progress=on_progress
            )
        reply = str(parsed.get("reply") or "收到，交給我來安排！")
        if action in {"prompt", "chat"} and pos_prompt:
            reply = _prompt_only_reply(pos_prompt, neg_prompt)
        if action == "prompt" or (action == "generate" and not pos_prompt and not force_generate):
            action = "chat"
        if character_bible.strip() and action == "generate":
            # Ensure character bible keywords are present
            bible_clean = character_bible.strip()
            if bible_clean.lower() not in pos_prompt.lower():
                pos_prompt = f"{bible_clean}, {pos_prompt}" if pos_prompt else bible_clean

        return {
            "action": action,
            "reply": reply,
            "intent_summary": str(parsed.get("intent_summary") or user_request[:80]),
            "positive_prompt": pos_prompt,
            "negative_prompt": neg_prompt,
            "mode": "img2img" if parsed.get("mode") == "img2img" else "txt2img",
            "denoise": max(0.25, min(0.85, float(parsed.get("denoise") or 0.55))),
            "checklist": [str(c) for c in checklist[:6]],
            "suggested_aspect": parsed.get("suggested_aspect") if parsed.get("suggested_aspect") in {"portrait", "landscape", "square"} else "portrait",
            "auto_settings": _parse_auto_settings(parsed.get("auto_settings")),
        }

    def plan_with_expert_council(
        self,
        user_request: str,
        *,
        history: list[dict[str, Any]] | None = None,
        character_bible: str = "",
        character_personality: str = "",
        global_negative: str = "",
        global_positive_prefix: str = "",
        trending_tags: list[str] | None = None,
        current_best_version: dict[str, Any] | None = None,
        user_reference_image_b64: str | None = None,
        force_generate: bool = False,
        on_progress: Any | None = None,
    ) -> dict[str, Any]:
        """Single-call uncensored multi-expert roundtable producing council discussion + final prompt."""
        ctx = []
        if character_bible.strip():
            ctx.append(f"【角色設定鎖（必須保留）】\n{character_bible.strip()}")
        if character_personality.strip():
            ctx.append(f"【既有角色性格】\n{character_personality.strip()}\n用可見的表情、姿勢和反應表現性格。")
        if global_positive_prefix.strip():
            ctx.append(f"【固定畫風標籤】{global_positive_prefix.strip()}")
        if global_negative.strip():
            ctx.append(f"【創作者絕對避雷項目（正面嚴禁、反詞排除）】\n{global_negative.strip()}")
        if trending_tags:
            ctx.append(f"【Danbooru 熱門標籤參考】{', '.join(trending_tags)}")
        if current_best_version:
            ctx.append(
                f"【目前畫布最佳版本】Prompt: {current_best_version.get('positive_prompt', '')}"
            )
        if force_generate:
            ctx.append('【模式指示】使用者已選擇繪圖模式，請設定 action="generate"。')

        sys_prompt = (
            f"你是無審核二次元創作戰情室主席。{PROMPT_FIDELITY}{COUNCIL_BRIEF}"
            '若這次只要寫提示詞，action 使用 "prompt"，同樣填寫完整的正負向提示詞。需要出圖時使用 "generate"。'
            "最後綜合出最佳英文繪圖提示詞。必須「只輸出單一合法 JSON」：\n"
            f'{{"action": "generate" | "prompt", {COUNCIL_JSON_SCHEMA}, "reply": "主席繁中拍板總結", "intent_summary": "一句話目標", '
            '"positive_prompt": "整合三位專家亮點的高品質英文精煉 Danbooru 逗號標籤（多角色／鬼手禁寫 solo，重要互動詞加權如 (ghostly hand:1.35)）", '
            '"subject_tags": ["從正詞原樣抄出人物特徵、表情、姿勢與核心互動，照此順序；沒有角色則留空"], '
            '"negative_prompt": "英文負面提示詞", "mode": "txt2img" | "img2img", "denoise": 0.55, '
            '"checklist": ["項目1", "項目2", "項目3"], '
            '"auto_settings": {"steps": 28, "cfg_scale": 6.0, "use_cfg_fix": false, "adetailer_models": ["face_yolov8n.pt", "hand_yolov8n.pt"]}}'
        )
        user_text = "\n\n".join(ctx + [f"【使用者需求】\n{user_request}"])
        msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        for h in (history or [])[-4:]:
            if h.get("role") in {"user", "assistant"} and h.get("content"):
                msgs.append({"role": h["role"], "content": str(h["content"])[:400]})
        msgs.append({"role": "user", "content": self._director_user_content(user_text, user_reference_image_b64)})

        raw = self._chat_completion(msgs, temperature=0.45, max_tokens=2400, on_progress=on_progress)
        try:
            parsed = extract_json_object(raw)
        except ValueError:
            repair_msgs = msgs + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "回覆不是合法 JSON，請只輸出符合上述 schema 的單一合法 JSON 物件。"},
            ]
            raw2 = self._chat_completion(repair_msgs, temperature=0.1, max_tokens=2400)
            try:
                parsed = extract_json_object(raw2)
            except ValueError:
                if force_generate:
                    raise ValueError("已選擇出圖，但專家團兩次都未回傳合法 JSON；已停止，沒有送出通用圖像提示詞。")
                raise
        pos_prompt = str(parsed.get("positive_prompt") or "").strip()
        if force_generate and not pos_prompt:
            retry_msgs = msgs + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "正向提示詞不可為空。請依原始出圖需求補上完整 positive_prompt，僅回傳合法 JSON；不可只複述角色外觀設定。"},
            ]
            raw2 = self._chat_completion(retry_msgs, temperature=0.1, max_tokens=2400)
            try:
                parsed = extract_json_object(raw2)
            except ValueError as exc:
                raise ValueError("已選擇出圖，但專家團兩次未能提供合法 JSON；已停止，沒有使用通用提示詞。") from exc
            pos_prompt = str(parsed.get("positive_prompt") or "").strip()
            if not pos_prompt:
                raise ValueError("已選擇出圖，但專家團兩次仍未提供正向提示詞；已停止，沒有改用角色設定鎖代替畫面需求。")
        checklist = parsed.get("checklist") or ["符合核心需求", "光影與構圖協調", "手指五官自然"]
        neg_prompt = str(parsed.get("negative_prompt") or DEFAULT_NEGATIVE_PROMPT)
        pos_prompt, neg_prompt = sanitize_positive_negations(pos_prompt, neg_prompt)
        pos_prompt = self._complete_visible_anatomy(
            user_request, pos_prompt, neg_prompt, subject_tags=parsed.get("subject_tags"), on_progress=on_progress
        )
        if character_bible.strip() and character_bible.strip().lower() not in pos_prompt.lower():
            pos_prompt = f"{character_bible.strip()}, {pos_prompt}" if pos_prompt else character_bible.strip()
        prompt_only = not force_generate and parsed.get("action") in ("prompt", "chat")
        reply = str(parsed.get("reply") or "專家會議拍板完成！")
        if prompt_only and pos_prompt:
            reply = _prompt_only_reply(pos_prompt, neg_prompt)
        return {
            "action": "chat" if prompt_only else "generate",
            **_council_fields(parsed, enabled=True),
            "reply": reply,
            "intent_summary": str(parsed.get("intent_summary") or user_request[:80]),
            "positive_prompt": pos_prompt or f"masterpiece, best quality, anime style, {character_bible}",
            "negative_prompt": neg_prompt,
            "mode": "img2img" if parsed.get("mode") == "img2img" else "txt2img",
            "denoise": max(0.25, min(0.85, float(parsed.get("denoise") or 0.55))),
            "checklist": [str(c) for c in checklist[:5]],
            "suggested_aspect": "portrait",
            "auto_settings": _parse_auto_settings(parsed.get("auto_settings")),
        }

    def critique_image(
        self,
        image_bytes: bytes,
        *,
        user_request: str,
        positive_prompt: str,
        negative_prompt: str,
        checklist: list[str],
        character_bible: str = "",
        global_negative: str = "",
        round_index: int = 1,
        target_score: int = DEFAULT_TARGET_SCORE,
        use_expert_council: bool = False,
        required_checks: list[dict[str, str]] | None = None,
        on_progress: Any | None = None,
    ) -> dict[str, Any]:
        if not self.status().get("vision_enabled"):
            raise RuntimeError("Gemma Vision (mmproj) 目前未啟用，無法執行自動看圖驗收。")

        checklist_text = "\n".join(f"- {item}" for item in checklist)
        required_checks = [
            {"id": str(item.get("id") or "").strip(), "description": str(item.get("description") or "").strip()}
            for item in (required_checks or [])
            if isinstance(item, dict) and str(item.get("id") or "").strip() and str(item.get("description") or "").strip()
        ]
        inspect_legs = any(check["id"] == "pose_structure" for check in required_checks) and bool(
            _LOWER_BODY_VIEW.search(f"{positive_prompt} {user_request}")
        )
        img_b64 = compress_image_for_vision(image_bytes, max_edge=1024 if inspect_legs else 640)
        avoid_line = f"創作者絕對避雷項目（若圖中明顯出現請扣分並指出）：{global_negative}\n" if global_negative.strip() else ""
        council_prompt = ""
        if use_expert_council:
            council_prompt = (
                "\n\n【驗收專家團會議（單次同步開會）】\n"
                f"{COUNCIL_BRIEF}各席完整說明可見證據與處置，不限制發言或結論字數。"
                f"輸出欄位依此 schema：{COUNCIL_JSON_SCHEMA}。"
                "缺陷至多兩項，增減標籤各至多三個，毋須重寫整條繪圖提示詞。"
            )
        prompt_text = (
            f"【第 {round_index} 輪生成結果驗收（目標 {target_score}/100）】\n"
            f"使用者原始中文需求：{user_request}\n"
            f"角色設定鎖：{character_bible or '（無）'}\n"
            f"{avoid_line}"
            f"本次使用 Positive Prompt：{positive_prompt}\n"
            f"本次使用 Negative Prompt：{negative_prompt}\n"
            f"必須逐項核對的驗收清單：\n{checklist_text}\n\n"
            + (f"指定實圖核對項目（只能看圖判斷；不清楚需 status=uncertain，勿猜測）：{json.dumps(required_checks, ensure_ascii=False)}\n" if required_checks else "")
            + "建議增減標籤時，保留原始需求明確指定的服裝、動作、互動與畫面尺度。"
            "請嚴格看實際附圖，驗收指定角色身份、明確成年狀態、體態、當幕衣著狀態、具體動作與角色間互動；原需求指定可見解剖部位時，核對圖中實際可見的部位、朝向、遮擋與接觸證據，不得只按 prompt 推斷已畫出，也不得猜測被衣物或鏡頭遮住的部分。對無法由像素明確確認的項目要指出不可驗證並判 uncertain，不可按期望猜測。請輸出指定 JSON（note 與 summary_zh 請精簡扼要；若 passed=true，revised_positive_prompt 可留空字串以加速回覆）。"
            + (f"必須原樣保留所有核對 id 並輸出 required_results 陣列，每項含 id、status(match/mismatch/uncertain)、evidence：{json.dumps(required_checks, ensure_ascii=False)}。只有 evidence 明確指出圖片中直接符合該條件的可見像素，才能判 match；逐項對準指定條件，若只看出氛圍或風格、沒有指定物件／動作本身的可見證據，必須判 uncertain 或 mismatch，不能以氛圍替代證據。" if required_checks else "")
            + f"{council_prompt}"
        )
        critic_system_prompt = (
            f"專家會議 JSON schema（有效輸出欄位）：{COUNCIL_JSON_SCHEMA}\n{CRITIC_SYSTEM_PROMPT}"
            if use_expert_council
            else CRITIC_SYSTEM_PROMPT
        )
        if required_checks:
            critic_system_prompt = critic_system_prompt.replace(
                '  "overall_score": 0,',
                '  "required_results": [{"id": "照抄指定項目的 id", "status": "match/mismatch/uncertain 擇一", "evidence": "圖中可見證據"}],\n'
                '  "overall_score": 0,',
                1,
            )
            critic_system_prompt += "\n有指定實圖核對項目時，必須先填 required_results。每個 id 恰好回傳一次；不符或無法確認時 passed 必須為 false。"
        if inspect_legs:
            # Keep the audit inside the example object. Gemma otherwise tends to
            # follow the original JSON shape and omit separately described fields.
            critic_system_prompt = critic_system_prompt.replace(
                '  "overall_score": 0,',
                '  "leg_audit": {\n'
                '    "A": {"left":"左腿的可見路徑或遮擋物","right":"右腿的可見路徑或遮擋物","visible_feet":-1},\n'
                '    "B": {"left":"左腿的可見路徑或遮擋物","right":"右腿的可見路徑或遮擋物","visible_feet":-1},\n'
                '    "unassigned": -1\n'
                '  },\n'
                '  "overall_score": 0,',
                1,
            )
            critic_system_prompt += (
                "\n必填 leg_audit。從左到右找出圖中的每隻腳，從腳踝沿膝蓋、大腿追到髖部，"
                "描述每條腿的方向、關節與遮擋物，A、B 對應 pose_structure。不能把同一段腿分給兩個人。"
                "visible_feet 是該人實際可見的腳掌數。unassigned 是多出或無法歸屬的腿腳總數。"
                "全部數量用整數，無法數清才寫 -1。多出、錯接或相融判 mismatch，不能確認判 uncertain。"
            )
            prompt_text += "\n請先輸出 required_results 和完整 leg_audit，再給分。"
        msgs = [
            {"role": "system", "content": critic_system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ],
            },
        ]
        max_tok = 1800 if use_expert_council else 800
        max_tok += 65 * len(required_checks) + (320 if inspect_legs else 0)
        raw = self._chat_completion(msgs, temperature=0.18 if use_expert_council else 0.15, max_tokens=max_tok, on_progress=on_progress)
        try:
            parsed = extract_json_object(raw)
        except ValueError:
            preserve_council = (
                '若原回覆有完整的 "council" 發言或 "council_decision"，請一併保留，不可補造。\n'
                if use_expert_council
                else ""
            )
            repair_msgs = [
                {"role": "system", "content": critic_system_prompt},
                {"role": "user", "content": f"請將以下原回覆整理成合法 JSON；只能保留原有證據、專家發言與結論，不可補造肢體觀察、數量或缺席專家。\n{preserve_council}{raw}"},
            ]
            raw2 = self._chat_completion(repair_msgs, temperature=0.1, max_tokens=max_tok)
            parsed = extract_json_object(raw2)

        add_tags = parsed.get("add_tags") if isinstance(parsed.get("add_tags"), list) else []
        remove_tags = parsed.get("remove_tags") if isinstance(parsed.get("remove_tags"), list) else []
        prelim_passed = bool(parsed.get("passed")) and int(_clamp_int(parsed.get("overall_score", 0), 0, 100)) >= target_score
        if not parsed.get("revised_positive_prompt"):
            parsed["revised_positive_prompt"] = apply_tag_delta(
                positive_prompt,
                add_tags,
                remove_tags,
                prioritize_add=not prelim_passed,
            )
        if not parsed.get("revised_negative_prompt"):
            parsed["revised_negative_prompt"] = negative_prompt
        parsed["revised_positive_prompt"], parsed["revised_negative_prompt"] = sanitize_positive_negations(
            str(parsed.get("revised_positive_prompt") or ""),
            str(parsed.get("revised_negative_prompt") or ""),
        )

        result = enforce_critique_guardrails(parsed, target_score=target_score)
        if required_checks:
            raw_results = parsed.get("required_results") if isinstance(parsed.get("required_results"), list) else []
            expected_ids = [check["id"] for check in required_checks]
            expected_id_set = set(expected_ids)
            duplicate_expected_ids = {item_id for item_id in expected_ids if expected_ids.count(item_id) > 1}
            counts: dict[str, int] = {}
            invalid_id_count = 0
            for item in raw_results:
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    item_id = item["id"].strip()
                    if item_id:
                        counts[item_id] = counts.get(item_id, 0) + 1
                    else:
                        invalid_id_count += 1
                else:
                    invalid_id_count += 1

            checked_results = []
            failures = []
            if duplicate_expected_ids:
                failures.extend(f"必要條件 id 重複：{item_id}" for item_id in sorted(duplicate_expected_ids))
            if invalid_id_count:
                failures.append("有核對結果缺少有效 id")
            for check in required_checks:
                check_id = check["id"]
                matches = [
                    item for item in raw_results
                    if isinstance(item, dict) and item.get("id") == check_id
                ]
                item = matches[0] if len(matches) == 1 else {}
                raw_evidence = item.get("evidence")
                evidence = raw_evidence.strip() if isinstance(raw_evidence, str) else ""
                status = item.get("status")
                vague_reason = ""
                if status == "match":
                    if check_id == COUPLE_ACTION_CHECK["id"] and not _has_visible_contact_evidence(evidence):
                        vague_reason = "缺少關鍵部位與接觸位置的可見證據"
                    elif check_id == POSE_STRUCTURE_CHECK["id"] and not _has_distinct_pose_evidence(evidence):
                        vague_reason = "缺少兩位角色各自的軀幹與肢體連接證據"
                if vague_reason:
                    status = "uncertain"
                if check_id == "pose_structure":
                    if _structure_defect(evidence) or result.get("anatomy_status") == "mismatch":
                        status, vague_reason = "mismatch", "發現肢體錯接、多餘肢體或軀幹異常"
                    elif inspect_legs and status != "mismatch":
                        audit = parsed.get("leg_audit")
                        issue = _leg_audit_issue(audit)
                        if (
                            issue and issue[0] == "uncertain" and status == "match"
                            and not _UNCLEAR_CONNECTION.search(evidence)
                            and _can_verify_standing_legs(audit, f"{positive_prompt} {user_request}")
                        ):
                            # Pose estimation always emits a fixed number of joints. It must
                            # never overrule a reported extra limb, occlusion or uncertain count.
                            chains = detect_upright_pair(image_bytes)
                            if chains:
                                result["upright_joints"] = chains
                                evidence += " DWPose 已分別追蹤畫面左右兩人的四條髖、膝、踝連線。"
                                issue = None
                        if issue:
                            status, vague_reason = issue
                    if status != "mismatch" and (not evidence or len(matches) != 1 or counts.get(check_id) != 1):
                        status = "uncertain"
                    if status != "match":
                        result["anatomy_status"] = "mismatch" if status == "mismatch" else "uncertain"
                        result["subscores"]["anatomy"] = min(result["subscores"]["anatomy"], 64)
                        if status == "mismatch":
                            result["overall_score"] = min(result["overall_score"], 72)
                valid = (
                    check_id not in duplicate_expected_ids
                    and
                    len(matches) == 1
                    and counts.get(check_id) == 1
                    and status == "match"
                    and bool(evidence)
                )
                if len(matches) != 1 or counts.get(check_id) != 1:
                    reason = "缺漏或重複回傳核對項目"
                elif not isinstance(status, str) or status not in {"match", "mismatch", "uncertain"}:
                    reason = "核對狀態無效"
                elif not evidence:
                    reason = "缺少可見證據"
                elif vague_reason:
                    reason = vague_reason
                elif status != "match":
                    reason = "條件不符或無法確認"
                else:
                    reason = ""
                if not valid:
                    if check_id == "pose_structure":
                        failures.insert(0, f"肢體結構待修，{reason}")
                    else:
                        failures.append(f"{check.get('description') or check_id}：{reason}")
                checked_results.append({
                    "id": check_id,
                    "status": status if isinstance(status, str) and status in {"match", "mismatch", "uncertain"} and len(matches) == 1 else "uncertain",
                    "evidence": evidence or "缺少可見證據。",
                })

            unexpected_ids = set(counts) - expected_id_set
            if unexpected_ids:
                failures.extend(f"收到非指定核對 id：{item_id}" for item_id in sorted(unexpected_ids))
            result["required_results"] = checked_results
            if failures:
                result["passed"] = False
                result["overall_score"] = min(int(_clamp_int(result.get("overall_score", 0), 0, 100)), 78)
                result["fix_strategy"] = "refine_prompt"
                defects = [str(item) for item in (result.get("defects") or []) if str(item).strip()]
                defects.extend(failures)
                result["defects"] = defects
                result["summary_zh"] = "必要條件未全部核實：" + "；".join(failures[:2])
        result.update(_council_fields(parsed, enabled=use_expert_council))
        return result

    def pick_best_from_grid(
        self,
        grid_image_bytes: bytes,
        *,
        user_request: str,
        labels: list[str] | None = None,
    ) -> dict[str, Any]:
        """Single-pass Tournament judge: inspect 2x2 A/B/C/D contact sheet and pick winner."""
        if not self.status().get("vision_enabled"):
            raise RuntimeError("Gemma Vision (mmproj) 目前未啟用。")

        choices = labels or ["A", "B", "C", "D"]
        img_b64 = compress_image_for_vision(grid_image_bytes, max_edge=768)
        prompt = (
            f"這是一張包含 {', '.join(choices)} 共 {len(choices)} 格草圖的選秀拼圖，請針對使用者需求選出構圖、五官、手部與氛圍最棒的一格。\n"
            f"使用者需求：{user_request}\n"
            "請「只輸出單一合法 JSON」：\n"
            '{"winner": "A", "scores": {"A": 85, "B": 76, "C": 72, "D": 80}, "reason_zh": "35字內繁中講評"}'
        )
        msgs = [
            {"role": "system", "content": "你是二次元選秀總監，只輸出單一精簡 JSON 選出最佳候選格。"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                ],
            },
        ]
        raw = self._chat_completion(msgs, temperature=0.15, max_tokens=260, timeout=360.0)
        parsed = extract_json_object(raw)
        winner = str(parsed.get("winner") or choices[0]).strip().upper()
        if winner not in choices:
            winner = choices[0]
        scores = parsed.get("scores") if isinstance(parsed.get("scores"), dict) else {}
        return {
            "winner": winner,
            "scores": {k: _clamp_int(scores.get(k, 75), 0, 100) for k in choices},
            "reason_zh": str(parsed.get("reason_zh") or f"綜合構圖與角色表現最佳的是 {winner} 格！"),
        }

    def clarify_before_draw(
        self,
        user_request: str,
        *,
        mode: str = "auto_loop",
        scene_count: int = 4,
        history: list[dict[str, Any]] | None = None,
        character_bible: str = "",
        character_personality: str = "",
        global_negative: str = "",
        clarify_round: int = 0,
        clarify_answers: list[dict[str, str]] | None = None,
        on_progress: Any | None = None,
    ) -> dict[str, Any]:
        """Interactive pre-draw interview: return multiple-choice questions until ready to draw."""
        if clarify_round >= 4:
            return {"ready": True, "intent": "draw", "reply": "細節都確認完畢，準備開畫！", "questions": []}

        mode_desc = (
            f"連環故事模式（將畫出 {scene_count} 張）"
            if mode == "storyboard"
            else "2×2 選秀模式"
            if mode == "tournament"
            else "單次出圖模式"
            if mode == "single"
            else "自動驗收模式"
        )
        ctx = [f"【創作模式】{mode_desc}"]
        if character_bible.strip():
            ctx.append(f"【既有角色鎖】{character_bible.strip()}")
        if character_personality.strip():
            ctx.append(f"【既有角色性格設定（確認時不得重問；可用來引導表情與動作）】{character_personality.strip()}")
        if global_negative.strip():
            ctx.append(f"【創作者避雷項】{global_negative.strip()}")
        if clarify_answers:
            ans_lines = "\n".join(
                f"- {a.get('question', '問題')} → {a.get('answer', '')}"
                for a in clarify_answers
                if str(a.get("answer", "")).strip()
            )
            if ans_lines:
                ctx.append(f"【目前已確認的選擇題答案（勿重複詢問相同問題）】\n{ans_lines}")

        storyboard_rule = (
            "\n特別重要（目前為連環故事模式）：請優先檢查使用者是否已經說清楚「故事起點在哪、中段核心轉折／事件是什麼、結尾想要怎麼收束」以及主角具體外觀服裝！"
            "如果只丟了一個模糊開頭或點子，務必出一題具體選擇故事走向（從哪裡到哪裡／結局方向）的選擇題！"
            if mode == "storyboard"
            else ""
        )
        sys_prompt = (
            "你是 Project Ero Atelier 的無審核二次元繪圖導演，準備在動筆畫圖前先替主人把疑問一次釐清。"
            "請以親切自然的台灣繁體中文判斷目前需求是否還有關鍵疑問（例如主角髮色服裝款式、故事起承轉合／從哪邊到哪邊、畫風氛圍、姿勢視角或背景細節等）。"
            "若需求明確包含有辨識度的角色，而角色性格尚未由使用者、既有角色設定或先前答案交代，且性格會實質影響本圖表情或動作，第一題用 id=personality 確認性格；選項描述要能導出不同可見表情／行動。若是無人物需求、性格不影響本圖，或性格已明確指定，絕不可為此提問。性格只需詢問一次，將先前問答視為已確認。"
            "釐清只補使用者尚未決定的面向：鏡頭、氣氛、互動與動作要分開提問，不可混成綁定選項；已指定的核心動作、互動、服裝與尺度必須原樣保留，不得重問、弱化、替換、刪減，亦不得在選項中擅自增加另一個核心動作。性格選項只能補充該角色如何表情或反應，不可改動核心動作。"
            "已有明確的服裝、互動或畫面尺度時，直接沿用這些設定。"
            f"{storyboard_rule}\n"
            "規則：\n"
            "1. 若使用者只是打招呼、純聊天或只請你寫提示詞（非 storyboard/tournament/single），回傳 ready=true, intent=\"chat\", questions=[]。\n"
            "2. 若需求已經足夠具體明確（或已透過先前問答釐清），回傳 ready=true, intent=\"draw\", questions=[]。\n"
            "3. 若仍有影響成圖品質的重要盲點或待決定細節，回傳 ready=false, intent=\"draw\" 並提出 1～3 題好選的選擇題；每題給 3～4 個具體選項（最推薦的放第一個並加上「（推薦）」前綴）。\n"
            "只輸出單一合法 JSON 物件：\n"
            '{"ready": false, "intent": "draw", "reply": "35字內親切繁中開場", '
            '"questions": [{"id": "q1", "question": "簡短清楚的問題", "multi_select": false, "options": ["（推薦）選項A", "選項B", "選項C"]}]}'
        )
        msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        for h in (history or [])[-4:]:
            if h.get("role") in {"user", "assistant"} and h.get("content"):
                msgs.append({"role": h["role"], "content": str(h["content"])[:400]})
        msgs.append({"role": "user", "content": "\n\n".join(ctx + [f"【使用者需求】\n{user_request}"])})

        try:
            raw = self._chat_completion(msgs, temperature=0.35, max_tokens=750, on_progress=on_progress)
            parsed = extract_json_object(raw)
        except Exception:
            parsed = {"ready": True, "intent": "draw", "questions": []}

        intent = str(parsed.get("intent") or "draw").lower()
        if intent not in {"draw", "chat"}:
            intent = "draw"
        ready = bool(parsed.get("ready", True))
        questions: list[dict[str, Any]] = []
        raw_qs = parsed.get("questions") or []
        if isinstance(raw_qs, list):
            for idx, q in enumerate(raw_qs[:3], start=1):
                if not isinstance(q, dict):
                    continue
                q_text = str(q.get("question") or "").strip()
                opts = [str(o).strip() for o in (q.get("options") or []) if str(o).strip()]
                if q_text and len(opts) >= 2:
                    questions.append(
                        {
                            "id": str(q.get("id") or f"q{idx}"),
                            "question": q_text,
                            "multi_select": bool(q.get("multi_select", False)),
                            "options": opts[:4],
                        }
                    )
        needs_character_choice = (
            intent == "draw" and not clarify_round and not clarify_answers and not character_personality.strip()
            and _INTERACTING_LEADS.search(user_request) and _VISIBLE_REACTIONS.search(user_request)
            and not _DEFINED_PERSONALITY.search(f"{user_request}\n{character_bible}")
            and not any(q["id"] == "personality" or _PERSONALITY_QUESTION.search(q["question"]) for q in questions)
        )
        if needs_character_choice:
            questions.insert(0, {
                "id": "personality",
                "question": "主要人物各自是什麼性格？這會影響兩人的表情和反應。",
                "multi_select": False,
                "options": [
                    "（推薦）由導演依情境決定。",
                    "依描述順序，第一位坦率主動、第二位害羞含蓄。",
                    "兩人都自信外向，情緒直接表現在臉上。",
                    "兩人都沉著內斂，用細微的眼神和表情回應。",
                ],
            })
            ready = False
        elif not questions:
            ready = True
        reply = "" if needs_character_choice else str(parsed.get("reply") or "")
        return {
            "ready": ready,
            "intent": intent,
            "reply": reply or ("開畫前有幾個細節想跟主人確認～" if not ready else "需求很明確囉，準備開畫！"),
            "questions": questions[:3],
        }

    def _normalize_storyboard_batch(
        self,
        raw_scenes: Any,
        *,
        start_no: int,
        limit: int,
        anchor: str,
        cast: list[dict[str, str]] | None = None,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not isinstance(raw_scenes, list):
            return out
        cast_ids = {item["id"] for item in (cast or [])}
        horizontal_slots = {"left", "center", "right"}
        depth_slots = {"back_left", "back_center", "back_right", "front_left", "front_center", "front_right"}
        for offset, sc in enumerate(raw_scenes[:limit]):
            if not isinstance(sc, dict):
                continue
            scene_no = start_no + offset
            pos = str(sc.get("positive_prompt") or "").strip()
            raw_placements = sc.get("placements")
            raw_crowd = sc.get("crowd")
            crowd_items = raw_crowd if isinstance(raw_crowd, list) else [raw_crowd]
            crowd_tags = []
            for item in crowd_items:
                if isinstance(item, dict):
                    item = item.get("description") or item.get("prompt") or item.get("action")
                if isinstance(item, str):
                    crowd_tags.extend(tag.strip() for tag in item.split(",") if tag.strip())
            crowd = ", ".join(dict.fromkeys(crowd_tags))
            placements: list[dict[str, str]] = []
            placement_issues: list[str] = []
            chosen_layout: set[str] | None = None
            used_positions: set[str] = set()
            used_ids: set[str] = set()
            if isinstance(raw_placements, list):
                for item in raw_placements:
                    if not isinstance(item, dict):
                        continue
                    character_id = str(item.get("character_id") or "").strip().lower()
                    position = str(item.get("position") or "").strip().lower()
                    action = str(item.get("action") or "").strip()
                    layout = horizontal_slots if position in horizontal_slots else depth_slots if position in depth_slots else set()
                    if character_id not in cast_ids or not action or not layout:
                        placement_issues.append("已略過缺少有效角色、站位或動作的項目。")
                        continue
                    if chosen_layout is None:
                        chosen_layout = layout
                    if layout != chosen_layout:
                        placement_issues.append("同幕站位混用兩種 layout，已略過不相容項目。")
                        continue
                    if position in used_positions:
                        placement_issues.append("同幕有重複站位，已略過後續項目。")
                        continue
                    if character_id in used_ids:
                        placement_issues.append("同幕有重複角色，已保留第一個站位。")
                        continue
                    used_positions.add(position)
                    used_ids.add(character_id)
                    placement = {"character_id": character_id, "position": position, "action": action}
                    wardrobe = str(item.get("wardrobe") or "").strip()
                    if wardrobe:
                        placement["wardrobe"] = wardrobe
                    placements.append(placement)
            # Cast and actor actions stay separate; crowd-only scenes also avoid a foreground character lock.
            cast_absent = bool(sc.get("cast_absent"))
            if cast and not placements and not cast_absent:
                placement_issues.append("有具名 cast 但本幕未提供 placements，也未明示 cast_absent=true；場景未生成。")
                continue
            identity_split = bool(raw_placements) or bool(crowd) or cast_absent
            if placements:
                identity_tags = {
                    str(actor[key]).strip().lower() for actor in (cast or []) for key in ("id", "name")
                }
                actor_tags = {
                    _extract_tag_base(tag.strip())
                    for tag in [
                        *(tag for actor in (cast or []) for tag in actor["appearance"].split(",")),
                        *(tag for actor in (cast or []) for tag in actor.get("default_wardrobe", "").split(",")),
                        *(tag for actor in placements for tag in actor["action"].split(",")),
                        *(tag for actor in placements for tag in actor.get("wardrobe", "").split(",")),
                    ]
                    if tag.strip()
                }
                scoped_tags = actor_tags | identity_tags
                pos = ", ".join(tag.strip() for tag in pos.split(",") if tag.strip() and _extract_tag_base(tag.strip()) not in scoped_tags)
            if not identity_split and anchor and anchor.lower() not in pos.lower():
                pos = f"{anchor}, {pos}" if pos else anchor
            if not pos:
                placement_issues.append("本幕缺少有效共用場景正向提示詞，未套用通用畫面回退。")
                continue
            out.append(
                {
                    "scene_no": scene_no,
                    "title": str(sc.get("title") or f"第 {scene_no} 幕"),
                    "caption_zh": str(sc.get("caption_zh") or ""),
                    "character_beat": str(sc.get("character_beat") or "").strip(),
                    "positive_prompt": pos,
                    "negative_prompt": str(sc.get("negative_prompt") or DEFAULT_NEGATIVE_PROMPT),
                    "auto_settings": _parse_auto_settings(sc.get("auto_settings")),
                    **({"placements": placements} if placements else {}),
                    **({"crowd": crowd} if crowd else {}),
                    **({"cast_absent": True} if cast_absent else {}),
                    **({"placement_diagnostic": " ".join(dict.fromkeys(placement_issues))} if placement_issues else {}),
                }
            )
        return out

    def _fill_cast_prompt_weights(
        self, cast: list[dict[str, str]], *, on_progress: Any | None = None
    ) -> None:
        """Ask Gemma to emphasize existing features for roles it left unweighted."""
        candidates: dict[str, dict[int, str]] = {}
        tags_by_role: dict[str, list[str]] = {}
        for character in cast:
            appearance = character["appearance"]
            if re.search(r"\([^()]+:\s*\d+(?:\.\d+)?\s*\)", appearance):
                continue
            tags = [tag.strip() for tag in appearance.split(",") if tag.strip()]
            options = {
                index: tag for index, tag in enumerate(tags)
                if not re.search(r"[()\[\]:<>]", tag)
                and not re.fullmatch(r"solo|\d+\s*(?:man|men|woman|women|girls?|boys?|people)", tag, re.IGNORECASE)
            }
            if options:
                candidates[character["id"]] = options
                tags_by_role[character["id"]] = tags
        if not candidates:
            return

        instructions = (
            "替每位角色從他的既有外觀標籤中選一至三個最能辨識該角色的特徵並加權。"
            "每位列出的角色都要選，優先挑能區別其他角色的具體外貌，略過人數、畫質與風格。"
            "只依現有索引和實際特徵決定倍率（1.15 到 1.35），不可創造或改寫標籤。"
            '只輸出合法 JSON：{"weights":{"角色id":[[標籤索引,倍率]]}}。索引是輸入物件鍵對應的整數。'
        )
        try:
            raw = self._chat_completion(
                [
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": json.dumps(candidates, ensure_ascii=False)},
                ],
                temperature=0.15,
                max_tokens=120 + 50 * len(candidates),
                on_progress=on_progress,
            )
            weights = extract_json_object(raw).get("weights")
        except (ValueError, RuntimeError, requests.RequestException):
            return
        if not isinstance(weights, dict):
            return

        for character in cast:
            cast_id = character["id"]
            choices = weights.get(cast_id)
            if cast_id not in candidates or not isinstance(choices, list):
                continue
            options = candidates[cast_id]
            tags = tags_by_role[cast_id]
            chosen: set[int] = set()
            for choice in choices:
                if not isinstance(choice, list) or len(choice) != 2:
                    continue
                index, strength = choice
                if type(index) is not int or index not in options or index in chosen:
                    continue
                if not isinstance(strength, (int, float)) or not 1.15 <= strength <= 1.35:
                    continue
                tags[index] = f"({options[index]}:{strength:.2f})"
                chosen.add(index)
                if len(chosen) == 3:
                    break
            if chosen:
                character["appearance"] = ", ".join(tags)

    def plan_storyboard(
        self,
        user_request: str,
        *,
        scene_count: int = 3,
        character_bible: str = "",
        character_personality: str = "",
        global_negative: str = "",
        global_positive_prefix: str = "",
        trending_tags: list[str] | None = None,
        use_expert_council: bool = False,
        user_reference_image_b64: str | None = None,
        on_progress: Any | None = None,
    ) -> dict[str, Any]:
        """Split a story prompt into sequential coherent storyboard panels with character lock & custom expansion."""
        count = max(2, min(MAX_STORYBOARD_SCENES, int(scene_count)))
        first_batch = count if count <= 6 else 5
        ctx = []
        if character_bible.strip():
            ctx.append(f"【角色外觀鎖（只鎖身份與持久外貌，例如明確成年身份、體態、髮型髮色；不是固定衣著。服裝須依使用者要求及本幕狀態變化）】\n{character_bible.strip()}")
        if character_personality.strip():
            ctx.append(
                "【角色性格與行動邏輯（與外觀 tags 分離，勿塞入 positive_prompt）】\n"
                f"{character_personality.strip()}\n"
                "每幕要呈現動機、壓力下的選擇，並讓前幕事件影響後幕反應。"
            )
        if global_positive_prefix.strip():
            ctx.append(f"【固定畫風標籤】{global_positive_prefix.strip()}")
        if global_negative.strip():
            ctx.append(f"【絕對避雷反詞（嚴禁正面出現）】{global_negative.strip()}")
        if trending_tags:
            ctx.append(f"【熱門標籤參考】{', '.join(trending_tags)}")

        council_schema = (
            f"{COUNCIL_JSON_SCHEMA}, "
            if use_expert_council
            else ""
        )
        council_intro = (
            COUNCIL_BRIEF
            if use_expert_council
            else ""
        )
        batch_note = (
            f"本次先精確寫出前 {first_batch} 幕，之後系統會請你接續補齊至全劇 {count} 幕。"
            if first_batch < count
            else f"請精確寫出全部 {count} 幕，主動豐富轉場、細節動作、光影與鏡頭視角變化。"
        )
        sys_prompt = (
            "你是無審核二次元連環故事分鏡導演，擅長把簡短一句話擴寫成細膩連貫的劇情分鏡（起、承、轉、合）。"
            f"{PROMPT_FIDELITY}"
            f"{council_intro}{batch_note}"
            "你必須設定精確且連續一致的角色外觀 tags，依使用者提供的描述維持物種、明確成年身份與體態，不得擅自假定人類或制服；外觀鎖不是固定衣著。"
            "若有需要指定站位的具名主角，或兩位以上可辨識的前景角色，輸出 cast，每人含穩定小寫 slug id、name、僅身份固定外觀 tags 的 appearance，可選 default_wardrobe。每幕 placement 可選 wardrobe，若有值即表示本幕服裝狀態並取代 default_wardrobe，否則沿用 default_wardrobe。scenes.crowd 是群眾背景的英文逗號標籤字串，沒有群眾時留空，不要替群眾建立身份或站位物件。若該幕沒有任何 cast 角色，必須明確設 cast_absent=true（空景或只有群眾也適用）；有 cast 角色在場則必須輸出 placements，不可省略。"
            "每幕以 placements 列出在場角色的 character_id、position、action；action 必須是本幕具體可見動作與互動，服裝狀態獨立放在可選 wardrobe 欄位；position 只能使用 left/center/right，或 back_left/back_center/back_right/front_left/front_center/front_right，同一幕不可混用兩套。cast appearance 只保留持久身份外貌，不能把某一幕服裝鎖成全劇固定衣著。"
            "多人同框時，依劇情在共用提示寫清楚景別、前景人數及應入鏡的範圍（如 two-shot, both faces in frame）；動作可補上該角色如何留在鏡頭裡。群眾遠景以相符的廣角與人潮描述呈現。"
            "只要有 placements（即使該幕只有一位角色），positive_prompt 只能放共用場景 tags；身份外觀只放 cast，動作與互動只放 placements。沒有多人身份需求時保留舊式單主角 character_anchor 與 prompt 流程。外觀 tags 絕對不要寫 solo。"
            "重要事件的 character_beat 請寫可見反應、角色做出的選擇，以及對下一幕的影響（60 字內）。"
            "每幕 positive_prompt 請使用精簡的 Danbooru 逗號標籤，只寫共用場景、光線與構圖；使用 placements 時不得把人物外觀或個別動作混入 positive_prompt。只輸出單一合法 JSON：\n"
            f'{{{council_schema}"story_title": "故事標題", "reply": "親切繁中導讀", '
            '"character_anchor": "依使用者提供主角設定的外觀標籤", '
            '"cast": [{"id": "friend-a", "name": "角色名稱", "appearance": "僅身份固定外觀英文 tags", "default_wardrobe": "可選，預設服裝 tags"}], '
            '"scenes": [{"scene_no": 1, "title": "幕標題", "caption_zh": "20字內劇情旁白", "character_beat": "反應／選擇／影響", '
            '"positive_prompt": "簡潔 Danbooru 英文標籤（有 placements 時僅共用場景 tags）", "negative_prompt": "英文反詞", '
            '"placements": [{"character_id": "friend-a", "position": "left", "action": "gaming, laughing", "wardrobe": "可選，本幕服裝狀態 tags"}], "cast_absent": false, "crowd": "", '
            '"auto_settings": {"steps": 28, "cfg_scale": 6.0}}]}'
        )
        user_text = "\n\n".join(ctx + [f"【故事需求（全劇共 {count} 幕，先寫第 1～{first_batch} 幕，保持同一位主角）】\n{user_request}"])
        storyboard_max_tokens = (
            min(3600, 1100 + first_batch * 460)
            if use_expert_council
            else min(2600, 700 + first_batch * 280)
        )
        raw = self._chat_completion(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": self._director_user_content(user_text, user_reference_image_b64)},
            ],
            temperature=0.45,
            max_tokens=storyboard_max_tokens,
            timeout=360.0,
            on_progress=on_progress,
        )
        parsed = extract_json_object(raw)
        raw_cast = parsed.get("cast")
        cast: list[dict[str, str]] = []
        if isinstance(raw_cast, list):
            used_ids: set[str] = set()
            for item in raw_cast:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                appearance = str(item.get("appearance") or "").strip()
                raw_id = str(item.get("id") or name or "character").strip().lower()
                slug = "".join(ch if ch.isascii() and (ch.isalnum() or ch in "-_") else "-" for ch in raw_id)
                slug = "-".join(part for part in slug.replace("_", "-").split("-") if part)
                if not slug or not appearance:
                    continue
                candidate = slug
                suffix = 2
                while candidate in used_ids:
                    candidate = f"{slug}-{suffix}"
                    suffix += 1
                used_ids.add(candidate)
                entry = {"id": candidate, "name": name or candidate, "appearance": appearance}
                default_wardrobe = str(item.get("default_wardrobe") or "").strip()
                if default_wardrobe:
                    entry["default_wardrobe"] = default_wardrobe
                cast.append(entry)
                if len(cast) == 6:
                    break
        anchor = str(parsed.get("character_anchor") or "").strip() or character_bible.strip()
        if character_bible.strip() and character_bible.strip().lower() not in anchor.lower():
            anchor = f"{character_bible.strip()}, {anchor}" if anchor else character_bible.strip()
        # Strip standalone `solo` from character_anchor so multi-entity / ghost scenes never fight the lock
        anchor_tokens = [" ".join(t.strip().split()) for t in anchor.split(",") if t.strip() and t.strip().lower() != "solo"]
        anchor = ", ".join(anchor_tokens)
        story_title = str(parsed.get("story_title") or user_request[:24])
        reply = str(parsed.get("reply") or f"已為主人展開為 {count} 幕連環分鏡，開拍囉！")

        scenes = self._normalize_storyboard_batch(
            parsed.get("scenes"),
            start_no=1,
            limit=count,
            anchor=anchor,
            cast=cast,
        )
        raw_first_scenes = parsed.get("scenes")
        if cast and isinstance(raw_first_scenes, list) and len(scenes) < min(len(raw_first_scenes), first_batch):
            repair_text = (
                f"原始完整故事需求：{user_request}\n"
                f"全劇 {count} 幕，現在輸出前 {first_batch} 幕。固定 cast（id、appearance、default_wardrobe 不可變）：{json.dumps(cast, ensure_ascii=False)}\n"
                "前一批有場景缺少有效 placements 或 cast_absent=true；請逐幕補齊具名角色站位、可見動作與必要衣著狀態。每幕 positive_prompt 非空。只能依需求安排衣著，不可把外觀鎖當固定服裝。\n"
                f"待修 scenes：{json.dumps(raw_first_scenes, ensure_ascii=False)}\n"
                '只輸出合法 JSON：{"scenes": [{"scene_no": 1, "title": "幕標題", "caption_zh": "旁白", "character_beat": "反應／選擇／影響", "positive_prompt": "非空場景 tags", "placements": [{"character_id": "既有 id", "position": "left", "action": "可見動作與互動", "wardrobe": "可選，本幕服裝狀態"}], "cast_absent": false, "crowd": ""}]} '
            )
            repair_raw = self._chat_completion(
                [
                    {"role": "system", "content": "你是分鏡資料修復器，只修正 schema 與缺失角色，不得刪除原需求。"},
                    {"role": "user", "content": repair_text},
                ],
                temperature=0.1,
                max_tokens=storyboard_max_tokens,
                timeout=360.0,
                on_progress=on_progress,
            )
            try:
                repaired = extract_json_object(repair_raw)
                repaired_scenes = self._normalize_storyboard_batch(
                    repaired.get("scenes"), start_no=1, limit=first_batch, anchor=anchor, cast=cast
                )
                if len(repaired_scenes) > len(scenes):
                    scenes = repaired_scenes
            except Exception:
                pass
        if not scenes:
            raise ValueError("導演未能拆出有效分鏡場景")

        # Chunked continuation batches when user asks for > first_batch scenes (up to 24 scenes)
        continuation_issue = ""
        for _batch in range(8):
            if len(scenes) >= count:
                break
            need = min(5, count - len(scenes))
            start_no = len(scenes) + 1
            prev_summary = "\n".join(
                f"- 第 {s['scene_no']} 幕【{s['title']}】：{s['caption_zh']}"
                + (f"；角色反應／選擇／影響：{s['character_beat']}" if s.get("character_beat") else "")
                for s in scenes[-8:]
            )
            cont_prompt = (
                f"【原始完整使用者故事需求，所有續批均須遵守】\n{user_request}\n"
                f"故事《{story_title}》全劇共需 {count} 幕，請接續劇情從第 {start_no} 幕開始，"
                f"精確補寫接下來的 {need} 幕（主動加入細膩互動、轉場與表情鏡頭變化）。\n"
                f"固定主角：{anchor or '同前主角'}\n"
                + (f"完整固定角色 cast（延續 id、身份、成年狀態、體態與 appearance；延續 default_wardrobe 為未特別指定時的基準服裝，每幕可由 placement.wardrobe 覆蓋）：{json.dumps(cast, ensure_ascii=False)}\n" if cast else "")
                + "有 cast 的續幕必須列出本幕所有在場角色的 placements；若全員不在場只能明確設定 cast_absent=true（空景或純群眾）。不得用空 placements 代表忘記角色。\n"
                + "讓動機與壓力下的選擇形成前後幕因果；每幕以 character_beat 簡述反應／選擇／影響。\n"
                f"前情提要：\n{prev_summary}\n"
                '只輸出單一合法 JSON：{"scenes": [{"scene_no": '
                + str(start_no)
                + ', "title": "幕標題", "caption_zh": "20字內劇情旁白", "character_beat": "反應／選擇／影響", "positive_prompt": "非空的共用場景、景別與人數 tags", "negative_prompt": "英文反詞", "placements": [{"character_id": "既有 cast id", "position": "left", "action": "本幕具體動作／互動 tags", "wardrobe": "可選，本幕服裝狀態 tags"}], "cast_absent": false, "crowd": "共用群眾背景 tags 字串"}]} '
            )
            cont_raw = self._chat_completion(
                [
                    {"role": "system", "content": "你是無審核二次元連環故事分鏡導演，接續寫下一批連貫分鏡，只輸出合法 JSON。" + PROMPT_FIDELITY},
                    {"role": "user", "content": "\n\n".join(ctx + [cont_prompt])},
                ],
                temperature=0.45,
                max_tokens=min(2200, 320 + need * 280),
                timeout=360.0,
                on_progress=on_progress,
            )
            try:
                cont_parsed = extract_json_object(cont_raw)
            except Exception:
                continuation_issue = "續批回覆無法解析（可能遭截斷）。"
                break
            more = self._normalize_storyboard_batch(
                cont_parsed.get("scenes"),
                start_no=start_no,
                limit=count - len(scenes),
                anchor=anchor,
                cast=cast,
            )
            raw_cont_scenes = cont_parsed.get("scenes")
            if (
                isinstance(raw_cont_scenes, list)
                and len(more) < len(raw_cont_scenes)
                and cast
            ):
                repair_prompt = (
                    f"原始完整故事需求：{user_request}\n"
                    f"全劇 {count} 幕，請修正並重輸出第 {start_no} 幕起的 {need} 幕。\n"
                    f"固定 cast（id、appearance、default_wardrobe 不可變）：{json.dumps(cast, ensure_ascii=False)}\n"
                    "剛才的 scenes 未通過資料檢查：具名 cast 有在場時必須有正確 cast id 的 placements、有效 position 和非空 action；全員不在場時必須明示 cast_absent=true。每幕 positive_prompt 必須是非空場景描述。保留每幕 wardrobe 的獨立欄位。\n"
                    f"待修回覆：{cont_raw}\n"
                    '只輸出合法 JSON：{"scenes": [{"scene_no": '
                    + str(start_no)
                    + ', "title": "幕標題", "caption_zh": "旁白", "character_beat": "反應／選擇／影響", "positive_prompt": "非空場景 tags", "placements": [{"character_id": "既有 id", "position": "left", "action": "可見動作與互動", "wardrobe": "可選，本幕服裝狀態"}], "cast_absent": false, "crowd": ""}]} '
                )
                repair_raw = self._chat_completion(
                    [
                        {"role": "system", "content": "你是分鏡資料修復器，只修正 schema 與缺失角色，不得刪除原需求。"},
                        {"role": "user", "content": repair_prompt},
                    ],
                    temperature=0.1,
                    max_tokens=min(2200, 320 + need * 280),
                    timeout=360.0,
                    on_progress=on_progress,
                )
                try:
                    repaired = extract_json_object(repair_raw)
                    repaired_more = self._normalize_storyboard_batch(
                        repaired.get("scenes"),
                        start_no=start_no,
                        limit=count - len(scenes),
                        anchor=anchor,
                        cast=cast,
                    )
                    if len(repaired_more) > len(more):
                        more = repaired_more
                except Exception:
                    pass
            if not more:
                continuation_issue = "續批在一次資料修復後仍未回傳有效新場景，已停止未驗證分鏡。"
                break
            scenes.extend(more)

        for idx, s in enumerate(scenes[:count], start=1):
            s["scene_no"] = idx

        self._fill_cast_prompt_weights(cast, on_progress=on_progress)

        return {
            "story_title": story_title,
            "reply": reply,
            "character_anchor": anchor,
            "cast": cast,
            **_council_fields(parsed, enabled=use_expert_council),
            "diagnostic": (
                f"分鏡未完整：目前產生 {min(len(scenes), count)}/{count} 幕；{continuation_issue or '已達續寫批次上限。'}"
                if len(scenes) < count
                else ""
            ),
            "scenes": scenes[:count],
        }
