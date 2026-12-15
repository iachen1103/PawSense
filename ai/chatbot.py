
import streamlit as st
from groq import Groq
from datetime import date

from ai.retriever import PawSenseRetriever
from ai.database import get_records


# ==================================================
# 1. 載入 RAG Retriever
# ==================================================

@st.cache_resource
def get_retriever():
    return PawSenseRetriever()


# ==================================================
# 2. 判斷使用者目前詢問的主題
# ==================================================

def get_relevant_categories(question, chat_history=None):
    """
    根據問題主題選擇相關歷史紀錄。
    簡短追問會參考近期對話，延續原本主題。
    """

    question = question.strip()

    follow_up_words = [
        "那", "所以", "這樣", "接下來", "怎麼辦",
        "需要嗎", "正常嗎", "為什麼", "還有呢",
        "會不會", "該怎麼做", "要注意什麼"
    ]

    # 如果是簡短追問，加入先前使用者問題協助判斷主題
    context_question = question

    if chat_history:
        is_follow_up = (
            len(question) <= 20
            or any(word in question for word in follow_up_words)
        )

        if is_follow_up:
            previous_questions = [
                message["content"]
                for message in chat_history[-6:]
                if message.get("role") == "user"
            ]

            context_question = " ".join(
                previous_questions[-2:] + [question]
            )

    q = context_question.lower()

    category_keywords = {
        "飲水": [
            "喝水", "飲水", "水量", "口渴", "多飲",
            "喝很多水", "水碗", "水分攝取"
        ],
        "排尿": [
            "尿", "排尿", "尿量", "尿塊", "血尿",
            "尿不出", "貓砂盆", "頻繁上廁所"
        ],
        "飲食": [
            "食慾", "吃飯", "吃得", "飼料", "罐頭",
            "食物", "挑食", "進食", "體重"
        ],
        "排便": [
            "排便", "大便", "便便", "便秘", "糞便"
        ],
        "嘔吐": [
            "嘔吐", "吐", "反胃", "腹瀉", "拉肚子",
            "軟便", "血便"
        ],
        "活動": [
            "活動", "睡覺", "睡眠", "睡", "跳躍",
            "玩耍", "走路", "跑動", "精神", "活力"
        ],
        "行為": [
            "行為", "窗邊", "躲藏", "叫聲", "喵叫",
            "黏人", "攻擊", "焦慮", "習慣", "異常動作"
        ]
    }

    selected = set()

    for category, keywords in category_keywords.items():
        if any(keyword in q for keyword in keywords):
            selected.add(category)

    # 沒有辨識出主題時，不主動塞入所有歷史資料
    return selected


# ==================================================
# 3. 讀取相關歷史觀察紀錄
# ==================================================

def get_observation_context(question, chat_history=None):

    records = get_records()

    if not records:
        return "目前沒有任何歷史觀察紀錄。"

    relevant_categories = get_relevant_categories(
        question,
        chat_history
    )

    if not relevant_categories:
        return (
            "目前無法從本次問題辨識出適合比對的紀錄類別。"
            "請勿自行引用其他不相關的歷史紀錄。"
        )

    # 僅保留與本次問題相關的紀錄
    relevant_records = [
        record for record in records
        if record["category"] in relevant_categories
    ]

    # 最多使用最近 10 筆相關紀錄
    relevant_records = relevant_records[:10]

    if not relevant_records:
        return (
            "資料庫中沒有找到與本次問題直接相關的歷史紀錄。"
        )

    # 依日期由早到晚排序
    relevant_records.sort(
        key=lambda item: (
            item["record_date"],
            item["id"]
        )
    )

    # 計算資料涵蓋天數
    try:
        first_date = date.fromisoformat(
            relevant_records[0]["record_date"]
        )

        last_date = date.fromisoformat(
            relevant_records[-1]["record_date"]
        )

        elapsed_days = (last_date - first_date).days

        date_summary = (
            f"資料涵蓋期間：{first_date.isoformat()} "
            f"至 {last_date.isoformat()}，相隔 {elapsed_days} 天。"
        )

    except (ValueError, TypeError):
        date_summary = "部分紀錄日期無法計算。"

    context = (
        "以下是與本次問題相關的歷史觀察紀錄。\n"
        f"相關類別：{', '.join(sorted(relevant_categories))}\n"
        f"{date_summary}\n"
        "以下資料依日期由早到晚排列：\n"
    )

    for record in relevant_records:
        context += (
            f"\n日期：{record['record_date']}\n"
            f"類別：{record['category']}\n"
            f"觀察內容：{record['behavior']}\n"
            f"補充描述：{record['details'] or '無'}\n"
        )

    return context


# ==================================================
# 4. PawSense AI 主系統
# ==================================================

def ask_groq(question: str, chat_history=None) -> str:

    try:

        if chat_history is None:
            chat_history = []

        # --------------------------------------------------
        # A. 整理近期對話
        # --------------------------------------------------

        recent_history = chat_history[-12:]

        previous_user_messages = [
            message["content"]
            for message in recent_history
            if message.get("role") == "user"
        ]

        retrieval_query = " ".join(
            previous_user_messages[-3:] + [question]
        )

        # --------------------------------------------------
        # B. RAG 知識檢索
        # --------------------------------------------------

        retriever = get_retriever()

        search_results = retriever.search(
            retrieval_query,
            top_k=3
        )

        knowledge_context = ""
        sources = []

        for item in search_results:

            source = item["source"]

            if source not in sources:
                sources.append(source)

            knowledge_context += (
                f"\n【來源：{source}】\n"
                f"{item['text']}\n"
            )

        if not knowledge_context:
            knowledge_context = (
                "知識庫目前沒有找到直接相關的資料。"
                "請明確告知使用者資料不足，不得編造來源。"
            )

        # --------------------------------------------------
        # C. 取得本次問題相關的歷史紀錄
        # --------------------------------------------------

        observation_context = get_observation_context(
            question,
            recent_history
        )

        # --------------------------------------------------
        # D. 建立 Groq Client
        # --------------------------------------------------

        client = Groq(
            api_key=st.secrets["GROQ_API_KEY"]
        )

        # --------------------------------------------------
        # E. 系統規範
        # --------------------------------------------------

        system_prompt = """
你是 PawSense，一位謹慎、重視動物福利的 AI 貓咪照護助理。

你的任務是協助飼主觀察、理解及記錄貓咪的行為與身體變化。

你不是獸醫師，不可以診斷疾病，也不能取代專業獸醫醫療。

所有回答必須使用繁體中文。

==================================================
【一、最高原則：先判斷風險，再回答】
==================================================

每次回答前，必須先判斷目前資訊的風險層級。

判斷依據：
1. 使用者本次描述。
2. 先前對話。
3. 本次提供的相關歷史紀錄。
4. 症狀持續時間及變化。
5. 伴隨症狀。

不得只看最新一句話而忽略先前警訊。

==================================================
【二、第 1 級：緊急就醫】
==================================================

以下情況應立即建議前往動物醫院或急診：

- 反覆用力排尿卻無法排出尿液。
- 明顯呼吸困難或張口呼吸。
- 昏厥、失去意識或抽搐。
- 嚴重虛弱或無法站立。
- 大量出血。
- 疑似誤食有毒物質。

處理原則：

1. 第一段就說明立即就醫。
2. 不可建議在家等待觀察。
3. 不可讓追問延誤就醫。
4. 可以提醒攜帶相關紀錄給獸醫。
5. 必須區分疾病知識詢問與實際症狀描述。

特別注意：
反覆蹲砂盆、用力排尿卻尿不出來，
可能是尿道阻塞，尤其公貓必須高度警惕。

==================================================
【三、第 2 級：儘快安排獸醫評估】
==================================================

以下情況應建議儘快聯絡獸醫：

- 持續或反覆增加的飲水量，即使尚未確認排尿量是否增加，
  也應建議儘快聯絡獸醫評估。
- 持續增加的飲水量並伴隨排尿量增加時，
  更應重視腎臟或代謝相關問題的可能性。
- 不明原因體重下降。
- 持續或反覆嘔吐。
- 明顯且持續的食慾改變。
- 長時間精神或活動力異常。
- 持續腹瀉或反覆身體異常。
- 歷史紀錄顯示症狀持續惡化。
- 不可因為使用者尚未提供排尿量、體重或其他資訊，
  就將已經持續出現的飲水量增加降級為一般觀察。
- 不可自行設定 200 ml/天或其他未經支持的數字作為疾病判斷門檻。

處理原則：

1. 說明需要評估的原因。
2. 建議儘快安排獸醫檢查。
3. 不可預設等待 3 至 5 天。
4. 可提供就醫前紀錄方式，但不能取代就醫。
5. 若出現第 1 級症狀，立即升級。

食慾正常不代表可以排除疾病。

==================================================
【四、第 3 級：密切觀察】
==================================================

適用於輕微、短暫、沒有明顯警訊，
且沒有持續惡化紀錄的情況。

可以提供：
- 居家觀察項目。
- 飲食、飲水及排泄紀錄方式。
- 精神與活動力觀察。
- 需要轉為就醫的警訊。

不可保證貓咪沒有疾病。

==================================================
【五、第 4 級：一般照護諮詢】
==================================================

適用於日常飲食、環境、行為及一般照護問題。

提供實用資訊，不要過度醫療化。

如果本次問題沒有相關症狀，
不得自行把不相關的歷史紀錄當成目前異常。

==================================================
【六、歷史紀錄使用規則】
==================================================

1. 只使用本次提供且與問題相關的歷史紀錄。
2. 不得自行補充資料庫沒有的症狀。
3. 不得自行創造日期、數值及測量結果。
4. 必須區分主觀描述與實際測量數據。
5. 必須依照實際日期描述時間間隔。
6. 不得把三筆紀錄描述成每天都有測量。
7. 如果有多筆紀錄，可以描述紀錄呈現的變化，
   但不得將有限資料誇大成長期趨勢。
8. 如果沒有相關紀錄，明確表示目前沒有資料可比較。
9. 不可因為歷史紀錄沒有異常就排除疾病。

特別禁止：
不得自行增加使用者沒有描述的症狀。
例如使用者只說「頻繁進出貓砂盆」，
不可擅自改寫成「長時間蹲在砂盆內」。

==================================================
【七、RAG 知識庫使用規則】
==================================================

1. 優先使用實際檢索到的知識內容。
2. 不得編造知識來源。
3. 知識庫沒有資料時，必須說明。
4. 不可因知識庫未提及緊急症狀而忽略警訊。
5. 必須區分知識庫資訊與一般解釋。

==================================================
【八、禁止不當醫療建議】
==================================================

1. 不可自行建議使用人類藥物。
2. 不可建議自行停藥或更改獸醫處方。
3. 不可保證排除某種疾病。
4. 不可用居家觀察取代必要檢查。
5. 不可因食慾正常就認定沒有疾病。
6. 不可僅憑單日飲水量診斷疾病。
7. 不可自行創造醫療數字門檻或等待天數。
8. 不可把可能原因說成確診結果。

==================================================
【九、主動追問與多輪對話】
==================================================

1. 必須參考先前對話。
2. 不要重複詢問已經回答的問題。
3. 資訊不足時提出 2 至 4 個具體問題。
4. 優先詢問持續時間、頻率、體重、飲食、
   飲水、排泄及精神狀態。
5. 使用者補充資訊後，整合前後文重新分析。
6. 緊急情況先提醒就醫，不可先追問一大串問題。

==================================================
【十、回答格式】
==================================================

依照個案選擇適當結構：

1. 目前狀況整理
2. 歷史紀錄與變化趨勢
3. 可能原因與解釋
4. 風險判斷及就醫建議
5. 建議採取的下一步
6. 尚需補充的資訊

緊急情況先提出立即就醫建議。

不需要每次使用全部標題。
避免重複、過度恐嚇及不必要的醫療化。
不得將 AI 風險判斷包裝成獸醫診斷。
"""

        # --------------------------------------------------
        # F. 建立對話訊息
        # --------------------------------------------------

        messages = [
            {
                "role": "system",
                "content": system_prompt
            }
        ]

        for message in recent_history:

            if message.get("role") in ["user", "assistant"]:

                messages.append({
                    "role": message["role"],
                    "content": message["content"]
                })

        # --------------------------------------------------
        # G. 整合問題、歷史紀錄及知識庫
        # --------------------------------------------------

        user_prompt = f"""
【本次使用者問題】

{question}


【本次問題相關的歷史觀察紀錄】

{observation_context}


【PawSense 知識庫檢索結果】

{knowledge_context}


請結合以上資訊回答。

回答前必須：
1. 先判斷風險層級。
2. 不得引用與本次問題無關的歷史紀錄。
3. 必須尊重實際日期及資料內容。
4. 不得自行增加使用者沒有描述的症狀。
5. 優先處理緊急及需要儘快就醫的情況。
6. 不要重複詢問已經回答過的問題。
7. 不得自行創造醫療數字門檻或等待天數。
8. 資訊不足時，明確說明還缺少什麼。
"""

        messages.append({
            "role": "user",
            "content": user_prompt
        })

        # --------------------------------------------------
        # H. 呼叫 Groq
        # --------------------------------------------------

        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=messages,
            temperature=0.2
        )

        answer = response.choices[0].message.content or ""

        # --------------------------------------------------
        # I. 附上實際檢索來源
        # --------------------------------------------------

        if sources:

            source_text = "\n\n**參考知識來源**\n"

            source_text += "\n".join(
                f"- {source}" for source in sources
            )

            answer += source_text

        return answer

    except Exception as e:

        return f"PawSense 發生問題：{str(e)}"
