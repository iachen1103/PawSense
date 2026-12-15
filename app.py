import streamlit as st
from datetime import date

from ai.chatbot import ask_groq
from ai.database import (
    init_db,
    add_record,
    get_records,
    update_record,
    delete_record
)


# ---------- 初始化 ----------
st.set_page_config(
    page_title="PawSense | AI Cat Care",
    page_icon="🐾",
    layout="wide"
)

init_db()

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

if "page_selection" not in st.session_state:
    st.session_state["page_selection"] = "首頁"


# ---------- 操作成功訊息 ----------
def show_record_message():
    message = st.session_state.pop("record_success_message", None)

    if message:
        st.success(message)


# ---------- 首頁跳轉至 AI 諮詢 ----------
def go_to_consultation():
    question = st.session_state.get("home_question", "").strip()

    if question:
        st.session_state["initial_question"] = question
        st.session_state["page_selection"] = "AI 貓咪諮詢"
        st.session_state["home_question_error"] = False
    else:
        st.session_state["home_question_error"] = True


# ---------- AI 問題處理 ----------
def process_question(question):
    question = question.strip()

    if not question:
        return

    history_for_ai = st.session_state["chat_history"].copy()

    st.session_state["chat_history"].append({
        "role": "user",
        "content": question
    })

    with st.spinner("PawSense 正在思考中……"):
        answer = ask_groq(question, history_for_ai)

    st.session_state["chat_history"].append({
        "role": "assistant",
        "content": answer
    })


# ---------- 視覺設定 ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Noto Sans TC', sans-serif;
}

.stApp {
    background-color: #F7F6F0;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

section[data-testid="stSidebar"] {
    background-color: #E9EEE5;
}

.hero {
    background: #344C40;
    padding: 42px;
    border-radius: 22px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    margin-bottom: 12px;
}

.hero p {
    color: #E1E9DF;
    font-size: 16px;
}

.section-title {
    color: #344C40;
    font-size: 23px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 12px;
}

.feature-card {
    background: white;
    padding: 23px;
    border-radius: 16px;
    border: 1px solid #E8E8DF;
    min-height: 145px;
}

.feature-card h3 {
    color: #344C40;
    font-size: 19px;
}

.feature-card p {
    color: #777C72;
    font-size: 14px;
}

.notice {
    background: #F0EBDD;
    padding: 18px;
    border-radius: 12px;
    color: #665D48;
    font-size: 13px;
}

.stButton > button,
.stFormSubmitButton > button {
    background-color: #536F5D;
    color: white;
    border-radius: 10px;
    border: none;
    min-height: 43px;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #344C40;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# ---------- 側邊欄 ----------
with st.sidebar:
    st.markdown("## 🐾 PawSense")
    st.caption("AI CAT CARE ASSISTANT")
    st.divider()

    page = st.radio(
        "功能選單",
        ["首頁", "AI 貓咪諮詢", "行為觀察紀錄", "照護知識"],
        key="page_selection",
        label_visibility="collapsed"
    )

    st.divider()
    st.caption("讓我們更了解牠。")


# ---------- 首頁 ----------
if page == "首頁":

    st.markdown("""
    <div class="hero">
        <h1>每一個小變化，都值得被理解。</h1>
        <p>
        PawSense 結合 AI 與可靠的貓咪照護知識，
        協助飼主觀察、理解並記錄貓咪的日常變化。
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">PawSense 能為你做什麼？</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>🔍 行為觀察</h3>
            <p>分析貓咪的日常行為，了解可能的原因與變化。</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3>📝 照護紀錄</h3>
            <p>記錄飲水、飲食、活動與其他值得留意的資訊。</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="feature-card">
            <h3>🧠 AI 智慧諮詢</h3>
            <p>結合照護知識來源，提供分析與主動追問。</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">開始了解你的貓咪</div>',
        unsafe_allow_html=True
    )

    with st.container(border=True):
        st.markdown("### 🐱 今天有什麼想了解的？")
        st.write("描述貓咪最近的行為或身體變化。")

        question = st.text_area(
            "問題描述",
            placeholder="例如：我的貓咪最近突然變得很愛喝水，而且喝水量明顯增加……",
            height=110,
            label_visibility="collapsed",
            key="home_question"
        )

        st.button(
            "前往 AI 貓咪諮詢",
            use_container_width=True,
            on_click=go_to_consultation
        )

        if st.session_state.pop("home_question_error", False):
            st.warning("請先描述貓咪的情況。")

    st.markdown("""
    <div class="notice">
    <b>重要提醒</b><br>
    PawSense 是日常觀察與照護資訊輔助工具，
    並非獸醫診斷工具。若貓咪出現明顯異常或緊急症狀，
    請尋求獸醫師協助。
    </div>
    """, unsafe_allow_html=True)


# ---------- AI 貓咪諮詢 ----------
elif page == "AI 貓咪諮詢":

    st.title("🧠 AI 貓咪諮詢")
    st.write("描述貓咪的行為與身體變化，讓 PawSense 協助你分析。")

    if st.session_state.get("initial_question"):
        initial_question = st.session_state.pop("initial_question")
        process_question(initial_question)

    col1, col2 = st.columns([5, 1])

    with col1:
        st.caption("PawSense 會參考先前對話，持續理解貓咪的狀況。")

    with col2:
        if st.button("清除對話", use_container_width=True):
            st.session_state["chat_history"] = []
            st.rerun()

    st.divider()

    for message in st.session_state["chat_history"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    with st.form("consultation_form", clear_on_submit=True):
        question = st.text_area(
            "問題描述",
            placeholder="例如：我的貓咪最近突然變得很愛喝水……",
            height=130
        )

        submitted = st.form_submit_button(
            "送出問題",
            use_container_width=True
        )

    if submitted:
        if question.strip():
            process_question(question)
            st.rerun()
        else:
            st.warning("請先輸入想詢問的內容。")

    st.caption("提醒：PawSense 提供照護資訊輔助，不能取代獸醫師診斷。")


# ---------- 行為觀察紀錄 ----------
elif page == "行為觀察紀錄":

    st.title("📝 行為觀察紀錄")
    st.write("記錄值得留意的日常變化，建立貓咪的照護歷史。")

    # 顯示新增、修改或刪除後的成功訊息
    show_record_message()

    categories = [
        "飲水", "飲食", "排尿", "排便",
        "活動", "嘔吐", "行為", "其他"
    ]

    # ---------- 新增紀錄 ----------
    st.markdown("### ✏️ 新增觀察紀錄")

    with st.form("behavior_form", clear_on_submit=True):

        record_date = st.date_input("觀察日期")

        category = st.selectbox(
            "觀察類別",
            categories
        )

        behavior = st.text_input(
            "觀察到的行為",
            placeholder="例如：今天喝水量明顯增加"
        )

        details = st.text_area(
            "補充描述",
            placeholder="例如：今天大約喝了 200 ml，排尿次數也比平常多。"
        )

        submitted = st.form_submit_button(
            "儲存紀錄",
            use_container_width=True
        )

    if submitted:
        if behavior.strip():
            try:
                add_record(
                    record_date.isoformat(),
                    category,
                    behavior.strip(),
                    details.strip()
                )

                st.session_state["record_success_message"] = "觀察紀錄已成功儲存！"
                st.rerun()

            except Exception as e:
                st.error(f"儲存失敗：{e}")

        else:
            st.warning("請輸入觀察到的行為。")

    st.divider()

    # ---------- 歷史紀錄 ----------
    st.markdown("### 📖 歷史觀察紀錄")

    try:
        records = get_records()

        if records:
            st.caption(f"目前共有 {len(records)} 筆觀察紀錄。")

            for record in records:

                with st.container(border=True):

                    st.markdown(
                        f"**{record['record_date']}｜{record['category']}**"
                    )

                    st.write(record["behavior"])

                    if record["details"]:
                        st.caption(record["details"])

                    # ---------- 編輯紀錄 ----------
                    with st.expander("✏️ 修改這筆紀錄"):

                        with st.form(f"edit_form_{record['id']}"):

                            try:
                                original_date = date.fromisoformat(
                                    record["record_date"]
                                )
                            except ValueError:
                                original_date = date.today()

                            edited_date = st.date_input(
                                "觀察日期",
                                value=original_date,
                                key=f"edit_date_{record['id']}"
                            )

                            edited_category = st.selectbox(
                                "觀察類別",
                                categories,
                                index=(
                                    categories.index(record["category"])
                                    if record["category"] in categories
                                    else 0
                                ),
                                key=f"edit_category_{record['id']}"
                            )

                            edited_behavior = st.text_input(
                                "觀察到的行為",
                                value=record["behavior"],
                                key=f"edit_behavior_{record['id']}"
                            )

                            edited_details = st.text_area(
                                "補充描述",
                                value=record["details"] or "",
                                key=f"edit_details_{record['id']}"
                            )

                            update_submitted = st.form_submit_button(
                                "儲存修改",
                                use_container_width=True
                            )

                        if update_submitted:
                            if edited_behavior.strip():
                                try:
                                    update_record(
                                        record["id"],
                                        edited_date.isoformat(),
                                        edited_category,
                                        edited_behavior.strip(),
                                        edited_details.strip()
                                    )

                                    st.session_state["record_success_message"] = "紀錄已成功更新！"
                                    st.rerun()

                                except Exception as e:
                                    st.error(f"修改失敗：{e}")

                            else:
                                st.warning("觀察到的行為不能空白。")

                    # ---------- 刪除紀錄 ----------
                    if st.button(
                        "🗑️ 刪除紀錄",
                        key=f"delete_{record['id']}"
                    ):
                        try:
                            delete_record(record["id"])

                            st.session_state["record_success_message"] = "紀錄已成功刪除！"
                            st.rerun()

                        except Exception as e:
                            st.error(f"刪除失敗：{e}")

        else:
            st.info("目前還沒有觀察紀錄，新增第一筆紀錄吧！")

    except Exception as e:
        st.error(f"讀取紀錄失敗：{e}")


# ---------- 照護知識 ----------
elif page == "照護知識":

    st.title("📚 貓咪照護知識")
    st.write("PawSense 已建立初步的貓咪照護 RAG 知識庫。")

    st.markdown("""
    ### 目前知識庫涵蓋主題

    - 飲水量與排尿變化
    - 飲食、食慾與體重
    - 嘔吐與腹瀉
    - 行為與活動變化
    - 緊急症狀與就醫警訊
    """)

    st.info(
        "AI 諮詢時會檢索相關知識內容，並在回答中列出實際使用的來源檔案。"
    )

    st.caption(
        "知識庫提供一般照護資訊，不代表個別貓咪的診斷結果。"
    )