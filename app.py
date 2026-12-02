# 화면: 문제만 보이고, 채점 기준과 근거는 눌러야 펼쳐진다.
# 실행: python -m streamlit run app.py

import json
import re
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st

from quiz_core import make_quiz, history_entry, keywords_of, seen_lines, cited_lines

LOG_DIR = Path(__file__).parent / "logs"   # 회차마다 한 줄씩 남긴다 (git에는 올리지 않음)

st.title("수업 필기 복습 문제 출제기")
st.caption("대규모 언어모델 실습 수업 필기에서 찾은 내용으로만 문제를 냅니다.")

# history: 모델에게 다시 보낼 대화. 질문, 최종 답, 그리고 검색 낱말과 인용한 줄 원문만 남긴다.
#          검색 결과 전체는 다음 질문마다 다시 실리면 비용이 쌓여서 넣지 않는다.
# turns:   화면을 다시 그릴 때 쓸 기록. Streamlit은 입력이 들어올 때마다 이 파일을 처음부터 다시 실행한다.
if "history" not in st.session_state:
    st.session_state.history = []
if "turns" not in st.session_state:
    st.session_state.turns = []
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:8]   # 브라우저 탭마다 대화를 구분


def save_turn(request, result):
    """회차 하나를 logs/날짜.jsonl에 덧붙인다."""
    LOG_DIR.mkdir(exist_ok=True)
    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "session": st.session_state.session_id,
        "request": request,
        "text": result["text"],
        "tool_log": result["tool_log"],
        "input_tokens": result["input_tokens"],
    }
    with open(LOG_DIR / f"{datetime.now():%Y-%m-%d}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def split_quiz(text):
    """모델 답을 (머리말, [(문제, 채점 기준과 근거), ...])로 나눈다."""
    parts = re.split(r"(?=^### 문제)", text, flags=re.M)
    intro = "" if parts[0].startswith("### 문제") else parts[0]
    quizzes = []
    for part in parts:
        if not part.startswith("### 문제"):
            continue
        cut = re.search(r"^- 채점 기준", part, flags=re.M)
        if cut:
            quizzes.append((part[:cut.start()], part[cut.start():]))
        else:
            quizzes.append((part, ""))   # 형식이 어긋나면 통째로 보여 준다
    return intro, quizzes


def show_turn(turn):
    st.chat_message("user").write(turn["request"])
    with st.chat_message("assistant"):
        intro, quizzes = split_quiz(turn["text"])
        if intro.strip():
            st.markdown(intro)
        for question, answer in quizzes:
            st.markdown(question)
            if answer:
                with st.expander("채점 기준과 근거 보기"):
                    st.markdown(answer)
        unseen = [line for line in cited_lines(turn["text"], turn["seen"]) if line.endswith("(검색 결과에 없던 줄)")]
        if unseen:   # 모델이 받아 본 적 없는 줄을 근거로 적었다 (줄 번호가 틀렸을 수 있음)
            st.warning("근거로 적었지만 모델이 검색 결과로 받지 않은 줄:\n\n" + "\n\n".join(unseen))
        with st.expander(f"모델이 찾아 읽은 필기 (검색 {len(turn['tool_log'])}회)"):
            for args, found in turn["tool_log"]:
                st.write("검색 낱말:", ", ".join(keywords_of(args)))
                st.text(found)
        st.caption(f"이번 요청의 입력 토큰: {turn['input_tokens']:,}")


for turn in st.session_state.turns:
    show_turn(turn)

if request := st.chat_input("예: LSTM 게이트로 2문제 내줘"):
    with st.spinner("필기를 찾는 중..."):
        result = make_quiz(request, st.session_state.history)

    seen = seen_lines(result, st.session_state.history)
    st.session_state.history += history_entry(request, result, st.session_state.history)
    save_turn(request, result)
    turn = {"request": request, "seen": seen, **result}
    st.session_state.turns.append(turn)
    show_turn(turn)
