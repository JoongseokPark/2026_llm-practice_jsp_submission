# 대화가 이어질 때 기록에 무엇을 남기느냐에 따라 입력 토큰이 얼마나 달라지는지 잰다.
#   A (교수님 langchain_streamlit_tool.py 방식): 도구 요청·검색 결과까지 전부 다음 질문에 다시 보낸다.
#   B (app.py 방식): 질문과 최종 문제 글만 남긴다.
# 실행: python experiments/measure_history.py   (API 요금이 든다)

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from langchain_core.messages import HumanMessage, AIMessage
from quiz_core import make_quiz

REQUESTS = ["LSTM 게이트로 2문제 내줘", "어텐션으로 2문제 내줘", "트랜스포머 인코더로 2문제 내줘"]

for name in ["A", "B"]:
    history = []
    print(f"== {name}")
    for n, request in enumerate(REQUESTS, 1):
        result = make_quiz(request, history)
        print(f"  질문 {n}: 검색 {len(result['tool_log'])}회, 입력 토큰 {result['input_tokens']:,}, 기록 메시지 {len(history)}개")
        if name == "A":
            history += result["messages"]                       # 도구 결과까지 전부
        else:
            history += [HumanMessage(request), AIMessage(result["text"])]   # 질문과 답만
