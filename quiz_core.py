# 문제 출제 모델: 수업 필기를 도구로 찾아 읽고, 그 내용으로만 문제를 낸다.
# 화면(Streamlit) 없이 터미널에서도 돌릴 수 있는 핵심 부분.

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
import re
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage

from notes_tools import search_notes, DOCS_DIR

load_dotenv()   # 이 폴더의 .env에서 ANTHROPIC_API_KEY를 읽는다 (.env는 git에 올리지 않음)

llm = ChatAnthropic(model="claude-haiku-5-5", max_tokens=2048, timeout=60, max_retries=2)

TOOLS = {"search_notes": search_notes}          # 모델이 부르는 이름 -> 실제 함수
llm_with_tools = llm.bind_tools(list(TOOLS.values()))
# 도구 설명은 그대로 보내되 부르지는 못하게 한 모델 (마지막 답을 꼭 받기 위해)
llm_no_tools = llm.bind_tools(list(TOOLS.values()), tool_choice={"type": "none"})

MAX_STEPS = 5   # 도구를 부르고 다시 묻는 왕복을 최대 몇 번까지 할지

SYSTEM_PROMPT = """너는 '대규모 언어모델 실습' 수업의 복습 문제 출제자다.

규칙
1. 문제를 내기 전에 반드시 search_notes로 수업 필기를 찾는다. 네가 원래 알던 지식으로 문제를 내지 않는다.
   검색은 낱말을 한 번에 여러 개 넣어 한두 번에 끝낸다. 검색 결과는 매번 다시 보내져 비용이 쌓이기 때문이다.
2. 찾은 줄에 적힌 내용으로만 문제와 답을 만든다. 필기에 없는 내용은 답에 넣지 않는다.
3. 물음표로 끝나거나 '모르겠음', '이해 못함', '추가 학습 필요'처럼 학생이 아직 모른다고 적은 문장은 근거로 쓰지 않는다.
4. '[정정]'이 붙은 줄은 고친 문장을 따르고, '원래 필기'의 내용은 쓰지 않는다.
5. 원하는 주제가 필기에 없으면 문제를 지어내지 말고 "필기에 없는 주제"라고 말한다.
6. 대화 기록에서 '(프로그램이 붙인 기록)' 아래는 그 회차에 실제로 한 검색과 근거 줄 원문이다.
   앞에서 검색을 했는지는 이 기록으로 판단한다. 이 기록을 네 답에 따라 쓰지는 않는다.
   '(검색 결과에 없던 줄)'이 붙은 줄은 줄 번호가 잘못 적혔을 수 있으니 채점 근거로 쓰기 전에 search_notes로 확인한다.
7. 사용자가 앞에서 낸 문제의 답을 쓰면 채점한다. 그 문제의 채점 기준과 근거 원문을 기준으로 삼고,
   그것으로 모자랄 때만 search_notes로 더 찾는다.

문제마다 아래 형식으로 쓴다.
### 문제 N
(주관식 문제)
- 채점 기준: 답에 꼭 들어가야 할 내용 2~3개
- 근거: [LLM_9.23.txt 18-19] 처럼 파일 이름과 줄 번호만 쓴다. 여러 곳이면 [ ]를 따로 쓴다.

채점할 때는 아래 형식으로 쓴다.
### 채점: 문제 N
- 맞은 부분:
- 빠진 부분:
- 점수: 채점 기준 k개 중 m개
- 근거: [LLM_9.23.txt 18-19] 처럼 파일 이름과 줄 번호만 쓴다. 여러 곳이면 [ ]를 따로 쓴다.
"""


def make_quiz(request: str, history=None):
    """요청 하나를 처리한다.

    history: 앞선 대화. 질문과 최종 문제 글(HumanMessage, AIMessage)만 담는다.
    돌려주는 것: text(최종 답), tool_log(검색 기록), input_tokens(이번에 보낸 입력 토큰 합),
                 messages(이번 회차에 오간 메시지 전체 - 측정용)
    """
    history = history or []
    messages = [SystemMessage(SYSTEM_PROMPT)] + history + [HumanMessage(request)]
    tool_log = []      # 어떤 낱말로 찾았고 무엇이 나왔는지 (화면에 근거로 보여 줄 것)
    input_tokens = 0   # 왕복마다 다시 보내는 양을 더해서 비용을 본다

    for step in range(MAX_STEPS):
        ai = llm_with_tools.invoke(messages)
        input_tokens += ai.usage_metadata["input_tokens"]
        messages.append(ai)

        if not ai.tool_calls:          # 도구 요청이 없으면 이것이 최종 답
            break

        for call in ai.tool_calls:     # 모델이 요청한 도구를 우리 코드가 실행
            try:
                tool_msg = TOOLS[call["name"]].invoke(call)
            except Exception as error:
                # 모델이 인자를 틀리게 주면(예: 리스트 대신 글자 하나) 앱이 죽지 않고,
                # 틀렸다는 사실을 결과로 돌려줘서 모델이 고쳐 다시 부르게 한다.
                tool_msg = ToolMessage(f"도구 호출 오류: {error}", tool_call_id=call["id"])
            messages.append(tool_msg)  # 결과를 대화에 붙여서 다음 왕복에 모델이 읽게 함
            tool_log.append((call["args"], tool_msg.content))
    else:
        # 왕복을 다 썼으면 도구를 못 쓰게 막고, 지금까지 찾은 것으로 답하게 한다.
        messages.append(HumanMessage("검색 횟수를 다 썼다. 더 찾지 말고 지금까지 찾은 필기로만 문제를 내라."))
        ai = llm_no_tools.invoke(messages)
        input_tokens += ai.usage_metadata["input_tokens"]
        messages.append(ai)

    return {
        "text": ai.text,
        "tool_log": tool_log,
        "input_tokens": input_tokens,
        "messages": messages[1 + len(history):],   # 시스템 프롬프트와 앞선 대화를 뺀 이번 회차 몫
    }


# 근거 표기 [LLM_9.23.txt 8~10] 또는 [LLM_9.23.txt 18~19, 35]를 찾는 패턴
CITATION = re.compile(r"\[(LLM_[\d.]+\.txt)\s+([^\]]+)\]")   # 뒤에 "줄" 같은 글자가 붙어도 읽는다


def keywords_of(args):
    """도구 인자에서 검색 낱말 목록을 꺼낸다. 모델이 리스트 대신 글자 하나를 줬어도 목록으로."""
    words = args.get("keywords", [])
    return [words] if isinstance(words, str) else list(words)


def seen_lines(result, history):
    """모델이 실제로 받아 본 줄의 (파일, 줄 번호) 모음.
    이번 회차 검색 결과에 나온 줄 + 앞 회차 메모의 근거 원문에 실린 줄."""
    seen = set()
    for _, found in result["tool_log"]:
        name = None
        for line in found.splitlines():
            head = re.match(r"^\[(LLM_[\d.]+\.txt)\]$", line)
            if head:
                name = head.group(1)
                continue
            number = re.match(r"^(\d+): ", line)
            if name and number:
                seen.add((name, int(number.group(1))))
    for message in history:
        for name, n in re.findall(r"^(LLM_[\d.]+\.txt) (\d+): ", message.text, flags=re.M):
            seen.add((name, int(n)))
    return seen


def cited_lines(text, seen):
    """답에 적힌 근거 표기를 따라가 필기 원문 줄을 꺼낸다. 없는 파일·줄은 건너뛴다.
    모델이 받아 본 적 없는 줄이면 표시를 붙인다 (줄 번호를 잘못 적었을 수 있다)."""
    out = []
    for name, spans in CITATION.findall(text):
        path = DOCS_DIR / name
        if not path.exists():
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        for span in spans.split(","):
            a, _, b = re.sub(r"[^\d~-]", "", span).replace("-", "~").partition("~")
            if not a.isdigit():
                continue
            start, end = int(a), int(b) if b.isdigit() else int(a)
            for n in range(start, min(end, len(lines)) + 1):
                mark = "" if (name, n) in seen else " (검색 결과에 없던 줄)"
                line = f"{name} {n}: {lines[n - 1]}{mark}"
                if line not in out:          # 같은 줄을 여러 문제가 인용해도 한 번만
                    out.append(line)
    return out


def history_entry(request, result, history):
    """다음 회차에 다시 보낼 기록 한 쌍. 검색 결과 전체 대신 검색 낱말과 인용한 줄만 붙인다."""
    searches = [", ".join(keywords_of(args)) for args, _ in result["tool_log"]]
    memo = ["", "", "(프로그램이 붙인 기록)",
            f"검색 {len(searches)}회: " + (" / ".join(searches) if searches else "없음")]
    quoted = cited_lines(result["text"], seen_lines(result, history))
    if quoted:
        memo += ["근거 원문:"] + quoted
    return [HumanMessage(request), AIMessage(result["text"] + "\n".join(memo))]


if __name__ == "__main__":
    result = make_quiz(input("어떤 문제를 낼까요? "))
    for args, _ in result["tool_log"]:
        print("[도구 호출]", args)
    print(result["text"])
    print("입력 토큰 합계:", result["input_tokens"])
