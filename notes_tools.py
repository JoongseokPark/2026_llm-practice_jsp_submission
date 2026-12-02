# 수업 필기(docs 폴더의 txt)를 찾아 읽는 도구
# 벡터 DB 없이, 글자가 들어 있는 줄을 그대로 찾는다.

from pathlib import Path
from langchain_core.tools import tool

DOCS_DIR = Path(__file__).parent / "docs"   # 이 파일 옆의 docs 폴더
MAX_RESULTS = 8                              # 너무 많이 돌려주면 모델 입력이 길어진다
AROUND = 2                                   # 찾은 줄 앞뒤로 몇 줄을 같이 보여 줄지


def date_order(path):
    # "LLM_9.23.txt" -> (9, 23). 이름순이면 10월이 9월보다 앞에 와서 날짜순으로 정렬한다.
    month, day = path.stem.split("_")[1].split(".")
    return (int(month), int(day))


@tool
def search_notes(keywords: list[str]) -> str:
    """수업 필기에서 낱말이 들어 있는 줄을 찾는다.
    문제를 만들기 전에 반드시 이 도구로 근거를 찾는다.

    Args:
        keywords: 찾을 낱말 목록. 하나라도 들어 있는 줄을 찾는다. 예: ["LSTM", "게이트"]
    """
    results = []

    for path in sorted(DOCS_DIR.glob("*.txt"), key=date_order):
        lines = path.read_text(encoding="utf-8").splitlines()
        shown_until = -1          # 이 파일에서 이미 보여 준 마지막 줄 번호

        for i, line in enumerate(lines):
            hit = False
            for word in keywords:
                if word.lower() in line.lower():
                    hit = True

            if hit and i > shown_until:      # 앞 결과에 이미 나온 줄이면 건너뜀
                start = max(0, i - AROUND, shown_until + 1)   # 앞 결과에 이미 나온 줄은 다시 싣지 않음
                end = min(len(lines), i + AROUND + 1)
                # 줄마다 번호를 붙여야 모델이 근거 줄 번호를 정확히 적을 수 있다
                snippet = "\n".join(f"{n + 1}: {lines[n]}" for n in range(start, end))
                results.append(f"[{path.name}]\n{snippet}")
                shown_until = end - 1

    if not results:
        return "필기에서 찾은 줄이 없음"

    if len(results) > MAX_RESULTS:
        header = f"찾은 곳 {len(results)}개 중 {MAX_RESULTS}개만 보여 줌. 낱말을 더 좁혀서 다시 찾을 수 있음.\n\n"
        return header + "\n\n".join(results[:MAX_RESULTS])

    return "\n\n".join(results)
