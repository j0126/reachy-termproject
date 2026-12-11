"""규칙 기반 NLU (한국어·영어).

메뉴 어휘가 닫혀 있으므로 별칭 사전 + 퍼지 매칭으로 충분하다. LLM은 쓰지 않는다
(제안서 원칙: Rules decide, LLM only phrases). ASR 결과 텍스트 한 줄을 Intent 하나로 바꾼다.

규칙 밖의 말은 두 가지로 나눈다 (11/26 결정: 규칙 + 직원 안내).
- 알아들었지만 키오스크가 하면 안 되거나 못 하는 일 (알레르기·성분, 현금·쿠폰, 환불, 화장실·와이파이,
  직원을 찾는 말): out_of_scope / staff → FSM이 솔직하게 말하고 직원을 부른다. 지어내서 답하지 않는다.
- 못 알아들은 말: unknown → 되묻기 → 화면 권유 → (세 번째) 직원 호출.
메뉴에 없는 음료 요청(얼음 적게, 샷 추가 등)은 정해 둔 목록만 요청사항(notes)으로 받아 주문에 붙인다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from rapidfuzz import fuzz

from .menu import Menu

_HANGUL = re.compile(r"[가-힣]")
_PUNCT = re.compile(r"[\"'“”‘’.,!?~…·:;()\[\]{}]")


# Whisper가 받아 적는 표기를 메뉴·옵션 표기로 맞춘다. 12/1 E2(여러 메뉴 한 문장) 5번 중 3번 실패:
# "카페라테"(표준 표기)·"바니라라테"를 카페라떼·바닐라 라떼로 못 나눠 바닐라 라떼 두 잔이 담겼고, "2장과"·"1장"의 수량과
# "레글러"·"레길러"(빨리 말한 레귤러)를 못 읽어 다시 물었다. "장"은 수량 말 바로 뒤일 때만 잔으로 ("포장", "네 장바구니"는 그대로)
_SPELLING = [
    (re.compile(r"라테"), "라떼"),
    (re.compile(r"바니라"), "바닐라"),
    (re.compile(r"레글러|레길러|레걸러|래글러"), "레귤러"),
    (re.compile(r"(?<![가-힣])(한|두|세|네|다섯|[1-9])(\s?)장(?=$|[^가-힣]|과|와|이랑|랑|하고|에|이요|요|만|씩|으로|로|주|더)"),
     r"\1\2잔"),
]


def normalize(text: str) -> str:
    text = _PUNCT.sub(" ", text.lower())
    for pattern, repl in _SPELLING:
        text = pattern.sub(repl, text)
    return re.sub(r"\s+", " ", text).strip()


def compact(text: str) -> str:
    return text.replace(" ", "")


def is_korean(text: str) -> bool:
    return bool(_HANGUL.search(text))


@dataclass
class Intent:
    name: str
    text: str = ""
    lang: str = "ko"
    item: str | None = None
    qty: int | None = None
    temp: str | None = None
    size: str | None = None
    prefs: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None
    score: float = 0.0
    candidates: list[str] = field(default_factory=list)
    items: list[dict[str, Any]] = field(default_factory=list)   # 한 번에 말한 여러 메뉴 (2개 이상일 때만)
    notes: list[str] = field(default_factory=list)              # 요청사항 키 (NOTES: less_ice, extra_shot …)
    dine: str | None = None                                     # togo | here
    rejected_items: list[str] = field(default_factory=list)     # "아메리카노 말고 라떼"의 아메리카노
    ordinal: int | None = None                                  # "첫 번째 걸로" = 1, "오른쪽 거" = -1 (마지막)
    change: bool = False                                        # "바꿔 주세요" (장바구니에서 이름으로 고치기)
    more: bool = False                                          # "하나 더"
    bare: bool = False                                          # 메뉴 이름만 단독으로 ("라떼.", "라떼요")
    qty_mode: str | None = None                                 # change_qty: set(그 수량으로) | add(더) | remove(빼기)

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {"intent": self.name}
        for key in ("item", "qty", "temp", "size", "reason", "dine", "ordinal"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        for key in ("prefs", "candidates", "notes", "rejected_items"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        if self.items:
            out["items"] = [entry["item"] for entry in self.items]
        if self.change:
            out["change"] = True
        if self.more:
            out["more"] = True
        if self.score:
            out["score"] = round(self.score, 1)
        return out


# ---- 단어 목록 -------------------------------------------------------------
# 한글 구절은 공백을 뺀 문자열에서 부분 일치, 영어 구절은 단어 경계로 찾는다.
CANCEL = ["취소", "처음부터", "그만할게", "안살게", "cancel", "start over", "never mind", "nevermind"]
# "to take out"(포장)과 "얼음 빼고"(요청사항)는 해석 전에 먼저 떼어 내므로 여기의 "take out"·"빼"에 걸리지 않는다
REMOVE = ["빼", "삭제", "지워", "없애", "remove", "delete", "take out"]
RECOMMEND = ["추천", "뭐가맛있", "뭐마실", "뭐가좋", "골라줘", "골라주", "모르겠", "recommend", "suggest",
             "what's good", "what is good", "something good", "popular", "help me choose"]
# 단맛 불만은 따로 둔다: "너무 달지 않은 거"·"not too sweet"처럼 부정이면 불만이 아니라 취향(LESS_SWEET)이다
REJECT_SWEET = ["너무달", "달아요", "too sweet"]
REJECT = REJECT_SWEET + ["너무써", "써요", "다른거", "다른걸", "다른음료", "딴거", "별로", "too bitter", "something else", "another one",
                         "don't like", "do not like", "not that", "other one"]
CHECKOUT = ["결제", "계산", "그게다", "이게다", "다됐", "주문할게", "주문완료", "주문해", "주문넣", "이대로", "그대로",
            "주문할래", "주문하겠", "주문할께",  # 11/30: "어, 주문할래요."를 규칙이 몰라 LLM을 1 s 기다렸다
            "pay", "checkout", "check out",
            "that's all", "that is all", "that's it", "i'm done"]
ADD_MORE = ["더주문", "추가로", "추가할", "더시킬", "추가주문", "메뉴더", "더고를", "order more", "add another",
            "something more", "another drink"]
# 장바구니·완료 화면에서 "다른 메뉴도 주문하고 싶어요", "다른 거 시킬래요" = 메뉴를 더 고른다 (추천 중의 "다른 거요"는 거절)
OTHER_ITEM = ["다른메뉴", "다른거", "다른걸", "다른것", "다른음료", "딴거", "other drink", "something else"]
ORDER_VERB = ["주문", "시킬", "시키", "고를", "골라", "볼게", "보고", "살게", "order", "get", "pick"]
# 주문하는 말의 단서: 비슷한 소리로만 메뉴를 찾았을 때(퍼지 매칭) 이게 없는 긴 말은 주문으로 보지 않는다
# 시설·결제·직원 같은 규칙 밖의 일은 키오스크에게 묻거나 부탁하는 꼴일 때만 직원을 부른다. 일행끼리의 말 "아마 와이파이
# 문제인 것 같긴 한데 이 정도는."으로 직원을 불렀다 (11/30 19:19). 알레르기·성분은 꼴과 관계없이 항상 직원에게
REQUEST_CUE = ["요", "까", "니", "나요", "어디", "뭐", "뭔", "언제", "얼마", "있어", "있나", "있을", "돼", "되나", "될까",
               "가능", "알려", "해줘", "해주", "주세요", "줘", "부탁", "please", "where", "can", "could", "is there",
               "do you", "how", "what"]
# 말로 언어 바꾸기 ("잉글, 잉글."·"영어로 해줘"). 11/30 19:19: 두 번 말했는데 바뀌지 않았다. 일행끼리의 긴 말("영어로 하는 건
# 좋으려나요?")은 바꾸지 않게, 짧거나 부탁하는 꼴일 때만
LANG_EN = ["english", "잉글리시", "잉글리쉬", "잉글", "영어로", "영어로해", "영어로바꿔", "in english"]
LANG_KO = ["korean", "한국어로", "한국말로", "코리안", "in korean"]
_NOT_YES_KO = re.compile(r"그래(?:도|서|야|가지고|갖고|봤자|놓고)")  # "시청할까? 그래도."는 예가 아니다
ORDER_CUE = ORDER_VERB + ["주세요", "줘", "할게", "할께", "할래", "마실", "먹을", "하나", "한잔", "드릴", "please", "give",
                          "i'd like", "i would like", "i want", "can i", "could i", "i'll have", "i'll take"]
EXPLAIN = ["뭐예요", "뭐에요", "뭔가요", "뭔데", "뭐야", "무슨맛", "어떤맛", "맛이어때", "설명", "들어가",
           "what is", "what s", "whats", "tell me about", "what does", "taste like", "how does it taste"]
REPEAT = ["다시말", "뭐라고", "못들었", "again", "repeat", "pardon"]
HELP = ["도와", "어떻게해", "어떻게하", "help", "how do i"]
# "please" 단독은 넣지 않는다: "Water please"·"One moment please"가 결제 승인이 되면 안 된다 ("yes please"는 yes로 잡힘)
YES_EN = ["yes", "yeah", "yep", "sure", "ok", "okay", "correct", "right", "sounds good",
          "i'll take it", "i will take it", "that one", "this one", "i'll have that", "i'll take that", "i'll have it",
          "that please", "go ahead", "continue", "resume", "go on", "keep going"]
# "주세요·할게요"는 넣지 않는다: "물 주세요"가 결제 승인이 되면 안 된다. 이어서·계속 = 일시정지에서 이어 가기.
# "그거 주세요·이걸로 할게요"(가리키는 말)는 예로 본다: 추천·설명·품절 대안처럼 가리킬 메뉴가 있을 때 FSM이 그 메뉴로 받는다
YES_KO = ["맞아", "좋아", "그래", "그럴게", "부탁", "그걸로", "그거로", "이걸로", "이거로", "저걸로", "그거요", "이거요",
          "저거요", "그거주", "이거주", "저거주", "그걸주", "이걸주", "그거할", "이거할", "저거할", "그거마실", "그거먹",
          "이어서", "계속",
          # 11/29 21:49 시연 뒤: 못 알아듣던 긍정 대답과 추천 메뉴 담기 ("그럼 이거 추가해줘"가 무시됐다)
          "좋습", "좋네", "좋지", "좋다", "오케이", "당연", "물론", "그럼요", "그러자", "그러죠", "그렇게해", "그렇게할",
          "이거추가", "그거추가", "이걸추가", "그걸추가", "이거담", "그거담", "이걸담", "그걸담", "이거넣", "그거넣"]
NO_EN = ["no", "nope", "nah", "not really", "no thanks", "no thank you"]
NO_KO = ["아니", "아뇨", "싫어", "됐어", "괜찮아", "괜찮습니다"]
# 예 단어가 들어 있어도 부정인 말: "That's not correct", "안 맞아요"
NEGATED = ["not right", "not correct", "not okay", "not ok", "isn't right", "is not right", "wrong", "incorrect",
           "안맞", "틀렸", "틀려", "아닌데", "안좋", "별로", "좋지않", "안해", "안할"]
# 대답을 못 정한 말: 예/아니오로 보지 않는다 ("um I'm not sure")
UNSURE = ["not sure", "i don't know", "i do not know", "let me think", "글쎄"]
# 말 앞에 붙는 군말: 예/아니오를 볼 때 건너뛴다 ("아 네", "음 아니요")
FILLERS = {"아", "어", "음", "음음", "으음", "흠", "그", "저", "um", "uh", "hmm", "ah", "oh", "well", "so"}
HELLO = ["안녕하세요", "안녕", "hello", "hi", "hey", "good morning", "good afternoon", "good evening"]

# ---- 규칙 밖의 말 (직원 안내) ------------------------------------------------
# 직원을 찾는 말. "사람" 하나만으로는 찾지 않는다 ("두 사람이요")
STAFF = ["직원", "점원", "사장님", "매니저", "알바생", "사람불러", "사람좀불러", "사람있", "사람한테", "staff", "employee",
         "manager", "a person", "real person", "human", "someone who works", "talk to someone"]
# 키오스크가 답하면 안 되거나(알레르기: 틀리면 위험) 할 수 없는 일. 이유마다 FSM이 다른 말로 직원을 부른다
OUT_OF_SCOPE: dict[str, list[str]] = {
    "allergy": ["알레르기", "알러지", "견과", "땅콩", "유당", "글루텐", "성분", "우유들어가", "우유가들어가", "allergy", "allergic",
                "allergies", "nut", "nuts", "peanut", "peanuts", "lactose", "gluten", "dairy", "ingredient", "ingredients"],
    "payment": ["현금", "쿠폰", "포인트", "적립", "할인", "상품권", "기프티콘", "삼성페이", "애플페이", "카카오페이", "네이버페이",
                "cash", "coupon", "points", "discount", "voucher", "gift card", "apple pay", "samsung pay"],
    "refund": ["환불", "교환", "잘못나왔", "잘못나온", "안나왔", "안나와", "refund", "wrong drink", "wrong order",
               "never came", "complaint"],
    "facility": ["화장실", "와이파이", "비밀번호", "비번", "콘센트", "충전기", "restroom", "toilet", "bathroom", "wifi", "wi-fi",
                 "password", "outlet", "charger"],
}
# 메뉴 옵션에는 없지만 흔한 음료 요청: 정해 둔 것만 요청사항으로 받아 그 잔에 붙인다 (만들 때 직원이 봄)
NOTES: dict[str, list[str]] = {
    "less_ice": ["얼음적게", "얼음조금", "얼음은적게", "less ice", "light ice", "easy ice", "a little ice"],
    "no_ice": ["얼음빼", "얼음없이", "얼음은빼", "얼음없는", "no ice", "without ice"],
    "extra_ice": ["얼음많이", "얼음가득", "얼음추가", "extra ice", "more ice"],
    "extra_shot": ["샷추가", "샷하나추가", "샷더", "extra shot", "double shot", "add a shot"],
    "strong": ["진하게", "stronger", "strong please"],
    "weak": ["연하게", "weaker", "weak please"],
    "no_syrup": ["시럽빼", "시럽없이", "no syrup", "without syrup"],
    "extra_syrup": ["시럽추가", "시럽많이", "extra syrup", "more syrup"],
    "no_whip": ["휘핑빼", "휘핑없이", "휘핑크림빼", "no whip", "without whipped cream"],
    "extra_whip": ["휘핑추가", "휘핑많이", "extra whip"],
    "oat_milk": ["오트밀크", "귀리우유", "oat milk"],
    "soy_milk": ["두유로", "두유변경", "soy milk"],
}
# 영어 "take out the latte"는 메뉴 빼기라서, 포장은 "to take out"·"takeout"처럼 분명한 꼴만 받는다
TOGO = ["포장", "테이크아웃", "가져갈", "가지고갈", "들고갈", "to go", "to take out", "to take away", "for takeout",
        "for take out", "takeout", "take-out", "takeaway"]
DINE_HERE = ["매장에서", "먹고갈", "마시고갈", "여기서먹", "여기서마", "for here", "eat in", "dine in", "drink here"]
# 장바구니에서 이름으로 고치기 ("라떼는 아이스로 바꿔 주세요")
CHANGE = ["바꿔", "바꾸", "변경", "로해", "으로해", "로요", "change", "make it", "switch"]  # "라떼는 아이스로요"
# "X 말고 Y"·"X 대신 Y": X는 버리고 Y를 받는다. 메뉴 이름 바로 뒤(조사 허용)에 와야 한다
_NEG_AFTER_KO = re.compile(r"^(?:은|는|이|가|을|를|으로|로|요)?(?:말고|아니고|아니라|대신|싫|외에|외엔|외의|제외)")
_NEG_BEFORE_EN = re.compile(r"(?:\bnot|\binstead of|\brather than|\bdon't want|\bdo not want)\s+(?:the\s+|a\s+|an\s+)?$")
# 요청사항·포장만 말했을 때 남는 군말 ("얼음 적게 해 주세요" → "해 주세요")
_FILLER_KO = re.compile(r"(?:으로요|로요|으로|로|이요|이에요|예요|에요|요|해요|해|주세요|줘|좀|부탁|드려|할게|할께|게|해주|"
                        r"이|가|은|는|도|만|랑|하고|그리고|네|아|음|그럼|저|그냥|하나|한잔|잔)+")
_FILLER_EN = {"please", "thanks", "thank", "you", "i", "id", "i'd", "want", "would", "like", "can", "could", "get",
              "make", "it", "to", "for", "and", "with", "a", "the", "my", "order", "drink", "that", "be", "also", "too",
              "oh", "um", "uh", "ok", "okay", "yes"}
_ORDINAL_KO = re.compile(r"(첫|두|세|네|[1-9])번째")
_ORDINAL_EN = re.compile(r"\b(first|second|third|fourth|1st|2nd|3rd|4th)\b")
_ORDINAL_WORDS = {"첫": 1, "두": 2, "세": 3, "네": 4, "first": 1, "second": 2, "third": 3, "fourth": 4,
                  "1st": 1, "2nd": 2, "3rd": 3, "4th": 4}
_SIDE = {"왼쪽": 1, "오른쪽": -1}  # 영어 "right"는 "That's right"(맞아요)와 겹쳐서 쓰지 않는다
# 여러 메뉴 나누기: 쉼표·그리고·and, 그리고 메뉴·수량 뒤에 붙은 "랑·하고·와·과"
_SPLIT_RE = re.compile(r"[,，/&+]|\band\b|\bplus\b|그리고")
# "카페라떼 2잔에 바닐라 라떼 1잔"의 "에"도 (앞이 수량·메뉴·옵션일 때만). 11/30 19:19: 바닐라 라떼 2잔으로 잘못 담겼다
_JOIN_SUFFIX = re.compile(r"^(.+?)(이랑|랑|하고|와|과|에)$")
_QTY_TOKEN = re.compile(r"^(?:하나|둘|셋|넷|다섯)$|^(?:한|두|세|네|다섯|[1-9])(?:잔|개|컵)$")  # 메뉴 뒤 수량 낱말 (여기서 나눈다)
# 여러 메뉴에 공통인 옵션: "다 아이스로", "둘 다 따뜻하게", "모두 라지로", "both hot"
_SHARED_OPT_RE = re.compile(r"(?:둘\s*다|모두|전부|(?<![가-힣])다)\s*(아이스|차갑|시원|따뜻|따듯|뜨겁|핫|라지|큰|레귤러|작은)"
                            r"|\b(?:both|all)\s+(hot|iced|ice|cold|large|regular|small)")
_SHARED_RE = re.compile(r"^(?:둘다|다|모두|전부|both|all)")  # 메뉴 없는 조각이 이 말로 시작하면 모든 메뉴의 옵션 ("다 아이스로", "both hot")
# 여러 메뉴 뒤의 "둘 다"는 '두 잔'이 아니라 '모두'다: "아메리카노랑 라떼 둘 다 아이스" (예전: 라떼 2잔). 앞 메뉴에 수량을
# 말했으면("아메리카노 하나랑 라떼 둘 다 아이스로") 라떼 두 잔일 수도 있어 예전대로 둔다. "다른·다음·다시"는 빼고
_BOTH_RE = re.compile(r"(?<![가-힣])둘\s*다(?![른음시])")
_QTY_STEM = re.compile(r"^(?:한|두|세|네|다섯|하나|둘|셋|넷|[1-9])?(?:잔|개|컵)?$|^(?:하나|둘|셋|넷)$")
# 메뉴를 비교하는 질문("딸기랑 바닐라 중에 뭐가 나아요?")은 여러 잔 주문이 아니다
_QUESTION = ["뭐가", "뭐야", "뭐예요", "어떤게", "어떤거", "어때", "중에", "which", "what", "better"]

# "따뜻하고 큰 사이즈로"처럼 "-하고"로 이어 말해도 온도다 (11/30: 이 꼴을 몰라 온도가 빠졌다)
ICE = ["아이스", "차가운", "차갑게", "차갑고", "시원하게", "시원한", "시원하고", "iced", "ice", "cold"]
HOT = ["따뜻한", "따뜻하게", "따뜻하고", "따듯한", "따듯하게", "따듯하고", "뜨거운", "뜨겁게", "뜨겁고", "핫", "hot", "warm"]
# Whisper가 받아 적는 변형도 넣는다 ("레귤라", "레굴러" 등). 실제 로그의 "레고롱"·"레게 러브"는 너무 달라 넣지 않는다
LARGE = ["라지", "라아지", "라쥐", "큰거", "큰걸", "크게", "큰사이즈", "그란데", "벤티", "large", "big", "grande", "venti"]
REGULAR = ["레귤러", "레귤라", "레귤로", "레굴러", "레규러", "래귤러", "레귤", "작은", "작게", "보통", "기본", "톨", "스몰",
           "regular", "small", "medium", "tall", "normal size"]

NO_CAFFEINE = ["커피말고", "커피아닌", "커피가아닌", "커피없는", "커피가없는", "커피안들어", "커피빼고", "커피는빼", "논커피",
               "커피싫", "커피는싫", "커피는안", "커피안마", "커피못마", "don't like coffee", "no coffee please",
               "카페인없", "카페인이없", "디카페인", "카페인빼", "without coffee", "no coffee", "not coffee",
               "non-coffee", "non coffee", "no caffeine", "without caffeine", "caffeine-free", "caffeine free",
               "decaf"]
LESS_SWEET = ["덜단", "덜달", "안단", "안달", "달지않", "단거말고", "단거빼고", "단거싫", "단게싫", "단건싫",
              "단걸싫", "단걸말고", "단맛없", "단맛이없", "단맛덜", "단맛이덜", "단맛싫", "단맛은싫",
              "not sweet", "less sweet", "not too sweet", "not very sweet", "not so sweet", "not that sweet",
              "don't like sweet", "do not like sweet", "nothing sweet", "unsweetened", "no sugar", "sugar free",
              "sugar-free"]
WANT_SWEET = ["달달", "달콤", "단거", "달아야", "달게", "단맛", "달았으면", "sweet"]
# 거절하면서 더 단 것을 원함 ("달달한 거 또 다른 거"): '너무 달아요'가 아니다 (영어 "sweet" 하나는 '너무 달다'일 수도 있어 뺌)
WANT_SWEETER = ["달달", "달콤", "달아야", "달게", "달았으면", "sweeter", "something sweet", "more sweet"]
WANT_COFFEE = ["커피", "coffee"]
WANT_CAFFEINE = ["카페인있", "카페인이있", "카페인들어", "카페인이들어", "with caffeine", "caffeinated"]
# 메뉴 화면으로 가자는 말 ("아니, 메뉴로 나가자": 11/30 23:44 다른 추천이 나왔다)
TO_MENU = ["메뉴로", "메뉴볼", "메뉴판", "메뉴화면", "메뉴보", "직접고를", "제가고를", "내가고를", "제가볼게", "내가볼게",
           "back to the menu", "show me the menu", "i'll choose", "let me choose", "i will choose"]
# 취향 뒤에 붙으면 '그건 빼 달라'는 뜻 ("상큼한 건 빼줘", "상큼한 거 말고", "부드러운 거 싫어")
_PREF_NEG = re.compile(r"^(?:한|운|하고|한거|운거|한건|운건|한걸|운걸|한것|운것|거|건|걸|것|게|은|는|이|가)?(?:은|는|도)?(?:말고|빼|싫|별로|아니|제외)")
ALT_ASK = ["없어", "없나", "없을까", "없어요", "없나요", "다른", "또뭐", "anything else", "something else",
           "any other", "anything sweeter", "another"]
# 음식을 묻는 말 (음료만 판다): "혹시 음료 말고 먹을 거는 있어?" (11/30 23:25)
FOOD = ["먹을거", "먹을것", "먹을건", "먹을게있", "디저트", "케이크", "쿠키", "샌드위치", "베이글", "음식", "식사", "빵",
        "food", "dessert", "snack", "cake", "cookie", "sandwich", "something to eat", "anything to eat"]           # "커피이고 달아야 되고…": 커피 종류를 원함 (커피 말고·싫어는 NO_CAFFEINE이 먼저)
CREAMY = ["휘핑", "크림", "whipped", "cream"]   # "위에 휘핑크림 올라가는 걸로" (11/30 21:46)
REFRESHING = ["상큼", "청량", "과일", "새콤", "refreshing", "fruity", "light"]
MILKY = ["부드러", "우유", "고소", "milky", "creamy", "smooth"]
PREF_ICE = ["시원", "차가운", "아이스", "iced", "cold"]
PREF_HOT = ["따뜻", "따듯", "뜨거운", "warm", "hot"]

_KO_QTY = {"한": 1, "하나": 1, "두": 2, "둘": 2, "세": 3, "셋": 3, "네": 4, "넷": 4, "다섯": 5}
_EN_QTY = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
_KO_QTY_RE = re.compile(r"(다섯|하나|한|두|둘|세|셋|네|넷|[1-9])(?:잔|개|컵)")
_KO_QTY_ALONE_RE = re.compile(r"(하나|둘|셋|넷)")
_EN_QTY_RE = re.compile(r"\b(one|two|three|four|five|[1-9])\b")
# 영어 "two"를 Whisper가 "too"·"to"로 받아 적는다 (11/30 실제 로봇: "Two hot Americano" → "Too hot Americano."로 한 잔만
# 담김). 문장 맨 앞이나 get·have·take 뒤에서만 본다: "I want to ..."·"I'd like to ..."의 to는 부정사라 넣지 않는다
_EN_TWO_RE = re.compile(r"(?:^|\b(?:um|uh|so|and|get|have|take|give me)\s+)(?:too|to)\s+")
_EN_OPTION_WORDS = {"hot", "warm", "iced", "ice", "cold", "large", "regular", "small", "big", "medium"}
# 로봇이 가리킨 메뉴(추천·설명·품절 대안)를 옵션과 함께 받는 말: "이걸로 따뜻하고 큰 사이즈로 줘", "그러면 라지로 줘",
# "I'll take it iced". 예전에는 '따뜻한 것'이라는 취향으로 받아 같은 메뉴를 세 번 다시 추천했다 (11/30, 매번 Aha! 모션)
POINTED_CONTEXTS = ("recommend", "sold_out", "explain")
POINT_AT = ["이걸로", "그걸로", "저걸로", "이거로", "그거로", "이거", "그거", "저거", "이걸", "그걸",
            "this one", "that one", "take it", "have it", "i'll take", "i will take", "i'll have", "make it"]
_TEMP_ADVERB_KO = re.compile(r"따뜻하게|따듯하게|뜨겁게|차갑게|시원하게|아이스로|핫으로")
_THING_EN = re.compile(r"\b(?:something|anything|drink|drinks|one|ones)\b")
_YES_TOKEN_RE = re.compile(r"(네|예|응|넵|넹|옙|콜|오케이|ㅇㅋ|ㅇㅇ)+요?")
# "해줘"만 말한 대답 (앞에 "그럼·그렇게·네·그래·이걸로" 정도): "추천해 드릴까요?"에 "해줘", "이걸로 해 주세요".
# 다른 동작("추천해줘"·"취소해줘"·"포장해줘")은 앞 규칙에서 먼저 잡힌다
_DO_IT_RE = re.compile(r"(?:그럼|그렇게|네|응|그래|좋아요?|그걸로|이걸로|그거로|이거로|빨리|어서)*"
                       r"해(?:줘|줘요|주세요|주라|줄래|줄래요|주실래요)")
_YES_FIRST_EN = {"yes", "yeah", "yep", "yup", "sure", "ok", "okay"}
_NO_FIRST = re.compile(r"(no|nope|nah|아니.*|아뇨.*|아닙니다)")
# 두 글자 이하 한글 별칭("아아"·"아메"·"라떼")은 공백을 넘어 찾지 않는다: "아, 아이스로요"·"아 아니요"·"아 메뉴"가
# 아이스 아메리카노가 되던 문제. 별칭이 들어 있는 단어의 앞은 온도·크기 말만, 뒤는 조사·수량·요청 말만 허용한다
_ALIAS_TAIL = re.compile(r"(?:요|로|으로|를|을|은|는|이|가|도|만|랑|하고|하나|한|두|세|네|[1-9]|잔|개|컵|주세요|줘|좀)*")
_ALIAS_HEAD = ("아이스", "따뜻한", "따듯한", "뜨거운", "차가운", "시원한", "라지", "레귤러", "큰", "작은")


def only_fillers(text: str) -> bool:
    """"어."·"음…"·"um"처럼 군말뿐인 말. 되묻지 않고 넘어간다 (11/30: "어."에 "다시 한 번 말씀해 주시겠어요?")."""
    tokens = normalize(text).split()
    return bool(tokens) and all(token in FILLERS or token in ("어어", "음음", "흠흠", "아아", "uh-huh", "hm") for token in tokens)


def _short_alias_ok(alias: str, tokens: list[str]) -> bool:
    for token in tokens:
        start = token.find(alias)
        while start != -1:
            head, tail = token[:start], token[start + len(alias):]
            if (not head or head.endswith(_ALIAS_HEAD)) and _ALIAS_TAIL.fullmatch(tail):
                return True
            start = token.find(alias, start + 1)
    return False


@lru_cache(maxsize=None)
def _pattern(phrase: str) -> tuple[bool, str | re.Pattern[str]]:
    """(한글인지, 비교용 문자열 또는 정규식). 구절도 입력과 똑같이 정규화한다."""
    norm = normalize(phrase)
    if is_korean(norm):
        return True, compact(norm)
    return False, re.compile(r"(?<![a-z])" + re.escape(norm) + r"(?![a-z])")


def _has(norm: str, comp: str, phrases: list[str]) -> bool:
    for phrase in phrases:
        korean, pat = _pattern(phrase)
        if korean:
            if pat in comp:  # type: ignore[operator]
                return True
        elif pat.search(norm):  # type: ignore[union-attr]
            return True
    return False


@lru_cache(maxsize=None)
def _spaced(compact_phrase: str) -> re.Pattern[str]:
    """공백 없는 한글 구절 → 글자 사이 공백을 허용하는 정규식 ("얼음적게" → "얼음 적게"도 찾음)."""
    return re.compile(r"\s*".join(re.escape(ch) for ch in compact_phrase))


def _strip_phrases(norm: str, phrases: list[str]) -> tuple[str, bool]:
    """구절을 문장에서 지운다. (남은 문장, 하나라도 찾았는지)."""
    found = False
    for phrase in phrases:
        korean, pat = _pattern(phrase)
        regex = _spaced(pat) if korean else pat  # type: ignore[arg-type]
        stripped = regex.sub(" ", norm)  # type: ignore[union-attr]
        if stripped != norm:
            found, norm = True, stripped
    return re.sub(r"\s+", " ", norm).strip(), found


def _rest_is_filler(norm: str, comp: str) -> bool:
    if not comp:
        return True
    if is_korean(comp):
        return bool(_FILLER_KO.fullmatch(comp))
    return all(token in _FILLER_EN for token in norm.split())


class NLU:
    def __init__(self, menu: Menu, min_score: float = 80.0):
        self.menu = menu
        self.min_score = min_score
        # (공백 없는 별칭, 메뉴 id, 원래 별칭) — 긴 별칭부터 검사해야 "바닐라 라떼"가 "라떼"보다 먼저 잡힌다
        self._aliases: list[tuple[str, str, str]] = []
        for item in menu:
            for alias in set(item.aliases) | set(item.name.values()):
                self._aliases.append((compact(normalize(alias)), item.id, alias))
        self._aliases.sort(key=lambda entry: len(entry[0]), reverse=True)

    # ---- 메뉴 찾기 ----------------------------------------------------------
    def find_item(self, comp: str, norm: str | None = None) -> tuple[str | None, float, list[str], dict[str, str]]:
        """(id, 점수, 후보 최대 3개, 별칭이 암시하는 옵션). 가장 긴 별칭의 부분 일치가 우선, 없으면 퍼지 매칭.

        norm(공백이 있는 정규화 문장)을 주면 두 글자 이하 한글 별칭은 단어 안에서만 찾는다 (_short_alias_ok)."""
        tokens = (norm or comp).split()
        for alias_comp, item_id, alias in self._aliases:
            if not alias_comp or alias_comp not in comp:
                continue
            if len(alias_comp) <= 2 and is_korean(alias_comp) and not _short_alias_ok(alias_comp, tokens):
                continue
            item = self.menu.get(item_id)
            options = item.alias_options.get(alias, {}) if item else {}
            return item_id, 100.0, [item_id], options
        if len(comp) < 2:
            return None, 0.0, [], {}
        best: dict[str, float] = {}
        for alias_comp, item_id, _alias in self._aliases:
            if len(alias_comp) < 3:  # 두 글자 별칭은 퍼지 매칭에서 오탐이 많다
                continue
            # 발화가 별칭보다 짧으면 전체 비교, 길면 발화 속 가장 비슷한 부분과 비교
            if len(comp) < len(alias_comp):
                score = fuzz.ratio(alias_comp, comp)
            else:
                score = fuzz.partial_ratio(alias_comp, comp)
            if score > best.get(item_id, 0.0):
                best[item_id] = score
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
        candidates = [item_id for item_id, score in ranked[:3] if score >= 60]
        # 두 글자 발화("바닐")는 확정하지 않고 후보로만 보여준다
        if ranked and ranked[0][1] >= self.min_score and len(comp) >= 3:
            return ranked[0][0], ranked[0][1], candidates, {}
        return None, (ranked[0][1] if ranked else 0.0), candidates, {}

    def distinct_items(self, text: str) -> int:
        """문장에 나온 서로 다른 메뉴 수 (LLM 보조 해석을 부를지: 여러 메뉴를 말했는데 규칙이 하나만 잡았나)."""
        norm = normalize(text)
        return len({m[2] for m in self._mentions(compact(norm), norm.split())})

    def _mentions(self, comp: str, tokens: list[str]) -> list[tuple[int, int, str, str]]:
        """문장 속 모든 메뉴 언급 (시작, 끝, id, 별칭). 긴 별칭부터, 겹치지 않게 (comp 기준 위치)."""
        taken = [False] * len(comp)
        found: list[tuple[int, int, str, str]] = []
        for alias_comp, item_id, alias in self._aliases:
            if not alias_comp:
                continue
            if len(alias_comp) <= 2 and is_korean(alias_comp) and not _short_alias_ok(alias_comp, tokens):
                continue
            start = comp.find(alias_comp)
            while start != -1:
                end = start + len(alias_comp)
                if not any(taken[start:end]):
                    taken[start:end] = [True] * (end - start)
                    found.append((start, end, item_id, alias))
                start = comp.find(alias_comp, start + 1)
        found.sort()
        return found

    @staticmethod
    def _negated(norm: str, comp: str, mentions: list[tuple[int, int, str, str]]) -> set[int]:
        """'X 말고'·'X 대신'·'not X'·'instead of X'로 버린 언급의 번호."""
        index = [i for i, ch in enumerate(norm) if ch != " "]  # comp 위치 → norm 위치
        out: set[int] = set()
        for k, (start, end, _item, _alias) in enumerate(mentions):
            if _NEG_AFTER_KO.match(comp[end:]):
                out.add(k)
            elif start < len(index) and _NEG_BEFORE_EN.search(norm[:index[start]]):
                out.add(k)
        return out

    def _multi_items(self, text: str) -> list[dict[str, Any]]:
        """여러 메뉴를 한 번에 말했으면 메뉴마다 {item, qty, temp, size, notes}. 아니면 빈 목록.

        쉼표·그리고·and로, 그리고 메뉴·수량 뒤의 "랑·하고·와·과"로 조각을 나눈 뒤 조각마다 메뉴 하나를 찾는다.
        메뉴 둘을 견주는 질문("딸기랑 바닐라 중에 뭐가 나아요?")이나 한 조각에 메뉴가 둘이면("아메리카노 말고 라떼") 아니다.
        """
        whole = normalize(text)
        if ("?" in text or _has(whole, compact(whole), _QUESTION)) and not self.order_cue(text):
            return []  # "딸기랑 바닐라 중에 뭐가 나아요?"는 주문이 아니다. "Could I get a mocha and …, both hot?"은 주문
        chunks: list[str] = []
        for part in _SPLIT_RE.split(text.lower()):
            current: list[str] = []
            tokens = normalize(part).split()
            for idx, token in enumerate(tokens):
                m = _JOIN_SUFFIX.match(token)
                stem = m.group(1) if m else ""
                # 메뉴·수량 뒤만이 아니라 옵션 뒤의 "랑"도 나눈다: "아이스 아메리카노 레귤러랑 따뜻한 라떼"
                if m and (_QTY_STEM.match(stem) or self._mentions(compact(stem), [stem])
                          or self._size(stem, compact(stem)) or self._temp(stem, compact(stem))):
                    current.append(stem)
                    chunks.append(" ".join(current))
                    current = []
                else:
                    current.append(token)
                ahead = tokens[idx + 1:idx + 3]
                next_is_item = bool(ahead) and any(start == 0 for start, *_ in self._mentions(compact("".join(ahead)), ahead))
                if (current and next_is_item and _QTY_TOKEN.match(re.sub(r"(?:이요|요|씩)$", "", token))
                        and self._mentions(compact(" ".join(current)), current)):
                    # "바닐라라떼 하나 녹차라떼 하나요": 메뉴 + 수량 뒤에 바로 다른 메뉴가 오면 나눈다. 수량 뒤에 옵션이 오면
                    # ("아메리카노 4잔 따뜻한거 작은거 라떼…") 어느 메뉴의 옵션인지 모호하니 나누지 않는다 (LLM이 본다)
                    chunks.append(" ".join(current))
                    current = []
            if current:
                chunks.append(" ".join(current))
        entries: list[dict[str, Any]] = []
        shared: dict[str, Any] = {}
        for chunk in chunks:
            chunk_norm, notes = self._notes(chunk)
            chunk_norm, _dine = self._dine(chunk_norm)
            comp = compact(chunk_norm)
            mentions = self._mentions(comp, chunk_norm.split())
            temp, size = self._temp(chunk_norm, comp), self._size(chunk_norm, comp)
            if not mentions:
                if entries and _SHARED_RE.search(comp):
                    # "다 아이스로", "둘 다 따뜻하게", "both hot": 모든 메뉴에 (예전: 마지막 메뉴에만)
                    shared = {"temp": temp, "size": size}
                    continue
                if entries:  # 메뉴 없는 조각("라떼 하나, 아이스로")은 앞 메뉴의 옵션으로
                    last = entries[-1]
                    last["temp"] = last["temp"] or temp
                    last["size"] = last["size"] or size
                    last["notes"] = last["notes"] + [n for n in notes if n not in last["notes"]]
                continue
            if len(mentions) > 1 or self._negated(chunk_norm, comp, mentions):
                return []
            _start, _end, item_id, alias = mentions[0]
            item = self.menu.get(item_id)
            alias_temp = item.alias_options.get(alias, {}).get("temp") if item else None
            qty_norm = chunk_norm if any(e["qty"] for e in entries) else _BOTH_RE.sub(" ", chunk_norm)
            entry = {"item": item_id, "qty": self._qty_spoken(qty_norm, compact(qty_norm), True),
                     "temp": alias_temp or temp, "size": size, "notes": notes}
            if entries and entry["qty"] is None and entry == {**entries[-1], "qty": None}:
                # 같은 메뉴 이름만 되풀이 ("Einspänner, Einspänner."): 못 알아들을까 봐 다시 말한 것이지 두 잔이 아니다.
                # 예전에는 두 번째가 줄에 남아 다른 메뉴를 담은 뒤 품절 안내가 한 번 더 나왔다 (11/30 실제 로봇)
                continue
            entries.append(entry)
        if len(entries) < 2:
            return []
        m = _SHARED_OPT_RE.search(whole)
        if m:
            seg = whole[m.start():m.end() + 4]  # "모두 따뜻하게": 낱말 끝까지 봐야 온도 낱말("따뜻하게")과 맞는다
            shared = {"temp": shared.get("temp") or self._temp(seg, compact(seg)),
                      "size": shared.get("size") or self._size(seg, compact(seg))}
        for entry in entries:
            entry["temp"] = entry["temp"] or shared.get("temp")
            entry["size"] = entry["size"] or shared.get("size")
        if "씩" in compact(whole):
            # "카라멜 마키아또랑 바닐라 라떼 하나씩": 같은 잔 수를 모두에
            each = next((e["qty"] for e in entries if e["qty"]), None)
            for entry in entries:
                entry["qty"] = entry["qty"] or each
        return entries

    # ---- 슬롯 ---------------------------------------------------------------
    @staticmethod
    def _notes(norm: str) -> tuple[str, list[str]]:
        found: list[str] = []
        for key, phrases in NOTES.items():
            norm, hit = _strip_phrases(norm, phrases)
            if hit:
                found.append(key)
        return norm, found

    @staticmethod
    def _dine(norm: str) -> tuple[str, str | None]:
        norm, togo = _strip_phrases(norm, TOGO)
        norm, here = _strip_phrases(norm, DINE_HERE)
        return norm, ("togo" if togo else "here" if here else None)

    @staticmethod
    def _out_of_scope(norm: str, comp: str) -> str | None:
        for reason, phrases in OUT_OF_SCOPE.items():
            if _has(norm, comp, phrases):
                return reason
        return None

    @staticmethod
    def _ordinal(norm: str, comp: str) -> int | None:
        m = _ORDINAL_KO.search(comp)
        if m:
            token = m.group(1)
            return int(token) if token.isdigit() else _ORDINAL_WORDS[token]
        m = _ORDINAL_EN.search(norm)
        if m:
            return _ORDINAL_WORDS[m.group(1)]
        for word, n in _SIDE.items():
            if word in comp:
                return n
        return None

    def _variants(self, comp: str) -> list[dict[str, Any]]:
        """수량 표현("3잔", "두 개")마다 그 앞 조각의 옵션: "레귤러3잔은라지2잔" → [레귤러 3, 라지 2]."""
        out: list[dict[str, Any]] = []
        start = 0
        for m in _KO_QTY_RE.finditer(comp):
            seg = comp[start:m.start()]
            token = m.group(1)
            qty = int(token) if token.isdigit() else _KO_QTY[token]
            out.append({"temp": self._temp(seg, seg), "size": self._size(seg, seg), "qty": qty})
            start = m.end()
        return out

    def _qty_mode(self, norm: str, comp: str) -> str | None:
        """수량 말의 뜻: remove("두 잔 빼 주세요"·"하나 취소") | add("하나 더"·"두 잔 추가") | set("두 잔만"·"세 잔으로"·
        "같은 거 세 잔"). 아무 표시가 없으면 None (메뉴 이름이 없을 때는 set으로 본다)."""
        if _has(norm, comp, REMOVE + ["취소"]):
            return "remove"
        if self._more(norm) or "추가" in comp or "more" in norm.split():
            return "add"
        if (re.search(r"(?:잔|개|컵)(?:만|으로|로)", comp) or "같은거" in comp or "같은걸" in comp or "같은것" in comp
                or _has(norm, comp, ["make it", "only"])):
            return "set"
        return None

    @staticmethod
    def _more(norm: str) -> bool:
        for token in norm.split():
            if token in ("더", "하나더", "한잔더", "한개더", "잔더") or (
                    token.startswith("더") and token[1:] in ("요", "주세요", "줘", "할게요", "추가", "추가요")):
                return True
        return bool(re.search(r"\b(?:one more|another)\b", norm))

    # 온도·사이즈 둘 다 들어 있으면 하나를 고른 말이 아니다: "Hot or iced."(Whisper가 옵션 힌트를 베낀 말, 11/30 실제
    # 로봇에서 두 번 아이스로 잡힘), "레귤러 아니면 라지?", "아이스 말고 따뜻하게"는 고르지 않고 다시 묻는다
    @staticmethod
    def _temp(norm: str, comp: str) -> str | None:
        ice, hot = _has(norm, comp, ICE), _has(norm, comp, HOT)
        if ice and hot:
            return None
        return "ice" if ice else "hot" if hot else None

    @staticmethod
    def _size(norm: str, comp: str) -> str | None:
        large, regular = _has(norm, comp, LARGE), _has(norm, comp, REGULAR)
        if large and regular:
            return None
        return "large" if large else "regular" if regular else None

    @staticmethod
    def _qty(norm: str, comp: str) -> int | None:
        m = _KO_QTY_RE.search(comp)
        if m:
            token = m.group(1)
            return int(token) if token.isdigit() else _KO_QTY[token]
        m = _KO_QTY_ALONE_RE.search(comp)
        if m:
            return _KO_QTY[m.group(1)]
        m = _EN_QTY_RE.search(norm)
        if m:
            token = m.group(1)
            return int(token) if token.isdigit() else _EN_QTY[token]
        return None

    def order_cue(self, text: str) -> bool:
        """주문하는 말의 단서가 있나: 수량·온도·사이즈, "주세요·줘·할게·please" 등. 메뉴 이름만 늘어놓은 말("카페모카,
        아인슈페모카")은 없다 (11/30 19:19: 딴 곳을 보며 한 일행의 말이 주문이 됐다)."""
        norm = normalize(text)
        comp = compact(norm)
        return bool(self._qty(norm, comp) or self._temp(norm, comp) or self._size(norm, comp)
                    or _has(norm, comp, ORDER_CUE))

    def _qty_spoken(self, norm: str, comp: str, has_item: bool) -> int | None:
        """수량 + "two"가 "too/to"로 받아 적힌 경우 (_EN_TWO_RE). 메뉴 이름이 함께 있고, "too/to" 바로 뒤가 온도·사이즈
        말이거나 메뉴 이름이어야 2로 본다. "Change it to large"(바꾸기)와 "It's too hot"(메뉴 없음)은 아니다."""
        qty = self._qty(norm, comp)
        if qty is not None or not has_item or is_korean(norm) or _has(norm, comp, CHANGE):
            return qty
        for m in _EN_TWO_RE.finditer(norm):
            rest = norm[m.end():]
            words = rest.split()
            if words and (words[0] in _EN_OPTION_WORDS or any(
                    compact(rest).startswith(alias) for alias, _id, _a in self._aliases if alias and not is_korean(alias))):
                return 2
        return None

    @staticmethod
    def _prefs(norm: str, comp: str) -> dict[str, Any]:
        prefs: dict[str, Any] = {}
        tags: list[str] = []
        avoid: list[str] = []
        if _has(norm, comp, NO_CAFFEINE):
            prefs["caffeine"] = False
        elif _has(norm, comp, WANT_CAFFEINE):
            prefs["caffeine"] = True
        elif _has(norm, comp, WANT_COFFEE):
            tags.append("coffee")
        if _has(norm, comp, LESS_SWEET):
            prefs["sweet_max"] = 1
        elif _has(norm, comp, WANT_SWEET) and not _has(norm, comp, REJECT_SWEET + ["별로", "싫", "don't like", "hate"]):
            # 예전에는 거절 말이 하나라도 있으면 빼서 "커피인데 달달한 거 또 다른 거"의 '달달'을 잃었다 (11/30 21:46)
            tags.append("sweet")
        if _has(norm, comp, CREAMY):
            (avoid if NLU._negated_pref(comp, CREAMY) else tags).append("creamy")
        for tag, words in (("refreshing", REFRESHING), ("milky", MILKY)):
            if _has(norm, comp, words):
                (avoid if NLU._negated_pref(comp, words) else tags).append(tag)
        if _has(norm, comp, PREF_ICE):
            prefs["temp"] = "ice"
        elif _has(norm, comp, PREF_HOT):
            prefs["temp"] = "hot"
        if tags:
            prefs["tags"] = tags
        if avoid:
            prefs["avoid"] = avoid
        return prefs

    @staticmethod
    def _negated_pref(comp: str, words: list[str]) -> bool:
        """취향 낱말 바로 뒤가 '말고·빼·싫·별로'면 그 취향을 빼 달라는 말."""
        for word in words:
            w = compact(normalize(word))
            start = comp.find(w)
            while start != -1:
                if _PREF_NEG.match(comp[start + len(w):]):
                    return True
                start = comp.find(w, start + 1)
        return False

    @staticmethod
    def starts_negative(text: str) -> bool:
        """'아니'·'아뇨'·'no'로 시작하는 말 (추천을 받은 뒤라면 그 메뉴는 싫다는 뜻)."""
        tokens = normalize(text).split()
        while tokens and tokens[0] in FILLERS:
            tokens.pop(0)
        return bool(tokens) and bool(_NO_FIRST.fullmatch(tokens[0]) or tokens[0].startswith("싫"))

    @staticmethod
    def _answer(norm: str, comp: str) -> str | None:
        """예/아니오 판단: "confirm" | "deny" | "unsure" | None.

        순서: 군말을 건너뛴 첫 단어가 예·아니오면 그것 → 예 단어가 있어도 부정인 말 → 못 정한 말 → 예 단어 → 아니오 단어.
        예전에는 예 단어를 먼저 찾아 "No, that's not right"·"안 맞아요"도 결제 승인이 됐다.
        """
        tokens = norm.split()
        while tokens and tokens[0] in FILLERS:
            tokens.pop(0)
        if not tokens:
            return None
        first = tokens[0]
        if _YES_TOKEN_RE.fullmatch(first) or first in _YES_FIRST_EN:
            return "confirm"
        if _NO_FIRST.fullmatch(first):
            return "deny"
        if _has(norm, comp, NEGATED):
            return "deny"
        if _has(norm, comp, UNSURE):
            return "unsure"
        comp_yes = _NOT_YES_KO.sub("", comp)
        if _has(norm, comp, YES_EN) or _has(norm, comp_yes, YES_KO) or _DO_IT_RE.fullmatch(comp):
            return "confirm"
        if _has(norm, comp, NO_EN) or _has(norm, comp, NO_KO):
            return "deny"
        return None

    @staticmethod
    def asks_alternative(text: str) -> bool:
        """다른 메뉴를 묻는 말인가 ("더 단 거 없어?", "다른 건요?", "anything else?")."""
        norm = normalize(text)
        comp = compact(norm)
        # "또 단 거": '또'로 시작하면 다른 것을 달라는 말 (11/30 23:25: 같은 메뉴를 다시 추천했다)
        return _has(norm, comp, ALT_ASK) or comp.startswith("또")

    def prefs(self, text: str) -> dict[str, Any]:
        """문장 속 취향 (LLM이 추천 요청으로만 돌려준 말에 규칙이 찾은 취향을 붙일 때)."""
        norm = normalize(text)
        return self._prefs(norm, compact(norm))

    @staticmethod
    def _reject_reason(norm: str, comp: str) -> str | None:
        if _has(norm, comp, REJECT_SWEET) or _has(norm, comp, LESS_SWEET):
            return "sweet"
        if _has(norm, comp, WANT_SWEETER):
            return None  # 더 단 것을 원함: 이유가 아니라 취향(prefs의 sweet)으로 반영한다
        if _has(norm, comp, ["달", "sweet"]):
            return "sweet"
        if _has(norm, comp, ["써", "쓴", "bitter"]):
            return "bitter"
        return None

    # ---- 해석 ---------------------------------------------------------------
    def parse(self, text: str, context: str = "menu") -> Intent:
        """context: greet | menu | offer_help | recommend | sold_out | options | cart | pay | paused | done."""
        norm = normalize(text)
        comp = compact(norm)
        lang = "ko" if is_korean(norm) else "en"
        if not comp:
            return Intent("unknown", text=text, lang=lang)

        # 0) 여러 메뉴를 한 번에 ("라떼 하나랑 아이스 아메리카노 두 잔") — 요청사항은 메뉴마다 따로 붙는다
        items = self._multi_items(text)
        # 요청사항·포장을 먼저 떼어 내고 나머지를 해석한다: "라떼 얼음 빼고"가 라떼 빼기가 되지 않게
        norm, notes = self._notes(norm)
        norm, dine = self._dine(norm)
        comp = compact(norm)
        extras: dict[str, Any] = {"notes": [] if items else notes, "dine": dine,
                                  "change": _has(norm, comp, CHANGE), "more": self._more(norm)}

        def make(name: str, **kw: Any) -> Intent:
            for key, value in extras.items():
                kw.setdefault(key, value)
            return Intent(name, text=text, lang=lang, **kw)

        if items:
            first = items[0]
            return make("order_item", item=first["item"], qty=first["qty"], temp=first["temp"], size=first["size"],
                        score=100.0, items=items)
        if (notes or dine) and _rest_is_filler(norm, comp):
            return make("note" if notes else "dine")  # "얼음 적게 해 주세요", "포장이요"

        to_lang = "en" if _has(norm, comp, LANG_EN) else "ko" if _has(norm, comp, LANG_KO) else None
        if to_lang and (len(comp) <= 12 or _has(norm, comp, ["해줘", "해주세요", "바꿔", "주세요", "please", "할게"])):
            return make("set_lang", reason=to_lang)
        # 1) 키오스크가 하면 안 되거나 못 하는 일, 직원을 찾는 말 → FSM이 직원을 부른다
        reason = self._out_of_scope(norm, comp)
        if reason and reason != "allergy" and "?" not in text and not _has(norm, comp, REQUEST_CUE):
            reason = None  # 묻거나 부탁하는 꼴이 아니다: 일행끼리의 말일 수 있다 (못 알아들은 말로 넘겨 LLM이 가린다)
        item_id, score, candidates, alias_opts = self.find_item(comp, norm)
        if reason:
            return make("out_of_scope", reason=reason, item=item_id)
        if _has(norm, comp, STAFF) and not _has(norm, comp, RECOMMEND):
            return make("staff")
        if item_id is None and _has(norm, comp, FOOD):
            return make("food")
        if item_id is None and _has(norm, comp, TO_MENU) and not _has(norm, comp, RECOMMEND):
            return make("to_menu")

        # 2) "아메리카노 말고 라떼"·"latte instead of americano": 버린 메뉴는 따로, 남은 메뉴로 해석
        mentions = self._mentions(comp, norm.split())
        negated = self._negated(norm, comp, mentions)
        distinct = list(dict.fromkeys(m[2] for m in mentions))
        # 이름을 못 알아들은 메뉴의 수량: "카페르테 아이스 레귤러 2잔과 바닐라 라떼 따뜻한 라지 1잔"(12/1 E2, Whisper가 카페라테를
        # 잘못 적음)은 수량이 둘인데 첫 수량이 알아들은 메뉴 이름보다 앞에 있다. 예전에는 그 2잔까지 바닐라 라떼로 담았고 손님은
        # 확인에서 "네"라고 해 버렸다 → 짐작하지 않고 다시 묻는다 (규칙이 못 알아들은 말이라 LLM도 본다)
        qty_marks = list(_KO_QTY_RE.finditer(comp))
        if mentions and not negated and len(qty_marks) >= 2 and qty_marks[0].start() < min(m[0] for m in mentions):
            return make("unknown")
        if (not negated and len(distinct) >= 2 and ("?" in text or _has(norm, comp, _QUESTION))
                and not self.order_cue(text)):
            # "딸기랑 바닐라 중에 뭐가 나아요?": 주문이 아니라 둘 중 추천해 달라는 질문
            return make("compare", candidates=distinct, prefs=self._prefs(norm, comp))
        if negated:
            dropped = list(dict.fromkeys(mentions[k][2] for k in sorted(negated)))
            kept = [m for k, m in enumerate(mentions) if k not in negated and m[2] not in dropped]
            extras["rejected_items"] = dropped
            if not kept:
                return make("reject_item", item=dropped[0])  # "아메리카노 말고요", "라떼는 싫어요"
            _start, _end, item_id, alias = kept[0]
            kept_item = self.menu.get(item_id)
            alias_opts = kept_item.alias_options.get(alias, {}) if kept_item else {}
            score, candidates = 100.0, [item_id]

        temp = alias_opts.get("temp") or self._temp(norm, comp)
        size = self._size(norm, comp)
        qty = self._qty_spoken(norm, comp, item_id is not None)
        prefs = self._prefs(norm, comp)
        option_context = context in ("options", "cart")
        # "너무 달지 않은 거"·"not too sweet": 단맛 불만 구절이 있어도 부정이면 불만이 아니다
        rejected = _has(norm, comp, REJECT[len(REJECT_SWEET):]) or (
            _has(norm, comp, REJECT_SWEET) and not _has(norm, comp, LESS_SWEET))

        # 3) 명시적인 동작이 먼저
        # 같은 메뉴를 옵션별로 나누기 (장바구니·옵션): "레귤러 3잔은 라지 2잔 이렇게요" = 그 메뉴를 레귤러 3 + 라지 2로,
        # "라지 사이즈 2개 추가해 줘" = 같은 메뉴 라지 2잔을 더. 예전에는 줄 하나의 옵션·수량을 바꿔 버렸다 (11/29 19:34)
        asks_rec = _has(norm, comp, RECOMMEND)  # "달콤한 음료 하나 추천해 줘": 수량 고치기가 아니다 (11/29 20:26)
        if context in ("cart", "options") and not negated and len(distinct) <= 1 and not asks_rec:
            variants = self._variants(comp)
            adding = context == "cart" and (self._more(norm) or "추가" in comp)
            if variants and all(v["temp"] or v["size"] for v in variants):
                rows = [{"item": item_id, **v, "notes": []} for v in variants]
                if len(variants) >= 2:
                    return make("edit_lines", item=item_id, items=rows, qty_mode="set")
                if adding:
                    return make("edit_lines", item=item_id, items=rows, qty_mode="add")
            elif adding and (temp or size):
                # "같은 걸로 레귤러 사이즈를 하나 추가해 줘": 단위 없는 수량("하나")도 같은 메뉴 줄을 더한다
                # (예전에는 옵션 바꾸기로 받아 라지 한 잔이 레귤러 한 잔으로 바뀌었다)
                rows = [{"item": item_id, "temp": temp, "size": size, "qty": qty or 1, "notes": []}]
                return make("edit_lines", item=item_id, items=rows, qty_mode="add")
        # 수량만 고치기 (장바구니·옵션): "같은 거 세 잔 줘", "그냥 두 개만 주문할게", "두 잔 빼 주세요", "하나 더요",
        # "라떼는 두 잔으로". 예전에는 못 알아듣거나 LLM이 새 주문으로 받아 온도·사이즈를 다시 물었다 (11/29).
        # "두 잔 취소"가 주문 전체 취소가 되지 않게 취소 판정보다 먼저 본다
        if (context in ("cart", "options") and qty and not negated and not (temp or size) and not asks_rec
                and not _has(norm, comp, ADD_MORE)):  # "하나 더 주문할게요" = 다른 메뉴를 더 고른다 (add_more)
            mode = self._qty_mode(norm, comp)
            if item_id is None or mode == "set":
                return make("change_qty", item=item_id, qty=qty, qty_mode=mode or "set")
        if item_id and not negated and _has(norm, comp, REMOVE + ["취소"]):
            return make("remove_item", item=item_id, score=score, qty=qty, temp=temp, size=size)
        if item_id is None and _has(norm, comp, CANCEL):
            return make("cancel")
        # 장바구니 확인·완료 때 "하나 더 주문할게요"·"다른 메뉴도 주문하고 싶어요"는 메뉴를 더 고르러 간다. 예전에는
        # "주문할게"(결제)·"다른 거"(거절)가 먼저 걸리거나 못 알아들었다 (11/29 실제 로봇)
        if item_id is None and context in ("cart", "done") and (
                _has(norm, comp, ADD_MORE) or (_has(norm, comp, OTHER_ITEM) and _has(norm, comp, ORDER_VERB))):
            return make("add_more")
        if rejected and not negated:
            return make("reject_feedback", reason=self._reject_reason(norm, comp), prefs=prefs)
        if _has(norm, comp, RECOMMEND):
            return make("ask_recommend", prefs=prefs)
        # 4) 메뉴 이름 + 질문이면 설명 ("아인슈페너가 뭐예요?"), 아니면 주문
        if item_id and not negated and _has(norm, comp, EXPLAIN):
            return make("explain_item", item=item_id, score=score)
        if item_id and score < 100.0 and len(comp) > 12 and not (qty or temp or size) and not _has(norm, comp, ORDER_CUE):
            # 긴 잡담 속 비슷한 소리로 주문을 시작하지 않는다 (11/30: "카페모션이 약간 애매해가지고 와 진짜…"가 카페모카
            # 86점으로 주문이 됐다). 못 알아들은 말로 넘겨 LLM이 잡담인지 가린다
            return make("unknown", score=score, candidates=candidates)
        if item_id:
            bare = (len(mentions) == 1 and mentions[0][0] == 0 and comp[mentions[0][1]:] in ("", "요", "이요")
                    and not (qty or temp or size))
            return make("order_item", item=item_id, qty=qty, temp=temp, size=size, score=score,
                        candidates=candidates, bare=bare)
        # 5) "첫 번째 걸로", "오른쪽 거요": 화면에 보이는 후보·대안 중 몇 번째인지 (FSM이 목록에서 고른다)
        ordinal = self._ordinal(norm, comp)
        if ordinal is not None:
            return make("choose", ordinal=ordinal)
        # 6) 옵션을 묻는 중이면 온도·사이즈가 우선
        if option_context and (temp or size):
            return make("set_option", temp=temp, size=size, qty=qty)  # "아이스 두 잔": 옵션과 수량을 같이
        # 7-0a) "이거 두 개 주세요": 가리킨 메뉴를 잔 수와 함께 (11/30 22:03: 규칙이 못 알아들어 LLM으로 2 s)
        if (context in POINTED_CONTEXTS and item_id is None and qty and not negated and not (temp or size)
                and _has(norm, comp, POINT_AT)):
            return make("confirm", qty=qty)
        # 7-0) 가리킨 메뉴를 옵션과 함께 받기 (POINT_AT 위 설명). 사이즈는 고른 메뉴에만 붙으니 사이즈가 있으면 받기,
        # 온도만 있으면 "이걸로"처럼 가리키거나 "따뜻하게 줘"(부사)일 때만. "따뜻한 거"·"something hot"은 취향 그대로
        if context in POINTED_CONTEXTS and item_id is None and (temp or size) and not negated and (
                size or _has(norm, comp, POINT_AT)
                or (_TEMP_ADVERB_KO.search(comp) if is_korean(norm) else not _THING_EN.search(norm))):
            return make("confirm", temp=temp, size=size, qty=qty)
        # 7) "네, 커피 말고요"처럼 취향이 들어 있으면 취향으로 본다
        if prefs and not option_context and context not in ("pay", "done"):
            return make("preference", prefs=prefs)
        # 8) 결제·다시 말하기·도움 요청이 예/아니오보다 먼저
        if _has(norm, comp, CHECKOUT):
            return make("checkout")
        if _has(norm, comp, REPEAT):
            return make("repeat")
        if _has(norm, comp, HELP):
            return make("help")
        answer = self._answer(norm, comp)
        if answer == "confirm":
            return make("confirm")
        if answer == "deny":
            return make("deny")
        if answer == "unsure":
            return make("unknown")
        if temp or size:
            return make("set_option", temp=temp, size=size)
        if _has(norm, comp, ADD_MORE):
            return make("add_more")
        if _has(norm, comp, HELLO):
            return make("hello")
        return make("unknown", score=score, candidates=candidates)
