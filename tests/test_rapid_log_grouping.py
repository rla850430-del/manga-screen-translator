import unittest

import numpy as np

from app.ocr.filtering import FrameOCRFilter, suppress_document_furigana
from app.ocr.rapid import _group_rapidocr_lines, _log_kind


KEEP = {
 'paths': r"C:\Program Files\App 폴더에 실행 파일이 설치되며|C:\Users\Public\App 폴더에 공용 예제가 저장되고|C:\AppData\Local\App 폴더에 설정이 생성됩니다.",
 'urls': "https://a.example/one is the main page and|https://a.example/two has the downloads, while|https://a.example/three lists known problems.",
 'times_ko': "09:00부터 입장이 시작되며 오전 강연 후|12:00부터 점심시간이 주어지고|13:00에 오후 세션이 재개되어|17:30에 행사가 종료됩니다.",
 'times_ja': "9:00から受付を開始し、午前の講演の後|12:00まで休憩となります。その後は|13:00に午後の部を再開します。",
 'seconds_particles': "12:30:05부터 시작|12:31:05까지 대기|12:32:05より再開",
 'article_decimal': "3.15 개편안은 올해 상반기부터 전국 매장에 단계적으로|적용될 예정이며 기존 회원에게는 추가 수수료 없이|12.50% 인하된 요율이 자동으로 반영된다고 관계자는|설명했다. 또한 다음 달부터는 신규 가입자에게도 연|10.00% 우대 금리를 제공하는 방안을 검토하고 있다.",
 'price': "12.90달러 기본 요금제를 연간 약정으로 결제하면|첫 달 무료 혜택이 적용되며 팀 요금제는 월|24.90달러 대신 추가 할인이 반영된 금액인 월|19.90달러로 모든 기능을 제한 없이 쓸 수 있다.",
 'button': "[파일] 메뉴를 누른 뒤 저장 위치와 형식을 고르고|이름을 입력한 다음 화면 오른쪽 아래에 있는|[확인] 단추를 누르면 현재 작업 중인 문서 전체가|지정한 폴더에 즉시 저장되며 이어서 나타나는|[닫기] 단추를 눌러 설정 창을 빠져나올 수 있다.",
 'ratio': "16:9 와이드 해상도를 기본으로 출력하며 구형 기기에서는|화면 좌우에 검은 여백이 자동으로 표시될 수 있고|4:3 표준 비율로 전환하면 레트로 게임 화면이 왜곡 없이|원래 크기로 출력되지만 외부 모니터로 미러링할 때는|16:9 비율로 다시 고정되므로 설정에서 확인해야 한다.",
 'caps': "ERROR MESSAGES APPEAR WHEN THE NETWORK CABLE IS|UNPLUGGED DURING A TRANSFER OR WHEN A|CRITICAL SYSTEM UPDATE REQUIRES A RESTART BEFORE|CONTINUING. CHECK THE CONNECTION AND CLEAR ANY|WARNING ICONS BEFORE TRYING THE OPERATION AGAIN.",
 'course': "[전채] 계절 샐러드와 오늘의 수프가 먼저 제공되며|식전 빵은 버터 또는 올리브 오일과 함께 나오고|[메인] 한우 채끝 스테이크 또는 바닷가재 구이 중|한 가지를 고를 수 있으며 식사를 마친 뒤에는|[디저트] 수제 티라미수와 커피가 순서대로 제공됩니다.",
 'novel_said': "말했다: 「오늘 밤에는 절대로 숲 가까이 가지 말고|집 안에서 문을 걸어 잠근 채 기다리고 있어야 해.」|물었다: 「그렇지만 아버지가 아직 돌아오지 않으셨는데|어떻게 혼자서만 가만히 기다릴 수가 있겠어요?」 그러자|말했다: 「약속한 시간이 되면 반드시 돌아오실 거야.」",
 'refs': "[12] and later work repeated the tests|[13] with a larger sample, although some|[14] report a weaker effect in winter.",
 'times_mid': "The first train leaves the station at|12:30 and the second one follows at|13:10 unless the weather is bad, and|14:05 is the last chance to return home|before the line closes for the evening.",
}
SPLIT = {
 'time_no_space': ("12:30開始しました|12:31接続しました|12:32終了しました", [0,1,2]),
 'time_space': ("12:30 에러 발생|12:31 부팅 완료|12:32 종료", [0,1,2]),
 'names': ("Alice: hi|Bob: hello|Alice: bye", [0,1,2]),
 'commands': ("Alice: /help|Bob: /join|Alice: /quit", [0,1,2]),
 'repeat_then': ("Connection lost|Retrying in 5 seconds...|Retrying in 5 seconds...|Retrying in 5 seconds...|Reconnected to primary host", [0,1,2,3,4]),
 'novel_repeat': ("소년은 어두운 복도 끝을 바라보며 중얼거렸다.|「아무도 없나요?」|「아무도 없나요?」|「아무도 없나요?」|그러나 돌아오는 것은 차가운 바람 소리뿐이었다.", [0,1,2,3,4]),
 'long_item': ("12:30:01 접속 성공|12:30:02 인증 완료|12:30:03 긴 오류 메시지 첫째 줄|이어지는 둘째 줄|이어지는 셋째 줄|12:30:04 재접속 시도|12:30:05 복구 완료", [0,1,2,5,6]),
 'mixed_chat': ("Alice: 안녕하세요|[System] Bob님이 입장했습니다.|Bob: 반갑습니다!|Alice: 어서 오세요!", [0,1,2,3]),
 'short_date': ("12-29 12:30:01 INFO 서버 시작|12-29 12:30:02 WARN 응답 지연|12-29 12:30:03 ERROR 연결 종료", [0,1,2]),
 'scrolled': ("넘어간 둘째 줄|12:30:02 완료|12:30:03 대기|12:30:04 종료|12:30:05 새 항목", [0,1,2,3,4]),
 'all_wrapped': ("Alice: first message that is long|and wraps here|Bob: second message that is long|and wraps here|Alice: third message that is long|and wraps here|Bob: fourth", [0,2,4,6]),
}


def item(i, text, left=0, right=150):
    y = i * 24
    points = np.array([[left, y], [right, y], [right, y + 20], [left, y + 20]])
    return (left, y, right, y + 20), points, text, (i,) * 3, (250 - i,) * 3


def group(rows):
    return _group_rapidocr_lines([item(i, text) for i, text in enumerate(rows)], 600, "일본어")


class LogGroupingTests(unittest.TestCase):
    def test_time_particles(self):
        for time in ("12:30", "12:30:05"):
            for particle in ("부터", "까지", "에", "から", "まで", "より", "に"):
                with self.subTest(time=time, particle=particle):
                    self.assertIsNone(_log_kind(time + particle))

    def test_paragraph_examples(self):
        for name, text in KEEP.items():
            with self.subTest(name=name):
                self.assertEqual([b.text for b in group(text.split("|"))], [text.replace("|", " ")])
        for name, (text, starts) in SPLIT.items():
            with self.subTest(name=name):
                rows = text.split("|")
                expected = [" ".join(rows[i:j]) for i, j in zip(starts, starts[1:] + [len(rows)])]
                self.assertEqual([b.text for b in group(rows)], expected)

    def test_width_and_reading_order(self):
        rows = ["INFO first", "WARN second message", "ERROR third"]
        items = [item(i, text, left, right) for i, (text, left, right) in
                 enumerate(zip(rows, [5, 7, 0], [100, 240, 150]))]
        for language in ("영어", "일본어"):
            with self.subTest(language=language):
                blocks = _group_rapidocr_lines(items, 600, language)
                self.assertEqual([b.text for b in blocks], rows)
                for i, block in enumerate(blocks):
                    self.assertEqual(block.xyxy, (0, i * 24, 240, i * 24 + 20))
                    np.testing.assert_array_equal(block.lines[0], items[i][1])

    def test_large_title_survives_small_log(self):
        logs = group([f"INFO message {i}" for i in range(10)])
        self.assertEqual(len(logs), 10)
        self.assertIsNone(FrameOCRFilter(logs).reference_size)
        title = group(["STAGE CLEAR"])[0]
        title.xyxy = (0, 300, 900, 420)
        title.lines = [np.array([[0, 300], [900, 300], [900, 420], [0, 420]])]
        body = group(["Normal text"])[0]
        body.xyxy = (0, 450, 300, 480)
        body.lines = [np.array([[0, 450], [300, 450], [300, 480], [0, 480]])]
        blocks = logs + [title, body]
        frame = FrameOCRFilter(blocks)
        self.assertEqual(frame.reference_size, 30)
        self.assertIn(title.text, [b.text for b in frame.filter_recognized(blocks)])

    def test_markers(self):
        for rows in (
            ["12:30 시작", "（12：31：05） 진행", "[2026-12-29 12:32] 종료"],
            ["[System] 시작", "【系统】继续", "［通知］終了"],
            ["INFO start", "INF0 run", "INFo next", "WARN slow", "ERROR stop"],
            ["Alice: 안녕", "太郎：はい", "Alice: 잘 가요"],
        ):
            with self.subTest(rows=rows):
                self.assertEqual([b.text for b in group(rows)], rows)

    def test_wrapped_geometry_and_colors(self):
        blocks = group(["INFO first", "continued", "WARN second", "ERROR third"])
        self.assertEqual([b.text for b in blocks], ["INFO first continued", "WARN second", "ERROR third"])
        self.assertEqual(blocks[0].xyxy, (0, 0, 150, 44))
        self.assertEqual(len(blocks[0].lines), 2)
        self.assertEqual(blocks[1].xyxy, (0, 48, 150, 68))
        self.assertEqual((blocks[1].fg_rgb, blocks[1].bg_rgb), ((2,) * 3, (248,) * 3))

    def test_last_row_fragments(self):
        items = [item(0, "INFO first"), item(1, "WARN second"),
                 item(2, "ERROR", right=60), item(2, "third", left=62)]
        blocks = _group_rapidocr_lines(items, 600, "영어")
        self.assertEqual([b.text for b in blocks], ["INFO first", "WARN second", "ERROR third"])
        self.assertEqual(len(blocks[2].lines), 2)

    def test_repeated_rows_and_short_messages_survive_filters(self):
        for rows in (["intro"] + ["abcdefgh"] * 3, ["太郎：あ", "花子：い", "太郎：あ"]):
            blocks = group(rows)
            kept = suppress_document_furigana(FrameOCRFilter(blocks).filter_recognized(blocks))
            self.assertEqual([b.text for b in kept], rows)

    def test_keep_paragraph(self):
        for rows in (
            ["intro", "12:30 one", "12:31 two", "12:32 three"],
            ["[12] one", "[13] two", "[14] three"],
            ["Rules: one", "else: two", "gate: three"],
            ["INFO one", "continued", "WARN two"],
            ["INFO one", "continued", "more", "WARN two", "ERROR three"],
            ["abcdefg"] * 3,
            ["plain one", "plain two", "plain three"],
        ):
            with self.subTest(rows=rows):
                self.assertEqual([b.text for b in group(rows)], [" ".join(rows)])
