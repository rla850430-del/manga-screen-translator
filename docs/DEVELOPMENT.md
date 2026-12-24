# 개발자 가이드

[English developer guide](DEVELOPMENT.en.md) · [사용 설명서](USER_GUIDE.md) · [라이선스](../LICENSE)

이 문서는 OCR, 번역, 배경 복원, UI 및 배포 모듈을 다른 개발자가 독립적으로 수정하고 재사용할 수 있도록 내부 구조와 확장 방법을 설명합니다.

## 1. 개발 환경

Windows x64, Python 3.12 및 Python Launcher가 필요합니다.

- Standard: 저장소 루트에서 `setup.bat`을 실행합니다.
- NVIDIA CUDA: PowerShell에서 `$env:MANGA_TRANSLATOR_TORCH_CUDA = "1"`을 설정한 후 `.\setup.bat`을 실행합니다.
- `run.bat`으로 소스에서 앱을 실행합니다. 두 배포판을 개발할 때는 별도의 작업 폴더/가상 환경을 권장합니다.
- 사용자 설정은 소스 실행 시 저장소의 `config.json`, EXE 실행 시 `%LOCALAPPDATA%\MangaScreenTranslator`에 저장됩니다. 테스트별로 `MANGA_TRANSLATOR_CONFIG_DIR` 환경 변수를 지정하면 기존 사용자 파일을 보호할 수 있습니다. API 키는 Windows Credential Manager에 별도로 저장합니다.

## 2. 구조 및 데이터 흐름

```text
main.py
  └─ MainWindow (app/main_window.py + app/ui/)
       └─ MonitorWorker (app/worker.py)
            ├─ ScreenCapturer (app/capture.py)
            └─ TranslationPipeline (app/pipeline.py)
                 ├─ OCRFactory (감지기 + 인식기)
                 ├─ FrameOCRFilter (오인식 및 중복 결과 정리)
                 ├─ TranslationBackend (번역 엔진)
                 ├─ BackgroundRestorer (배경 복원)
                 └─ renderer (배치 및 합성)
            → Qt Overlay (app/overlay.py)
```

| 경로 | 책임 |
| --- | --- |
| `app/config.py`, `app/languages.py` | 저장 설정, 언어/인식 모드 식별자 |
| `app/capture.py` | Windows 창·영역 캡처, 물리 좌표/DPI, 화면 변화 차이(`FrameSignature`: 캡처당 한 번 만드는 축소 회색 이미지) |
| `app/worker.py` | 감시 루프, 화면 변경·취소·대기, Qt 결과 신호 |
| `app/pipeline.py` | Frame 처리 순서, 모델 재사용, OCR·번역·복원·합성 조정. 단계: `_recognize_comic`/`_recognize_screen` → `_translate` → `_compose_text_overlay`/`_compose_restored_patch` |
| `app/ocr/` | 교체 가능한 감지·OCR·복원 엔진 |
| `app/translation/`, `app/translation_backends.py` | LLM 처리와 번역 백엔드 선택 |
| `app/embedded_engine.py` | llama.cpp 서버 수명, GGUF 모델 다운로드 |
| `app/google_translation.py`, `app/machine_translation.py` | Google, M2M100 번역 백엔드 |
| `app/renderer.py`, `app/overlay.py` | 배치, 정렬, 겹침 방지, 색상/폰트 및 오버레이 |
| `app/ui/` | Qt 메뉴, 설정, 프리셋, 모델 관리, 감시, 단축키, 업데이트 |
| `app/i18n/`, `app/localization.py` | UI 언어 문구와 실시간 전환 |
| `app/updates.py`, `deployment/` | 릴리스 확인, 설치형·포터블·증분 패키지 |
| `app/hayai_vendor/`, `third_party/` | 외부 프로젝트 코드 및 저작권 고지 |

UI는 감시 워커를 소유하고, 무거운 OCR 및 번역은 워커의 파이프라인에서 수행합니다. 화면 변경 시 취소 신호를 전달하여 이미 처리 중인 이전 프레임 결과가 새 화면에 표시되지 않도록 합니다. 실행 중인 모델이나 서버의 수명을 적절히 관리해야 합니다.

### 용어 기준

헷갈리기 쉬운 말만 둡니다. 문서, 작업 기록, 리뷰에서는 아래 이름을 사용합니다. 화면 문구에 이미 쓰는 말이 있으면 그 말을 따릅니다.

| # | 부르는 말 | 코드 이름 | 뜻 | 피할 말 |
|---|---|---|---|---|
| 1 | 감시 대상 | `MonitorWorker._target_hwnd` / `_target_rect` (`app/worker.py`) | 번역하려고 계속 지켜보는 창 또는 화면 영역 | 캡처 대상 |
| 2 | 감시 영역 | `Rect` (`app/capture.py`), `configure_region` | 감시 대상 중 사용자가 드래그로 지정한 사각형. 물리 좌표 | 번역 영역, 캡처 영역 |
| 3 | 영역 선택 막 | `RegionSelectorOverlay`(관리), `_RegionSelectorWindow`(모니터별 창) (`app/overlay.py`) | 감시 영역을 드래그할 때 화면을 덮는 막 | 선택용 막, 그냥 "막" |
| 4 | 감시 테두리 | `RegionOutlineWindow` (`app/overlay.py`) | 감시 영역을 표시하는 선 | 그냥 "테두리"(글자 외곽선과 헷갈림) |
| 5 | 번역 오버레이 | `TranslationOverlayWindow` (`app/overlay.py`) | 번역 결과를 화면 위에 띄우는 투명 창 | 번역 창 |
| 6 | 번역 패치 | `OverlayPatch` (`app/renderer.py`) | 번역 오버레이에 올릴 그림 조각과 위치 | 그냥 "패치"(증분 업데이트와 헷갈림) |
| 7 | 프레임 | `frame`, `process_frame` | 감시 대상을 한 번 캡처한 이미지 | 화면 |
| 8 | 감지 블록 | `DetectedBlock` (`app/ocr/common.py`) | 원문 글자가 있는 영역 하나. 말풍선이 아닐 수도 있음 | 말풍선, 박스 |
| 9 | 번역 블록 | `RenderedBlock` (`app/renderer.py`) | 감지 블록에 번역문과 그리기 정보를 더한 것 | 감지 블록과 섞어 쓰기 |
| 10 | 감지기 / 인식기 | `ComicDetector` / `ComicRecognizer`, `ScreenRecognizer` (`app/ocr/interfaces.py`) | 글자 위치를 찾는 것 / 글자를 읽는 것. 일반 화면 인식기(`ScreenRecognizer`)는 둘 다 한다 | 둘을 구분해야 할 때의 "OCR" |
| 11 | 배경 복원 | `BackgroundRestorer` (`app/ocr/interfaces.py`) | 원문 글자를 지우고 배경을 메우는 것 | 없음(기술 설명에서는 "인페인팅"도 가능) |
| 12 | 번역 엔진 | `TranslationBackend` (`app/translation_backends.py`) | 번역을 맡는 교체 가능한 부품 | 없음(기술 설명에서는 "번역 백엔드"도 가능) |
| 13 | 내장 엔진 | `EmbeddedEngine` (`app/embedded_engine.py`) | 앱이 직접 띄우는 llama.cpp 서버를 관리하는 부품. 내장 모델로 번역할 때 쓴다 | 로컬 엔진(Ollama와 헷갈림) |
| 14 | 인식 모드 | `detection_mode` (`app/config.py`), `DETECTION_MODES` (`app/languages.py`) | 만화 세로쓰기 / 만화 가로쓰기 / 일반 화면 / 자동 중 선택 | 화면 모드, 감지 모드 |
| 15 | 글자 배치 | `layout_horizontal_text` 등 (`app/renderer.py`) | 번역문의 글자 크기·줄바꿈·위치를 정하는 것 | 식자. "레이아웃"은 UI 배치와 헷갈리지 않을 때만 |
| 16 | 물리 좌표 / 논리 좌표 | `Rect` / `QRect` | 실제 화면 픽셀 / 배율을 적용한 Qt 좌표. 오버레이를 놓을 때 `_logical_rect_for_physical` (`app/overlay.py`)로 바꾼다 | 단위 없이 "좌표" |

새 이름을 지을 때:

1. 새 함수를 만들기 전에 같은 일을 하는 함수가 있는지 먼저 검색한다.
2. 표에 있는 개념은 표의 코드 이름에 든 핵심 단어를 우선 쓴다(예: 감시 영역 = `region`).
3. 이미 있는 이름은 이 표에 맞추려고 바꾸지 않는다. 저장된 설정 값도 마찬가지다.
4. 새 핵심 개념이 생기거나 코드 이름이 바뀌면, 그 변경을 구현한 사람이 표도 같은 변경에서 고친다.

## 3. OCR 및 배경 복원 교체 방법

| 모듈 (`app/ocr/`) | 역할 |
| --- | --- |
| `common.py` | 감지 블록과 공통 좌표·문자·색상 처리 |
| `interfaces.py` | 감지기, 만화 인식기, 일반 화면 인식기, 복원기 Protocol |
| `factory.py` | 설정과 장치에 따른 OCR 엔진 선택 및 CPU 폴백 |
| `filtering.py` | 프레임별 과대 글자 및 동일 위치의 중복 문장 필터링 |
| `comic_detector.py` | comic-text-detector를 이용한 영역/마스크 감지 |
| `manga.py` | 기존 일본어 Manga OCR |
| `hayai.py` | Hayai 일본어 OCR 및 폴백 |
| `rapid.py` | RapidOCR 다국어 인식 및 일반 화면 그룹화 |
| `preferred_rapid.py` | PP-OCRv6 Medium과 폴백 |
| `acceleration.py` | DirectML 감지 및 지원 언어 판단 |
| `restoration.py` | LaMa 배경 복원 |

`app.vision`, `app.ocr_upgrade`는 기존 호출 경로를 위한 호환성 모듈입니다. 새 코드는 `app.ocr`의 역할에 맞는 모듈을 사용하세요. 추가 OCR 모델의 다운로드와 해시 검증은 `app/ocr_assets.py`에 있습니다.

### 공통 입출력 규격

- 입력 이미지: OpenCV BGR `numpy.ndarray`, H×W×3, `uint8`.
- 원문 글자 마스크: H×W 단일 채널 `uint8`, 0보다 큰 픽셀이 원문 영역.
- `DetectedBlock.xyxy`: 캡처 이미지 내부의 픽셀 경계 `(left, top, right, bottom)`. 화면의 절대 좌표나 DPI 보정 좌표가 아닙니다.
- `DetectedBlock.lines`: 글자 줄 폴리곤 목록, `vertical`: 원문의 세로쓰기 여부, `fg_rgb`/`bg_rgb`: RGB 색상.
- 인식 결과는 `block.text`에 기록하고 원래 읽기 순서를 유지합니다. 인식되지 않는 블록을 제거해도 나머지 순서는 유지합니다.

Protocol은 명시적 상속이 필요하지 않습니다. 같은 메서드·반환값을 지원하는 어댑터를 작성하면 교체할 수 있습니다. 예를 들어 기존 일본어 OCR을 대체하려는 경우:

```python
from app.config import AppConfig, DETECTION_MODES, SOURCE_LANGUAGES
from app.ocr.factory import OCRFactory
from app.pipeline import TranslationPipeline

# MyJapaneseRecognizer는 ComicRecognizer 규격을 구현하고
# device를 받는 사용자 정의 클래스라고 가정합니다.
config = AppConfig(
    source_language=SOURCE_LANGUAGES[1],
    detection_mode=DETECTION_MODES[0],
    ocr_profile="legacy",
)
factory = OCRFactory(manga=MyJapaneseRecognizer)
pipeline = TranslationPipeline(config, ocr_factory=factory)
try:
    result = pipeline.process_frame(bgr_image)
finally:
    pipeline.close()
```

위 예시는 이미 번역 모델이 준비되어 있고 사용할 BGR 이미지가 있는 상태에서 전체 파이프라인에 연결하는 방법입니다. OCR 단독 테스트는 어댑터의 `recognize_blocks`(만화) 또는 `detect_and_recognize_general`(일반 화면)을 직접 호출할 수 있습니다. 기본 OCR 정책을 변경하려면 factory의 선택 규칙과 GPU 실패 시 폴백부터 테스트한 다음, 사용자 메뉴가 필요할 경우에만 설정/UI를 수정하세요.

### 프레임별 오인식 필터

`app/ocr/filtering.py`의 `OCRFilterPolicy`가 과대 글자 비율(5.0)과 겹침 기준을 한곳에서 관리합니다. ROI 전체 높이 대신 기울어진 글자 줄의 두께 중앙값을 사용해 다중 행/열을 보호하고, 짧은 인식 결과는 한 글자당 길이도 검사합니다. 같은 프레임에서 비교 가능한 두 영역 이상이 있을 때만 기준 크기를 잡으며, 근거가 부족하면 원문을 보존합니다. `FrameOCRFilter`는 한 프레임의 모든 OCR 배치에 같은 기준과 중복 이력을 적용합니다. 원문이 같고 위치가 겹치는 블록은 번역 전에, 다른 OCR 결과가 동일한 번역문을 내는 블록은 렌더링 전에 제거합니다. 화면상의 다른 위치에 반복되는 대사는 보존합니다. 임계값 조정과 어댑터 회귀 확인은 `tests/test_ocr_filtering.py`를 참고하세요.

## 4. 번역 엔진 교체 방법

`app/translation_backends.py`의 `TranslationBackend`는 `translate_batch(texts)`와 `update_settings(**settings)`를 정의합니다. 각 입력마다 하나의 결과를 동일한 순서로 반환합니다.

- `translation/llm.py`: 임베디드 llama.cpp/Ollama LLM 요청, 페이지 배치 JSON 응답, 캐시와 문장별 재시도.
- `translation/ollama.py`: HTTP 연결, 모델 목록 조회, 요청.
- `translation/parsing.py`: JSON 파싱 및 추론 태그 제거.
- `translation_backends.BACKEND_FACTORIES`: `embedded`, `ollama`, `google`, `machine`의 생성 규칙.
- `app/translator.py`: 기존 클래스 이름과 임포트 경로의 호환성 모듈.

새 번역기를 개발할 때 Protocol을 구현하고 팩토리에서 생성하도록 합니다. 파이프라인의 `translation_factory` 인자로 별도 생성 함수를 주입할 수도 있습니다. 사용자 선택을 추가하는 경우 AppConfig 및 UI 메뉴도 업데이트합니다. 내장 모델 서버의 접근/종료는 EmbeddedEngine을 통해 관리하며 각 OCR 블록마다 새 서버를 생성하지 않습니다.

예를 들어 내장 서버가 필요 없는 테스트용 또는 외부 번역 엔진은 다음과 같이 기존 파이프라인에 연결할 수 있습니다. 두 번째 반환값 `None`은 파이프라인이 소유할 EmbeddedEngine이 없다는 뜻입니다.

```python
def create_my_backend(config):
    return MyTranslator(config.source_language, config.target_language), None

pipeline = TranslationPipeline(config, translation_factory=create_my_backend)
```

[`tests/test_ocr_modularity.py`](../tests/test_ocr_modularity.py)에는 실제 모델 다운로드 없이 테스트용 감지기·OCR·번역기를 동시에 연결해 프레임을 처리하는 실행 가능한 예제가 있습니다.

## 5. UI와 언어 수정

| 모듈 (`app/ui/`) | 기능 |
| --- | --- |
| `layout.py` | 상단 및 기본/고급 설정 위젯과 배치 |
| `settings.py`, `presets.py` | 설정 수집, 프리셋 적용/저장, 실시간 언어 전환, 글꼴 및 색상 |
| `backend.py`, `downloads.py` | 번역 엔진 모델 및 하드웨어 안내, 다운로드 |
| `monitoring.py`, `hotkeys.py` | 감시 상태·결과, 영역 지정, 클립보드, 단축키 |
| `updates.py` | 버전 확인, 사용자 선택에 따른 증분 업데이트 |

MainWindow는 공통 상태와 Qt 네이티브 이벤트를 유지합니다. 새로운 UI 기능은 관련 모듈에 추가하고 감시 중 옵션 비활성화/복구 흐름을 검토하세요. `self._tr("한국어 원본 키")`를 사용하고 `app/i18n/en.py`, `app/i18n/zh.py`에 각 번역을 추가합니다. 원문·번역 로그와 모델 이름은 UI 언어 변경 대상이 아닙니다. 저장된 프리셋 키나 언어·인식 모드의 값은 변경 시 이전 사용자 설정을 위한 마이그레이션이 필요합니다.

## 6. 테스트

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

단위 테스트에는 OCR 및 번역기 선택과 폴백, 언어 변경, 프리셋, 폰트/겹침, 메모리 모드, 증분 업데이트 등이 포함됩니다. 모델이 준비된 경우 `main.py --smoke-test <report-file>`로 창·OCR·감지·복원 통합 검증을 수행할 수 있습니다. `tests/verify_ui.py`는 화면 없이 실행하는 UI 회귀 검사이며, `tests/verify_pipeline.py`는 추가 모델 및 서버 구성이 필요한 통합 테스트입니다.

회귀 검증 시 확인할 항목:

- 기존 사용자 설정 및 프리셋 로딩, 3개 UI 언어, 기본/고급 및 가로/세로 배치.
- CPU/DirectML/CUDA에서 기존 폴백 정책.
- 감시 중지·취소 시 서버와 자원 정리, 이전 결과 표시 방지.
- 번역 결과의 순서와 영역, 색상·글꼴 및 가로쓰기 겹침 제한.
- 모델, API 키, 설정 등의 개인 데이터가 배포물에 포함되지 않는지.

## 7. 재현 가능한 Windows 배포

PyInstaller 6.22.3, Python 3.12.1 이상 3.12 계열을 사용합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller==6.22.3
.\build-windows.ps1 -Python .\.venv\Scripts\python.exe -Edition standard
```

CUDA 환경에서는 `-Edition cuda`, AMD ROCm 환경에서는 `-Edition rocm`을 지정합니다. 빌드 결과 `dist/MangaScreenTranslator/release-info.json`은 버전과 배포판을 나타냅니다.

인노셋업 컴파일러를 사용한 전체 패키지 예시:

```powershell
.\.venv\Scripts\python.exe -m deployment.package_release .\dist\MangaScreenTranslator .\artifacts --stage .\release-stage\v0.8.7-standard --iscc "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
```

- `--stage`는 새로 만들 별도 폴더입니다. AMD ROCm은 내부 파일 경로가 최대 174자라서, 인노셋업이 경로 길이 제한(260자)에 걸리지 않도록 짧은 경로(예: `D:\rel\rocm`)를 쓰세요. 정규화와 검증을 거친 동일 배포 트리에서 포터블 ZIP과 설치형을 생성합니다.
- `--previous-build <경로>`로 이전 공개 버전의 동일 배포판 트리를 지정하면 변경 파일만 포함한 증분 ZIP도 생성합니다.
- 판마다 배포 저장소가 따로 있습니다(`app/editions.py`). Standard는 이 저장소, NVIDIA는 `manga-screen-translator-nvidia`, AMD ROCm은 `manga-screen-translator-amd-rocm`입니다. 파일 이름은 판 이름으로 시작합니다(예: `MangaScreenTranslator-NVIDIA-v0.8.7-windows-x64-setup.exe`).
- GPU 판은 GitHub 파일 크기 제한에 맞춰 나눕니다(설치형 `setup.exe` + `setup-N.bin`, 포터블 `portable-partN.zip`, 필요한 만큼). 반복 가능한 `--previous-zip <경로>`로 이전 ZIP의 크기 정보를 활용할 수 있습니다.
- 실제 공개한 **배포 트리**를 다음 증분 패키지 생성까지 보존해야 합니다. 변경된 DLL이 있더라도 현재 설치에 맞는 이전 파일 해시가 검증되어야 적용할 수 있습니다.
- 개인 설정, API 키 및 추가 다운로드 모델을 배포물에 넣지 않습니다. 빌드에 포함되는 필수 감지/복원 모델과 실행 라이브러리는 별도 관리합니다.
- 버전, 설치자, README/사용 설명서와 GitHub 릴리스의 아티팩트 해시, 실제 설치·실행·증분 적용을 확인한 뒤 공개합니다.

## 8. 외부 코드 및 라이선스

프로젝트는 AGPL-3.0입니다. comic-text-detector는 원래 라이선스인 GPL-3.0을 유지하며 GPL-3.0 제13조에 따라 이 프로젝트와 함께 배포합니다. `third_party/comic_text_detector` 및 `app/hayai_vendor`의 원저작자·라이선스 고지를 보존하세요. 새로운 라이브러리나 모델 가중치는 라이선스를 확인하고 [서드파티 고지](../THIRD_PARTY_NOTICES.md)를 갱신합니다.

## 저장소 기반 리비전 업데이트 (v0.8.6+)

초기 버전은 r1이며, 소규모 수정 때 `app/updates.py`의 `APP_REVISION`을 증가시킵니다. 소스 커밋 후 판마다 기존 환경에서 PyInstaller 빌드를 실행합니다. 전체 설치판이나 ZIP, 새 GitHub Release는 필요하지 않습니다. 업데이트 피드도 판마다 따로이며, 해당 배포 저장소의 `update-feed` 브랜치입니다. 판 하나씩, 그 브랜치의 별도 체크아웃에 증분 패치를 준비합니다.

```powershell
git clone --branch update-feed --single-branch https://github.com/rla850430-del/manga-screen-translator-nvidia.git feed-nvidia
.\publish-repository-update.ps1 -Edition cuda -Python .\.venv\Scripts\python.exe -FeedCheckout .\feed-nvidia -Previous <이전 NVIDIA stage> -Build <새 NVIDIA dist> -StageRoot .\release-stage\v0.8.7-r2-cuda
```

스크립트는 다른 판 저장소의 체크아웃이면 멈춥니다. `-LegacyFeed`는 다른 판도 이 저장소의 피드에 올리게 허용하는데, 분리 이전 앱(v0.8.6 이하, 이 저장소의 피드를 읽음)을 v0.8.7로 옮기는 패치 한 번에만 씁니다. 검증 후 feed 체크아웃에서 커밋하고 `git push origin update-feed`를 실행합니다(또는 스크립트에 `-Publish` 사용). 저장소의 manifest는 설치 버전/리비전 및 배포판에 맞는 패치만 고릅니다. 패치는 최대 50MiB 단위로 분할하고 SHA-256으로 재조립 검증합니다. 동일한 바이너리 패치는 콘텐츠 해시로 중복 저장하지 않습니다. 서로 다른 에디션의 바이너리는 별도 패치를 제공합니다. 이전 canonical stage를 보관하고, 신규 패치가 실제 기준본에 적용되는지 테스트하세요. 기존 경로는 보존하며 잘못된 기준본에 적용하거나 다운그레이드하지 않습니다.
