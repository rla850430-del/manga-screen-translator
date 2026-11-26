# 로컬 Gemma 실시간 다국어 화면 번역기

화면의 특정 창이나 지정한 영역을 실시간으로 감시하여 여러 언어(일본어·영어·중국어·한국어·유럽어·러시아어·태국어·아랍어 등)를 인식하고, **LaMa AI 인페인팅**으로 원본 글자를 지운 뒤 **사용자가 선택한 Ollama 서버**로 번역한 텍스트를 투명 오버레이로 덮어 띄워주는 프로그램입니다.

## 주요 기능
- **다국어 지원**:
  - `자동 (영·중·일·유럽어)`: `RapidOCR PP-OCRv6` 통합 다국어 모델로 영어·중국어·일본어·유럽 45+ 언어를 자동 인식
  - `일본어 (만화 세로/가로)`: `comic-text-detector` + `manga-ocr` 조합으로 세로쓰기·후리가나·말풍선 정밀 인식
  - `영어 / 중국어 / 한국어 / 유럽어 / 러시아어 / 태국어 / 아랍어`: 언어별 전용 `RapidOCR` 모델 + 로컬 Gemma 번역 지원
  - 목표 언어도 `한국어`, `영어`, `일본어`, `중국어` 등 자유롭게 선택·입력 가능
- **2가지 인식 모드**:
  - `일반 화면/게임/문서 (범용)`: UI, 웹페이지, PDF, 게임 대사, 일반 이미지 속 문단/문장 자동 그룹화 및 글자 획 마스크 복원
  - `만화/웹툰 (말풍선·세로쓰기)`: 말풍선 감지 및 세로쓰기 최적화
- **실시간 창/영역 감시 & 깜빡임 없는 오버레이**:
  - Windows `WDA_EXCLUDEFROMCAPTURE` 적용으로 오버레이가 화면 캡처에 찍히지 않고 원본 창만 안정적으로 감시
  - `WS_EX_TRANSPARENT` 클릭/스크롤 투과 지원
- **고품질 AI 배경 복원**: `big-lama.pt` (RTX 5070 CUDA 가속)로 원본 글자 자리를 자연스럽게 복원

## 실행 방법
1. 소스 ZIP을 풀고 Python 3.12와 Python Launcher를 설치한 뒤, `setup.bat`을 한 번 실행합니다. 실행 환경과 모델 두 개를 내려받으며 인터넷 연결이 필요합니다. 이후 `run.bat`을 더블클릭하거나 아래 명령으로 실행합니다:
   ```powershell
   .\.venv\Scripts\python.exe main.py
   ```
2. **Ollama 번역 서버**의 **연결 방식**에서 로컬 또는 Cloud를 선택합니다.
   - **로컬 Ollama**에서 이 PC의 Ollama는 `http://localhost:11434`를 사용하며 API 키는 비워 둡니다.
   - 본인 서버에 인증이 필요하면 HTTPS 주소와 서버 관리자가 발급한 Bearer API 키를 입력합니다.
   - **Ollama Cloud**는 `https://ollama.com`과 본인 Ollama API 키를 사용합니다.
3. **연결 및 모델 확인**을 누르고 서버의 번역 모델을 선택합니다. 키는 현재 Windows 계정의 자격 증명 관리자에 서버 주소별로 저장됩니다.
4. **단축키**:
   - `F8`: 번역 오버레이 표시/숨김 토글
   - `F9`: 실시간 감시 일시정지/재개
   - `F10`: 현재 화면 즉시 다시 번역


## 배포 시 모델과 사용자 설정

번역용 LLM은 사용자가 지정한 서버에서 실행합니다. 서버에는 Ollama 호환 `/api/tags` 및 `/api/chat`이 필요합니다.
캡처, 글자 인식 및 LaMa 배경 복원은 사용자 PC에서 실행합니다. 배포본에는 실행 환경과 기본 OCR·감지·복원 모델이 포함되어 있습니다.
원격 번역 서버에는 인식한 텍스트를 전송합니다. 배포본에는 개발 PC의 `config.json` 대신 앱의 기본 설정을 사용하세요.

## Windows 배포본

ZIP 전체를 풀고 `MangaScreenTranslator.exe`를 실행합니다. 같은 폴더의 `_internal`을 함께 유지해야 합니다. Windows x64용 CPU 빌드이며, Python을 따로 설치할 필요는 없습니다. OCR 모델 종류에 따라 최초 사용 시 인터넷 연결이 필요합니다. 일반 설정은 Windows 사용자별 로컬 앱 데이터 폴더에 저장되고, API 키는 Windows 자격 증명 관리자에 저장됩니다.

로컬 번역을 사용하려면 [Ollama](https://ollama.com/download/windows)를 설치·실행하고 원하는 모델을 준비합니다. 설치된 모델이 없다면 예를 들어 `ollama pull gemma4:e2b`를 사용할 수 있습니다. 앱에서 **로컬 Ollama → 연결 및 모델 확인**을 누르고 해당 모델을 선택합니다.

## 소스에서 빌드

Windows x64의 Python 3.12.1 이상(3.12 계열) 환경을 사용합니다. 아래 명령에서 `python`은 가상 환경의 Python입니다.

```powershell
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchvision==0.26.0
python -m pip install -r requirements.txt pyinstaller==6.22.3
```

[LaMa 모델](https://huggingface.co/signature-ai/big-lama/blob/main/big-lama.pt)과 [만화 감지 모델](https://github.com/zyddnys/manga-image-translator/releases/tag/beta-0.2.1)의 `big-lama.pt`, `comictextdetector.pt`를 각각 `models/`에 저장합니다. 빌드 스크립트가 체크섬을 확인합니다.

```powershell
.\build-windows.ps1 -Python .\.venv\Scripts\python.exe
```

이 프로젝트는 GPL-3.0으로 공개합니다. [라이선스](LICENSE)와 [서드파티 고지](THIRD_PARTY_NOTICES.md)를 참고하세요.
