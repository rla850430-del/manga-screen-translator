# Contributing

- [한국어 개발자 가이드](docs/DEVELOPMENT.md)
- [English developer guide](docs/DEVELOPMENT.en.md)

Please open a focused issue or pull request, describe the intended behavior, and add a regression test where practical. The OCR and translation adapters can be replaced without rewriting the screen monitoring or Qt interface. Keep existing settings and public import paths compatible whenever possible.

Run the unit tests before proposing a change:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Do not commit API keys, user settings, downloaded model weights, captured personal screens or build outputs. Preserve upstream licensing and attribution; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [LICENSE](LICENSE).
