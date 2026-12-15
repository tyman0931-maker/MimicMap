# Гибридный режим MimicMap (MediaPipe + OpenSeeFace)

Это первый диагностический этап гибридного трекера. MediaPipe продолжает управлять
параметрами VTube Studio. OpenSeeFace получает **те же кадры** через raw-RGB stdin,
а MimicMap показывает его независимые оценки рядом с MediaPipe. Автоматического
смешивания пока нет: сначала нужно измерить расхождения и выбрать источник отдельно
для рта, глаз и головы.

## Подготовка OpenSeeFace

1. Скачай официальный репозиторий: https://github.com/emilianavt/OpenSeeFace
2. Распакуй его, например в `C:\Tools\OpenSeeFace`.
3. Установи зависимости OpenSeeFace в отдельное Python-окружение согласно README
   проекта (onnxruntime, opencv-python, pillow, numpy). Для старого upstream-кода
   предпочтительно отдельное совместимое окружение Python 3.9; не смешивай его
   зависимости с окружением MimicMap.
   Для этой копии проекта используется `numpy==1.21.3`,
   `opencv-python==4.5.5.64` и `onnxruntime==1.9.0`. Если OpenSeeFace перестал
   запускаться после обновления зависимостей, выполни из корня проекта:

   ```powershell
   .\setup_openseeface.ps1
   ```

   Скрипт восстанавливает совместимые версии без изменения окружения MimicMap.
4. Убедись, что в папке есть `facetracker.py` и папка `models`.

## Запуск

Из корневой папки репозитория `MimicMap`:

```powershell
python .\mimicmap\main.py --profile .\mimicmap\profile.json --source hybrid --openseeface-dir "C:\Tools\OpenSeeFace" --openseeface-python "C:\Tools\OpenSeeFace\.venv\Scripts\python.exe"
```

Если текущая папка уже `MimicMap\mimicmap`, используйте `python main.py` и путь профиля `profile.json`.

Если OpenSeeFace установлен в текущий Python, параметр `--openseeface-python` можно
опустить. Модель OpenSeeFace по умолчанию `3` (самая качественная из штатных моделей,
но более требовательная к CPU); можно выбрать `--openseeface-model 2` для более лёгкого
режима.

## Что сравнивается

- `jawOpen` — MediaPipe; `osf_mouth_open` — OpenSeeFace.
- `osf_eye_open_left/right` — независимая оценка открытости глаз.
- `osf_head_yaw/pitch/roll` — углы головы OpenSeeFace.
- `osf_confidence` и `hybrid_openseeface_online` — качество/актуальность второго потока.

Пока VTube Studio получает прежние входы MediaPipe. Это намеренно: сначала сравниваем
источники на одинаковых кадрах, затем включаем поканальное слияние с учётом confidence,
задержки и калибровки. Код OpenSeeFace и его модели не включены в архив MimicMap;
проект распространяется под BSD-2-Clause, сохраняй его лицензионные уведомления.
