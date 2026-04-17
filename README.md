# Water World Demo

Полностью автономная папка для демонстрации `Sketch Factory: Water World`.

Внутри уже есть всё нужное для запуска и отправки заказчику:
- `app.py` — Streamlit-приложение;
- `src/animate_fish.py` — единый pipeline-файл;
- `inputs/` — встроенные примеры;
- `ground_truth/` — шаблоны для автоопределения и сегментации;
- `.streamlit/config.toml` — конфиг интерфейса;
- `requirements.txt` — зависимости;
- `app_outputs/` — папка для результатов прогонов.

Важно:
- ручного выбора существа нет;
- приложение всегда работает только в режиме `auto-detect from scan`;
- можно загрузить файл, снять фото с камеры или открыть встроенный пример.

## Локальный запуск

Открой терминал внутри папки `water_world_demo` и выполни:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Что проверено

Папка протестирована как автономная сборка:
- `raw_dolphin.jpg` определяется как `fish`
- `raw_ray.png` определяется как `ray`
- `raw_octopus_clean.png` определяется как `octopus`

## Деплой на Streamlit Community Cloud

Есть 2 удобных варианта.

### Вариант 1. Отдельный репозиторий под демо

Самый удобный путь:
- создать новый GitHub-репозиторий;
- положить в него содержимое папки `water_world_demo` в корень;
- в Streamlit Community Cloud указать:
  - Main file: `app.py`
  - Requirements file: `requirements.txt`

### Вариант 2. Демо лежит внутри большого репозитория

Если выкладываешь весь проект целиком, укажи:
- Main file: `water_world_demo/app.py`
- Requirements file: `water_world_demo/requirements.txt`

## Камера на телефоне

Режим `Take photo` работает и на телефоне. Для этого:
- открой ссылку на Streamlit-приложение в браузере телефона;
- разреши доступ к камере;
- сфотографируй лист прямо из интерфейса.

На Streamlit Community Cloud это обычно работает лучше, чем на локальном `http://localhost`.
