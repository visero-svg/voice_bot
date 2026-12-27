import os
import html
import uuid
import logging
from concurrent.futures import ThreadPoolExecutor
from flask import Flask, request, abort
import telebot
from tinyasr import Model

# ================== НАСТРОЙКИ И ЛОГИ ==================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

TOKEN = os.environ.get("BOT_TOKEN", "").strip()
WEBHOOK_SECRET = os.environ.get("WEBHOOK_SECRET", "tinyasr_secret_path").strip()
RENDER_EXTERNAL_URL = os.environ.get("RENDER_EXTERNAL_URL", "").strip()

# Список разрешённых ID через запятую в переменной ALLOWED_USER_IDS (если пусто — доступен всем)
raw_ids = os.environ.get("ALLOWED_USER_IDS", "")
ALLOWED_IDS = {int(uid.strip()) for uid in raw_ids.split(",") if uid.strip().isdigit()}

MAX_FILE_SIZE = 20 * 1024 * 1024  # Лимит Bot API: 20 МБ
MODEL_PATH = "./models/en-ru-uk.tzf.gz"
VAD_PATH = "./models/silero_vad.onnx.gz"

if not TOKEN:
    raise RuntimeError("Не задана переменная окружения BOT_TOKEN!")

# ================== ИНИЦИАЛИЗАЦИЯ ==================
logger.info("Загрузка модели TinyASR (en-ru-uk)...")
# threads=1 или 2 оптимально для 0.1 vCPU на Render Free
asr_model = Model(MODEL_PATH, vad=VAD_PATH, threads=2, offline=True)
logger.info("Модель TinyASR успешно загружена!")

bot = telebot.TeleBot(TOKEN, threaded=False)
app = Flask(__name__)

# Строго 1 поток на распознавание, чтобы не превысить 512 МБ RAM на Render
executor = ThreadPoolExecutor(max_workers=1)


def is_user_allowed(user_id: int) -> bool:
    if not ALLOWED_IDS:
        return True
    return user_id in ALLOWED_IDS


def process_audio_task(chat_id: int, message_id: int, status_msg_id: int, file_path: str):
    """Фоновая задача распознавания аудио."""
    temp_file = f"/tmp/audio_{uuid.uuid4().hex}{os.path.splitext(file_path)[1] or '.ogg'}"
    try:
        downloaded = bot.download_file(file_path)
        with open(temp_file, "wb") as f:
            f.write(downloaded)

        result = asr_model.transcribe(temp_file)
        text = (result.text or "").strip()

        if not text:
            bot.edit_message_text(
                "🤷 Не удалось распознать речь (возможно, в записи только тишина или шум).",
                chat_id,
                status_msg_id
            )
            return

        # Вычисляем длительность по последнему слову, если доступно
        duration_str = ""
        if getattr(result, "words", None):
            last_end = result.words[-1].end
            duration_str = f" ({last_end:.1f}с)"

        header = f"📝 <b>Текст</b>{duration_str}:\n\n"
        safe_text = html.escape(text)
        full_text = header + safe_text

        if len(full_text) > 4096:
            bot.delete_message(chat_id, status_msg_id)
            for chunk_start in range(0, len(full_text), 4096):
                bot.send_message(chat_id, full_text[chunk_start:chunk_start + 4096], parse_mode="HTML")
        else:
            bot.edit_message_text(full_text, chat_id, status_msg_id, parse_mode="HTML")

    except Exception as e:
        logger.exception("Ошибка при распознавании аудио:")
        try:
            bot.edit_message_text(
                f"❌ Ошибка при обработке аудио: <code>{html.escape(str(e))}</code>",
                chat_id,
                status_msg_id,
                parse_mode="HTML"
            )
        except Exception:
            pass
    finally:
        if os.path.exists(temp_file):
            os.remove(temp_file)


# ================== ОБРАБОТЧИКИ TELEGRAM ==================
@bot.message_handler(commands=["start", "help"])
def handle_start(message):
    if not is_user_allowed(message.from_user.id):
        logger.warning(f"Отказ в доступе пользователю ID: {message.from_user.id}")
        return

    bot.reply_to(
        message,
        "👋 <b>TinyASR Бот (RU / EN / UK)</b>\n\n"
        "Отправьте голосовое сообщение, видеокружок или аудиофайл до 20 МБ — я переведу речь в текст.",
        parse_mode="HTML"
    )


@bot.message_handler(content_types=["voice", "video_note", "audio"])
def handle_media(message):
    if not is_user_allowed(message.from_user.id):
        logger.warning(f"Отказ в доступе пользователю ID: {message.from_user.id}")
        return

    file_obj = message.voice or message.video_note or message.audio
    if file_obj.file_size and file_obj.file_size > MAX_FILE_SIZE:
        bot.reply_to(message, "⚠️ Файл слишком большой. Максимальный размер для бота — 20 МБ.")
        return

    try:
        bot.send_chat_action(message.chat.id, "typing")
        file_info = bot.get_file(file_obj.file_id)
        status_msg = bot.reply_to(message, "⏳ <i>Добавлено в очередь на расшифровку...</i>", parse_mode="HTML")

        # Отправляем задачу в пул и сразу освобождаем HTTP-поток для Telegram
        executor.submit(
            process_audio_task,
            message.chat.id,
            message.message_id,
            status_msg.message_id,
            file_info.file_path
        )
    except Exception as e:
        logger.exception("Ошибка при получении файла из Telegram:")
        bot.reply_to(message, "❌ Не удалось загрузить файл из Telegram.")


# ================== WEBHOOK И HEALTHCHECK ==================
@app.route("/", methods=["GET"])
def healthcheck():
    return "TinyASR Bot is running!", 200


@app.route(f"/{WEBHOOK_SECRET}", methods=["POST"])
def telegram_webhook():
    if request.headers.get("content-type") != "application/json":
        abort(403)
    json_string = request.get_data().decode("utf-8")
    update = telebot.types.Update.de_json(json_string)
    bot.process_new_updates([update])
    return "OK", 200


def setup_webhook():
    if RENDER_EXTERNAL_URL:
        webhook_url = f"{RENDER_EXTERNAL_URL.rstrip('/')}/{WEBHOOK_SECRET}"
        bot.remove_webhook()
        bot.set_webhook(url=webhook_url)
        logger.info(f"Webhook установлен на {webhook_url}")
    else:
        logger.warning("RENDER_EXTERNAL_URL не задан — вебхук не установлен автоматически.")


setup_webhook()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
