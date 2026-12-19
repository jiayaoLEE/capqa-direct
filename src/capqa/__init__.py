"""capqa: object-grounded questions from captioned, segmented images (direct mode).

Per image one vision-model call reads the original image, the same image with every mask numbered, the object list
and the caption with its object phrases tagged ``<phrase:number>``, and writes questions (object, multi-choice and
yes / no) with their reasoning steps, and reports data problems. The program checks every question and keeps,
drops or flags it; a text-only call drops yes / no questions that can be guessed from their words.

    python -m capqa.run configs/<run>.yaml [--limit N] [--dry-run]
"""
METHOD_ID = "capqa"
METHOD_VERSION = "0"
