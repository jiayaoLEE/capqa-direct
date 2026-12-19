"""capqa: object-grounded questions from captioned, segmented images (direct mode).

Per image one vision-model call reads the original image, the same image with every mask numbered, the object list
and the caption with its object phrases tagged ``<phrase:number>``, and writes questions (object, multi-choice and
yes / no) with their reasoning steps, and reports data problems. The program checks every question and keeps,
drops or flags it.

    python -m capqa.run configs/<run>.yaml [--limit N] [--dry-run]
"""
METHOD_ID = "capqa"
METHOD_VERSION = "0"
