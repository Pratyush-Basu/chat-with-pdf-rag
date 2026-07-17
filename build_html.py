"""
build_html.py - Inlines style.css and app.js into index.html.
Run once, then delete this file.
"""
import re, pathlib

base = pathlib.Path("frontend")
html = (base / "index.html").read_text(encoding="utf-8")
css  = (base / "style.css").read_text(encoding="utf-8")
js   = (base / "app.js").read_text(encoding="utf-8")

# Replace <link rel="stylesheet" href="style.css" /> with inline <style>
html = html.replace(
    '<link rel="stylesheet" href="style.css" />',
    f"<style>\n{css}\n</style>"
)

# Replace <script src="app.js"></script> with inline <script>
html = html.replace(
    '<script src="app.js"></script>',
    f"<script>\n{js}\n</script>"
)

(base / "index.html").write_text(html, encoding="utf-8")
print("Done — frontend/index.html is now fully self-contained.")
